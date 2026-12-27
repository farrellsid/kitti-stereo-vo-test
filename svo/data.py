"""KITTI range extractor.

Reads only the needed files out of the public (23 GB, ZIP64) KITTI odometry zips with HTTP
range requests, instead of downloading the whole archive. Files of one sequence are contiguous
in the archive, so the payload reads are coalesced into large ranges (default 64 MB) and sliced
locally. Every fetched file is pinned by sha256 in MANIFEST.json at the repo root.

CLI:
    python -m svo.data fetch [--seqs 02 08] [--root data] [--manifest MANIFEST.json]
    python -m svo.data verify [--root data] [--manifest MANIFEST.json]
    python -m svo.data rekey [--manifest MANIFEST.json]
"""
import argparse
import hashlib
import json
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

Reader = Callable[[int, int], bytes]

BUCKET = "https://s3.eu-central-1.amazonaws.com/avg-kitti/"
ARCHIVES = {
    "gray": "data_odometry_gray.zip",
    "poses": "data_odometry_poses.zip",
    "calib": "data_odometry_calib.zip",
}

# Always fetched: 00[0:1500) + the report sequences; poses/calib/times follow from this set.
SEQ00_RANGE = (0, 1500)
ALWAYS_SEQS = ("01", "03", "04", "05", "06", "07", "09", "10")
POSE_SEQS = tuple(f"{i:02d}" for i in range(11))  # KITTI only ships poses for 00-10

DEFAULT_ROOT = Path("data")
DEFAULT_MANIFEST = Path("MANIFEST.json")
DEFAULT_MAX_RANGE = 64 * 1024 * 1024
TURN_THRESHOLD_DEG = 1.0

# Every manifest key is stored relative to this root, as posix, regardless of what root a
# given fetch() call was pointed at (an earlier version let an absolute root produce absolute keys, duplicating
# every entry already recorded under a relative key).
REPO_ROOT = Path(__file__).resolve().parent.parent

EOCD_SIG = b"PK\x05\x06"
EOCD64_LOCATOR_SIG = b"PK\x06\x07"
EOCD64_SIG = b"PK\x06\x06"
CD_SIG = b"PK\x01\x02"
LOCAL_SIG = b"PK\x03\x04"
ZIP64_EXTRA_ID = 0x0001


@dataclass(frozen=True)
class ZipEntry:
    name: str
    method: int
    compressed_size: int
    size: int
    header_offset: int


# --------------------------------------------------------------------------------------
# Range readers
# --------------------------------------------------------------------------------------

def file_range_reader(path) -> Tuple[Reader, int]:
    path = Path(path)
    size = path.stat().st_size

    def read(offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        with open(path, "rb") as f:
            f.seek(offset)
            return f.read(length)

    return read, size


def _ranged_get(url: str, offset: int, length: int, timeout: float = 60.0):
    end = offset + length - 1
    req = urllib.request.Request(url, headers={"Range": f"bytes={offset}-{end}"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
        status = getattr(resp, "status", 200)
        content_range = resp.headers.get("Content-Range")
    if status not in (200, 206):
        raise urllib.error.HTTPError(url, status, "unexpected status for range request", None, None)
    if status == 200 and offset != 0:
        # The server ignored our Range header and sent the whole object: we cannot trust
        # that `data` starts at `offset`, so fail loudly rather than return wrong bytes.
        raise RuntimeError(f"server did not honour Range request for {url} (offset {offset})")
    total = int(content_range.rsplit("/", 1)[1]) if content_range else None
    return data, total


def _ranged_get_retry(url: str, offset: int, length: int, retries: int = 5):
    last_exc = None
    for attempt in range(retries):
        try:
            return _ranged_get(url, offset, length)
        except Exception as exc:  # network errors, HTTP errors, Range not honoured
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
    raise last_exc


def http_range_reader(url: str) -> Tuple[Reader, int]:
    _, total = _ranged_get_retry(url, 0, 1)
    if total is None:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as resp:
            total = int(resp.headers["Content-Length"])

    def read(offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        data, _ = _ranged_get_retry(url, offset, length)
        return data

    return read, total


# --------------------------------------------------------------------------------------
# ZIP64-aware central directory parsing and extraction
# --------------------------------------------------------------------------------------

def _find_eocd(read: Reader, size: int):
    tail_len = min(size, 65536 + 22)
    tail_start = size - tail_len
    tail = read(tail_start, tail_len)
    idx = tail.rfind(EOCD_SIG)
    if idx < 0:
        raise ValueError("not a zip file (no end-of-central-directory record found)")
    return tail_start + idx, tail, tail_start


def _resolve_zip64(extra: bytes, comp_size: int, uncomp_size: int, header_offset: int):
    pos = 0
    while pos + 4 <= len(extra):
        hid, hlen = struct.unpack_from("<HH", extra, pos)
        body = extra[pos + 4: pos + 4 + hlen]
        if hid == ZIP64_EXTRA_ID:
            bpos = 0
            if uncomp_size == 0xFFFFFFFF and bpos + 8 <= len(body):
                uncomp_size, = struct.unpack_from("<Q", body, bpos)
                bpos += 8
            if comp_size == 0xFFFFFFFF and bpos + 8 <= len(body):
                comp_size, = struct.unpack_from("<Q", body, bpos)
                bpos += 8
            if header_offset == 0xFFFFFFFF and bpos + 8 <= len(body):
                header_offset, = struct.unpack_from("<Q", body, bpos)
                bpos += 8
        pos += 4 + hlen
    return comp_size, uncomp_size, header_offset


def zip_index(read: Reader, size: int) -> dict:
    eocd_offset, tail, tail_start = _find_eocd(read, size)
    eocd = tail[eocd_offset - tail_start:]
    (_sig, _disk_no, _cd_disk, _cd_entries_disk, cd_entries_total, cd_size, cd_offset,
     _comment_len) = struct.unpack_from("<IHHHHIIH", eocd, 0)

    locator_offset = eocd_offset - 20
    if locator_offset >= tail_start:
        locator = tail[locator_offset - tail_start: eocd_offset - tail_start]
    elif locator_offset >= 0:
        locator = read(locator_offset, 20)
    else:
        locator = b""
    if locator[:4] == EOCD64_LOCATOR_SIG:
        (_sig, _disk_with_eocd64, eocd64_offset, _total_disks) = struct.unpack_from(
            "<IIQI", locator, 0)
        eocd64 = read(eocd64_offset, 56)
        if eocd64[:4] != EOCD64_SIG:
            raise ValueError("zip64 end-of-central-directory record not found")
        (_sig, _rec_size, _ver_made, _ver_need, _disk_no, _cd_disk,
         _cd_entries_disk, cd_entries_total, cd_size, cd_offset) = struct.unpack_from(
            "<IQHHIIQQQQ", eocd64, 0)

    cd = read(cd_offset, cd_size)
    entries = {}
    pos = 0
    for _ in range(cd_entries_total):
        if cd[pos:pos + 4] != CD_SIG:
            raise ValueError(f"bad central directory entry at offset {pos}")
        (_sig, _ver_made, _ver_need, _flags, method, _mtime, _mdate, _crc,
         comp_size, uncomp_size, name_len, extra_len, comment_len, _disk_start,
         _int_attr, _ext_attr, header_offset) = struct.unpack_from(
            "<IHHHHHHIIIHHHHHII", cd, pos)
        base = pos + 46
        name = cd[base:base + name_len].decode("utf-8")
        extra = cd[base + name_len: base + name_len + extra_len]
        comp_size, uncomp_size, header_offset = _resolve_zip64(
            extra, comp_size, uncomp_size, header_offset)
        entries[name] = ZipEntry(name=name, method=method, compressed_size=comp_size,
                                  size=uncomp_size, header_offset=header_offset)
        pos = base + name_len + extra_len + comment_len
    return entries


def extract(read: Reader, entry: ZipEntry) -> bytes:
    header = read(entry.header_offset, 30)
    if header[:4] != LOCAL_SIG:
        raise ValueError(f"bad local file header for {entry.name!r}")
    # Never trust the central directory's extra-field length here: the local header's own
    # name/extra lengths can differ (e.g. provisional zip64 extra written for streamed data).
    (_sig, _ver, _flags, _method, _mtime, _mdate, _crc, _comp, _uncomp,
     name_len, extra_len) = struct.unpack_from("<IHHHHHIIIHH", header, 0)
    data_offset = entry.header_offset + 30 + name_len + extra_len
    raw = read(data_offset, entry.compressed_size)
    if entry.method == 0:
        return raw
    if entry.method == 8:
        return zlib.decompress(raw, -15)
    raise ValueError(f"unsupported compression method {entry.method} for {entry.name!r}")


def select_frames(index: dict, seq: str, cams: Iterable[int], start: int, stop: int):
    names = []
    for cam in cams:
        for frame in range(start, stop):
            name = f"dataset/sequences/{seq}/image_{cam}/{frame:06d}.png"
            if name in index:
                names.append(name)
    return names


def sha256_file(path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def count_turning_frames(poses, deg_per_frame: float) -> int:
    poses = np.asarray(poses)
    count = 0
    for i in range(1, len(poses)):
        rel = np.linalg.inv(poses[i - 1]) @ poses[i]
        angle_deg = np.degrees(np.linalg.norm(Rotation.from_matrix(rel[:3, :3]).as_rotvec()))
        if angle_deg > deg_per_frame:
            count += 1
    return count


# --------------------------------------------------------------------------------------
# Coalesced fetch: group contiguous archive members into large ranges, extract locally
# --------------------------------------------------------------------------------------

def _frame_count(index: dict, seq: str, cam: int) -> int:
    prefix = f"dataset/sequences/{seq}/image_{cam}/"
    frames = [int(name[len(prefix):-4]) for name in index
              if name.startswith(prefix) and name.endswith(".png")]
    if not frames:
        raise ValueError(f"no frames found for sequence {seq} cam {cam}")
    return max(frames) + 1


def _group_contiguous(entries, max_range: int):
    """Group entries (by rising header_offset) into runs spanning at most max_range bytes.

    Each entry's span is estimated generously (fixed 30-byte local header + its own name
    length + a margin for the local header's extra field) since the real local header is not
    read until extraction; `extract()` falls back to a direct read if an estimate is too small.
    """
    ordered = sorted(entries, key=lambda e: e.header_offset)
    groups = []
    group, group_start, group_end = [], None, None
    for e in ordered:
        span_end = e.header_offset + 30 + len(e.name.encode("utf-8")) + 128 + e.compressed_size
        if not group:
            group, group_start, group_end = [e], e.header_offset, span_end
            continue
        if span_end - group_start <= max_range:
            group.append(e)
            group_end = max(group_end, span_end)
        else:
            groups.append((group_start, group_end, group))
            group, group_start, group_end = [e], e.header_offset, span_end
    if group:
        groups.append((group_start, group_end, group))
    return groups


def _buffered_read(network_read: Reader, start: int, buf: bytes) -> Reader:
    end = start + len(buf)

    def read(offset: int, length: int) -> bytes:
        if offset >= start and offset + length <= end:
            return buf[offset - start: offset - start + length]
        return network_read(offset, length)  # span estimate was too small: fall back

    return read


def _atomic_write(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _load_manifest(path: Path) -> dict:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"files": {}}


def _save_manifest(path: Path, manifest: dict):
    # Compact, no indent: at tens of thousands of entries the pretty-printed whitespace alone
    # was a large fraction of MANIFEST.json's size (kept under 10 MB).
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")),
                   encoding="utf-8")
    tmp.replace(path)


def _manifest_key(dest: Path) -> str:
    """The path `dest` is recorded under: relative to REPO_ROOT, as posix, whether `dest`
    itself is absolute or relative (relative paths resolve against the current directory)."""
    return Path(dest).resolve().relative_to(REPO_ROOT).as_posix()


def _source_name(manifest: dict, url: str) -> str:
    """Intern `url` into the manifest's top-level "sources" table, returning its name."""
    sources = manifest.setdefault("sources", {})
    for name, u in sources.items():
        if u == url:
            return name
    base = Path(url.split("?", 1)[0]).name or "source"
    name, i = base, 2
    while name in sources:
        name = f"{base}-{i}"
        i += 1
    sources[name] = url
    return name


def _needs_fetch(dest: Path, entry: ZipEntry, url: str, manifest: dict) -> bool:
    rec = manifest["files"].get(_manifest_key(dest))
    if rec is None or not dest.is_file():
        return True
    if manifest.get("sources", {}).get(rec.get("source")) != url:
        return True
    return rec.get("member") != entry.name


def _record(manifest: dict, dest: Path, entry: ZipEntry, url: str):
    manifest["files"][_manifest_key(dest)] = {
        "source": _source_name(manifest, url),
        "member": entry.name,
        "sha256": sha256_file(dest),
        "size": dest.stat().st_size,
    }


def _repo_relative_key(key: str, repo_root: Path) -> str:
    """Map a possibly-absolute old manifest key to its repo-relative posix form.

    Uses a case-insensitive string-prefix match against `repo_root` rather than
    `Path.resolve()`: the files a key names may be on a different drive/mount than the one
    this process is running from, so resolving them against the filesystem is unnecessary
    (and, for tens of thousands of entries, expensive) when the key is already a path string.
    """
    norm = key.replace("\\", "/")
    root = repo_root.as_posix()
    if (len(norm) > len(root) and norm[:len(root)].lower() == root.lower()
            and norm[len(root)] == "/"):
        return norm[len(root) + 1:]
    return norm


def rekey(manifest_path: Path) -> int:
    """Rewrite `manifest_path` so every key is repo-relative, merging duplicates.

    Refuses (returns 1, file byte-for-byte untouched) if two records that map to the same
    repo-relative key disagree on sha256 or size.
    """
    manifest_path = Path(manifest_path)
    old = json.loads(manifest_path.read_text(encoding="utf-8"))
    old_files = old.get("files", {})
    old_sources = old.get("sources", {})

    new_manifest = {"files": {}, "sources": {}}
    for key, rec in old_files.items():
        new_key = _repo_relative_key(key, REPO_ROOT)
        rec = dict(rec)
        src = rec.get("source")
        url = old_sources.get(src, src) if isinstance(src, str) and "://" not in src else src
        rec["source"] = _source_name(new_manifest, url)
        existing = new_manifest["files"].get(new_key)
        if existing is not None:
            if existing.get("sha256") != rec.get("sha256") or existing.get("size") != rec.get("size"):
                return 1
            continue
        new_manifest["files"][new_key] = rec
    _save_manifest(manifest_path, new_manifest)
    return 0


def fetch_archive(read: Reader, size: int, url: str, items, max_range: int,
                   manifest: dict, manifest_path: Path):
    """items: iterable of (dest_path, ZipEntry) all drawn from the same archive/url."""
    pending = [(dest, entry) for dest, entry in items
               if _needs_fetch(dest, entry, url, manifest)]
    if not pending:
        return
    by_entry = {entry: dest for dest, entry in pending}
    for start, end, group in _group_contiguous([e for _, e in pending], max_range):
        length = min(end, size) - start
        buf = read(start, length)
        buffered = _buffered_read(read, start, buf)
        for entry in group:
            dest = by_entry[entry]
            data = extract(buffered, entry)
            _atomic_write(dest, data)
            _record(manifest, dest, entry, url)
        _save_manifest(manifest_path, manifest)


# --------------------------------------------------------------------------------------
# fetch / verify
# --------------------------------------------------------------------------------------

def _log_turning_frames(root: Path):
    pfile = root / "poses" / "00.txt"
    if not pfile.is_file():
        return
    lines = pfile.read_text(encoding="utf-8").splitlines()[:1500]
    poses = np.tile(np.eye(4), (len(lines), 1, 1))
    for i, line in enumerate(lines):
        poses[i, :3, :4] = np.array([float(x) for x in line.split()]).reshape(3, 4)
    count = count_turning_frames(poses, deg_per_frame=TURN_THRESHOLD_DEG)
    print(f"turning frames in 00[0:1500) (> {TURN_THRESHOLD_DEG} deg/frame): {count}")
    from svo.experiments import log_run
    log_run([{
        "arm": "data fetch",
        "metric": "turning_frames",
        "value": count,
        "baseline_run_id": "",
        "outcome": "baseline",
        "notes": f"frames with rotation > {TURN_THRESHOLD_DEG} deg/frame between consecutive "
                 "GT poses; threshold is a decision, not from the plan",
        "config_hash": "",
        "sequence": "00",
        "frames": "0-1499",
    }])


def fetch(seqs_extra=(), root: Path = DEFAULT_ROOT, manifest_path: Path = DEFAULT_MANIFEST,
          max_range: int = DEFAULT_MAX_RANGE, cams=(0, 1)):
    root = Path(root)
    manifest_path = Path(manifest_path)
    manifest = _load_manifest(manifest_path)

    image_seqs = sorted({"00", *ALWAYS_SEQS, *seqs_extra})

    gray_url = BUCKET + ARCHIVES["gray"]
    gray_read, gray_size = http_range_reader(gray_url)
    gray_idx = zip_index(gray_read, gray_size)

    gray_items = []
    for seq in image_seqs:
        start, stop = SEQ00_RANGE if seq == "00" else (0, _frame_count(gray_idx, seq, cams[0]))
        for name in select_frames(gray_idx, seq, cams, start, stop):
            rel = Path(*name.split("/")[1:])  # drop the leading "dataset/" prefix
            gray_items.append((root / rel, gray_idx[name]))
        times_name = f"dataset/sequences/{seq}/times.txt"
        if times_name in gray_idx:
            gray_items.append((root / "sequences" / seq / "times.txt", gray_idx[times_name]))
    fetch_archive(gray_read, gray_size, gray_url, gray_items, max_range, manifest, manifest_path)

    calib_url = BUCKET + ARCHIVES["calib"]
    calib_read, calib_size = http_range_reader(calib_url)
    calib_idx = zip_index(calib_read, calib_size)
    calib_items = []
    for seq in image_seqs:
        name = f"dataset/sequences/{seq}/calib.txt"
        if name in calib_idx:
            calib_items.append((root / "sequences" / seq / "calib.txt", calib_idx[name]))
    fetch_archive(calib_read, calib_size, calib_url, calib_items, max_range, manifest,
                  manifest_path)

    poses_url = BUCKET + ARCHIVES["poses"]
    poses_read, poses_size = http_range_reader(poses_url)
    poses_idx = zip_index(poses_read, poses_size)
    pose_items = []
    for seq in POSE_SEQS:
        name = f"dataset/poses/{seq}.txt"
        if name in poses_idx:
            pose_items.append((root / "poses" / f"{seq}.txt", poses_idx[name]))
    fetch_archive(poses_read, poses_size, poses_url, pose_items, max_range, manifest,
                  manifest_path)

    _log_turning_frames(root)
    return manifest


def verify(root: Path = DEFAULT_ROOT, manifest_path: Path = DEFAULT_MANIFEST) -> int:
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        print(f"VERIFY FAIL: {manifest_path} missing")
        return 1
    manifest = _load_manifest(manifest_path)
    bad = []
    for rel, rec in sorted(manifest["files"].items()):
        p = Path(rel)
        if not p.is_file():
            bad.append(f"missing: {rel}")
            continue
        if p.stat().st_size != rec["size"]:
            bad.append(f"size mismatch: {rel}")
            continue
        if sha256_file(p) != rec["sha256"]:
            bad.append(f"sha256 mismatch: {rel}")
    if bad:
        print("VERIFY FAIL:\n" + "\n".join(bad))
        return 1
    print(f"VERIFY OK: {len(manifest['files'])} files")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m svo.data")
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="fetch the pinned frame/pose/calib set via HTTP range reads")
    f.add_argument("--seqs", nargs="*", default=[], help="extra full sequences, e.g. 02 08")
    f.add_argument("--root", default=str(DEFAULT_ROOT))
    f.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    f.add_argument("--max-range-mb", type=float, default=DEFAULT_MAX_RANGE / (1024 * 1024))

    v = sub.add_parser("verify", help="re-hash data/ against MANIFEST.json")
    v.add_argument("--root", default=str(DEFAULT_ROOT))
    v.add_argument("--manifest", default=str(DEFAULT_MANIFEST))

    r = sub.add_parser("rekey", help="rewrite MANIFEST.json keys relative to the repo root")
    r.add_argument("--manifest", default=str(DEFAULT_MANIFEST))

    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        fetch(seqs_extra=a.seqs, root=Path(a.root), manifest_path=Path(a.manifest),
              max_range=int(a.max_range_mb * 1024 * 1024))
        return 0
    if a.cmd == "rekey":
        return rekey(Path(a.manifest))
    return verify(root=Path(a.root), manifest_path=Path(a.manifest))


if __name__ == "__main__":
    sys.exit(main())
