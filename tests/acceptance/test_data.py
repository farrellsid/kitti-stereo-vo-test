"""Acceptance tests for the KITTI range extractor (svo.data).

The real source is data_odometry_gray.zip (23 GB, ZIP64) on the public S3 bucket avg-kitti.
Only the needed frames are read, with HTTP range requests. Here the same code reads a small
local zip through a file-backed range reader.

Interface fixed here:
- file_range_reader(path) -> (read(offset, length) -> bytes, size)
- http_range_reader(url) -> same pair (not exercised here: no network in tests)
- zip_index(read, size) -> dict name -> entry, where entry has .name, .method (0 stored,
  8 deflate), .compressed_size, .size, .header_offset. Handles ZIP64 (sizes and offsets in
  the zip64 extra field, end-of-central-directory via the ZIP64 locator).
- extract(read, entry) -> bytes (parses the local header itself; never trusts the central
  directory's extra-field length for the local header)
- select_frames(index, seq, cams, start, stop) -> list of names
  "dataset/sequences/<seq>/image_<cam>/<frame:06d>.png" present in the index, frames in
  [start, stop).
- sha256_file(path) -> hex str
- count_turning_frames(poses, deg_per_frame) -> int: frames i (1..N-1) where the rotation
  angle of inv(T_{i-1}) @ T_i exceeds the threshold.
"""
import hashlib
import io
import math
import zipfile

import numpy as np
import pytest

dat = pytest.importorskip("svo.data")


def make_zip(path, files, compression, force_zip64=False, monkeypatch=None):
    if force_zip64:
        # Make zipfile write ZIP64 structures for a tiny archive, as the 23 GB file has.
        monkeypatch.setattr(zipfile, "ZIP64_LIMIT", 64)
    with zipfile.ZipFile(path, "w", compression=compression, allowZip64=True) as z:
        for name, data in files.items():
            if force_zip64:
                with z.open(name, "w", force_zip64=True) as f:
                    f.write(data)
            else:
                z.writestr(name, data)


def files_fixture():
    rng = np.random.default_rng(0)
    out = {}
    for seq in ("00", "03"):
        for cam in (0, 1):
            for fr in range(5):
                out[f"dataset/sequences/{seq}/image_{cam}/{fr:06d}.png"] = rng.bytes(300 + fr)
    out["dataset/sequences/03/times.txt"] = b"0.0\n0.1\n"
    return out


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_index_and_extract(tmp_path, compression):
    files = files_fixture()
    p = tmp_path / "a.zip"
    make_zip(p, files, compression)
    read, size = dat.file_range_reader(p)
    assert size == p.stat().st_size
    idx = dat.zip_index(read, size)
    assert set(idx) == set(files)
    for name, data in files.items():
        assert dat.extract(read, idx[name]) == data


def test_zip64(tmp_path, monkeypatch):
    files = files_fixture()
    p = tmp_path / "z64.zip"
    make_zip(p, files, zipfile.ZIP_STORED, force_zip64=True, monkeypatch=monkeypatch)
    raw = p.read_bytes()
    assert b"PK\x06\x06" in raw          # the fixture really has a ZIP64 end record
    read, size = dat.file_range_reader(p)
    idx = dat.zip_index(read, size)
    assert set(idx) == set(files)
    name = "dataset/sequences/03/image_1/000004.png"
    assert dat.extract(read, idx[name]) == files[name]


def test_reader_reads_only_ranges(tmp_path):
    files = files_fixture()
    files["dataset/sequences/00/big.bin"] = np.random.default_rng(9).bytes(400_000)
    p = tmp_path / "a.zip"
    make_zip(p, files, zipfile.ZIP_STORED)
    read, size = dat.file_range_reader(p)
    calls = []

    def counting(off, n):
        calls.append(n)
        return read(off, n)

    idx = dat.zip_index(counting, size)
    dat.extract(counting, idx["dataset/sequences/00/image_0/000000.png"])
    assert sum(calls) < size / 2         # never pulled the whole archive


def test_select_frames(tmp_path):
    files = files_fixture()
    p = tmp_path / "a.zip"
    make_zip(p, files, zipfile.ZIP_STORED)
    read, size = dat.file_range_reader(p)
    idx = dat.zip_index(read, size)
    got = dat.select_frames(idx, "03", cams=(0, 1), start=1, stop=3)
    assert sorted(got) == sorted(
        f"dataset/sequences/03/image_{c}/{f:06d}.png" for c in (0, 1) for f in (1, 2))


def test_sha256(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"kitti")
    assert dat.sha256_file(p) == hashlib.sha256(b"kitti").hexdigest()


def test_count_turning_frames():
    # 10 straight steps, then 5 steps turning 2 deg each, then 5 straight.
    yaws = [0.0] * 10 + [2.0] * 5 + [0.0] * 5
    T = [np.eye(4)]
    for y in yaws:
        a = math.radians(y)
        step = np.eye(4)
        step[:3, :3] = [[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]
        step[2, 3] = 1.0
        T.append(T[-1] @ step)
    T = np.stack(T)
    assert dat.count_turning_frames(T, deg_per_frame=1.0) == 5
    assert dat.count_turning_frames(T, deg_per_frame=3.0) == 0
