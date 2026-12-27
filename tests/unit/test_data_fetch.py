"""Unit tests for svo.data's coalescing, resumable fetch, and verify (no network: the fetch
pipeline runs against a local zip via file_range_reader, standing in for http_range_reader)."""
import json
import zipfile

import pytest

dat = pytest.importorskip("svo.data")


def make_zip(path, files):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)


def files_fixture():
    import numpy as np
    rng = np.random.default_rng(1)
    out = {}
    for seq in ("03",):
        for cam in (0, 1):
            for fr in range(4):
                out[f"dataset/sequences/{seq}/image_{cam}/{fr:06d}.png"] = rng.bytes(200 + fr)
    out["dataset/sequences/03/times.txt"] = b"0.0\n0.1\n0.2\n0.3\n"
    return out


def test_group_contiguous_respects_max_range(tmp_path):
    p = tmp_path / "a.zip"
    files = files_fixture()
    make_zip(p, files)
    read, size = dat.file_range_reader(p)
    idx = dat.zip_index(read, size)
    entries = list(idx.values())
    groups = dat._group_contiguous(entries, max_range=1)  # force one entry per group
    assert sum(len(g) for _, _, g in groups) == len(entries)
    for start, end, group in groups:
        assert end > start
        for e in group:
            assert e.header_offset >= start

    big_groups = dat._group_contiguous(entries, max_range=10_000_000)
    assert len(big_groups) == 1  # everything fits in one big coalesced range


def test_fetch_archive_writes_files_and_manifest_then_skips_on_rerun(tmp_path, monkeypatch):
    monkeypatch.setattr(dat, "REPO_ROOT", tmp_path.resolve())
    p = tmp_path / "a.zip"
    files = files_fixture()
    make_zip(p, files)
    read, size = dat.file_range_reader(p)
    idx = dat.zip_index(read, size)

    root = tmp_path / "out"
    manifest_path = tmp_path / "MANIFEST.json"
    manifest = dat._load_manifest(manifest_path)
    url = "file://a.zip"

    items = [(root / name.split("/", 1)[1], idx[name]) for name in files]
    dat.fetch_archive(read, size, url, items, max_range=1024, manifest=manifest,
                       manifest_path=manifest_path)

    for name, data in files.items():
        dest = root / name.split("/", 1)[1]
        assert dest.read_bytes() == data

    saved = json.loads(manifest_path.read_text())
    assert len(saved["files"]) == len(files)

    # Re-run with a reader that explodes if called: everything should be skipped.
    def exploding_read(offset, length):
        raise AssertionError("should not re-fetch already-verified files")

    manifest2 = dat._load_manifest(manifest_path)
    dat.fetch_archive(exploding_read, size, url, items, max_range=1024, manifest=manifest2,
                       manifest_path=manifest_path)


def test_needs_fetch_when_file_present_but_unrecorded(tmp_path, monkeypatch):
    monkeypatch.setattr(dat, "REPO_ROOT", tmp_path.resolve())
    p = tmp_path / "a.zip"
    files = files_fixture()
    make_zip(p, files)
    read, size = dat.file_range_reader(p)
    idx = dat.zip_index(read, size)
    name = next(iter(files))
    entry = idx[name]

    dest = tmp_path / "loose.png"
    dest.write_bytes(b"stale, not from a verified fetch")
    manifest = {"files": {}}
    assert dat._needs_fetch(dest, entry, "url", manifest) is True


def test_verify_detects_tampering(tmp_path, monkeypatch):
    monkeypatch.setattr(dat, "REPO_ROOT", tmp_path.resolve())
    p = tmp_path / "a.zip"
    files = files_fixture()
    make_zip(p, files)
    read, size = dat.file_range_reader(p)
    idx = dat.zip_index(read, size)

    root = tmp_path / "out"
    manifest_path = tmp_path / "MANIFEST.json"
    manifest = dat._load_manifest(manifest_path)
    items = [(root / name.split("/", 1)[1], idx[name]) for name in files]
    dat.fetch_archive(read, size, "u", items, max_range=1024, manifest=manifest,
                       manifest_path=manifest_path)

    monkeypatch.chdir(tmp_path)
    assert dat.verify(root=root, manifest_path=manifest_path) == 0

    any_dest = next(iter(items))[0]
    any_dest.write_bytes(b"tampered")
    assert dat.verify(root=root, manifest_path=manifest_path) == 1
