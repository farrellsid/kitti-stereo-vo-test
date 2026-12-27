"""MANIFEST.json keyed by repo-relative path, deduplicated.

Interface (svo.data):
- REPO_ROOT (Path): the root manifest keys are relative to (tests monkeypatch it).
- The writer (fetch_archive -> _record) keys every file by its path relative to REPO_ROOT, as
  posix ("data/sequences/03/image_0/000000.png"), whether the root it was given is absolute or
  relative (relative paths are taken from the current directory). Each archive's URL is stored
  once in the top-level "sources" table ({name: url}); a file record names its source and holds
  no URL itself.
- rekey(manifest_path) -> int and `python -m svo.data rekey [--manifest PATH]` (main(argv)
  returns the exit code): maps every key of an old manifest to its repo-relative form, merges
  duplicates, and REFUSES (returns 1, file byte-for-byte untouched) if two records for one path
  disagree on sha256 or size.
"""
import json
import zipfile
from pathlib import Path

import pytest

data = pytest.importorskip("svo.data")
if not hasattr(data, "rekey"):
    pytest.skip("svo.data.rekey not built yet", allow_module_level=True)

URL = "https://example.invalid/kitti/data_odometry_gray.zip"


def make_zip(path):
    files = {f"dataset/sequences/03/image_0/{i:06d}.png": bytes([i]) * (50 + i) for i in range(3)}
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, b in files.items():
            z.writestr(name, b)
    return files


def fetch_into(tmp_path, root):
    zp = tmp_path / "a.zip"
    files = make_zip(zp)
    read, size = data.file_range_reader(zp)
    idx = data.zip_index(read, size)
    manifest_path = tmp_path / "MANIFEST.json"
    manifest = data._load_manifest(manifest_path)
    items = [(root / name.split("/", 1)[1], idx[name]) for name in files]
    data.fetch_archive(read, size, URL, items, max_range=1 << 20, manifest=manifest,
                       manifest_path=manifest_path)
    return json.loads(manifest_path.read_text(encoding="utf-8")), files


def assert_relative_manifest(saved, files):
    want = {"data/" + n.split("/", 1)[1] for n in files}
    assert set(saved["files"]) == want
    assert list(saved["sources"].values()) == [URL]
    for rec in saved["files"].values():
        assert not any(isinstance(v, str) and "://" in v for v in rec.values())
        assert any(isinstance(v, str) and v in saved["sources"] for v in rec.values())


def test_writer_keys_relative_with_absolute_root(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "REPO_ROOT", tmp_path.resolve())
    monkeypatch.chdir(tmp_path)
    saved, files = fetch_into(tmp_path, (tmp_path / "data").resolve())
    assert_relative_manifest(saved, files)


def test_writer_keys_relative_with_relative_root(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "REPO_ROOT", tmp_path.resolve())
    monkeypatch.chdir(tmp_path)
    saved, files = fetch_into(tmp_path, Path("data"))
    assert_relative_manifest(saved, files)


def old_manifest(tmp_path, sha_b="aa" * 32, size_b=10):
    absolute = (tmp_path / "data" / "poses" / "00.txt").resolve().as_posix()
    return {"files": {
        absolute: {"member": "dataset/poses/00.txt", "sha256": "aa" * 32, "size": 10,
                   "source": URL},
        "data/poses/00.txt": {"member": "dataset/poses/00.txt", "sha256": sha_b,
                              "size": size_b, "source": URL},
        "data/poses/01.txt": {"member": "dataset/poses/01.txt", "sha256": "bb" * 32, "size": 7,
                              "source": URL},
    }}


def test_rekey_dedupes_absolute_and_relative(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "REPO_ROOT", tmp_path.resolve())
    monkeypatch.chdir(tmp_path)
    p = tmp_path / "MANIFEST.json"
    p.write_text(json.dumps(old_manifest(tmp_path)), encoding="utf-8")
    assert data.main(["rekey", "--manifest", str(p)]) == 0
    m = json.loads(p.read_text(encoding="utf-8"))
    assert set(m["files"]) == {"data/poses/00.txt", "data/poses/01.txt"}
    assert m["files"]["data/poses/00.txt"]["sha256"] == "aa" * 32
    assert m["files"]["data/poses/00.txt"]["size"] == 10
    assert list(m["sources"].values()) == [URL]
    for rec in m["files"].values():
        assert not any(isinstance(v, str) and "://" in v for v in rec.values())
    assert not list(tmp_path.glob("MANIFEST.json.*"))          # no temp file left behind


@pytest.mark.parametrize("sha_b,size_b", [("cc" * 32, 10), ("aa" * 32, 11)])
def test_rekey_refuses_on_disagreement(tmp_path, monkeypatch, sha_b, size_b):
    monkeypatch.setattr(data, "REPO_ROOT", tmp_path.resolve())
    monkeypatch.chdir(tmp_path)
    p = tmp_path / "MANIFEST.json"
    p.write_text(json.dumps(old_manifest(tmp_path, sha_b, size_b)), encoding="utf-8")
    before = p.read_bytes()
    assert data.main(["rekey", "--manifest", str(p)]) == 1
    assert p.read_bytes() == before
