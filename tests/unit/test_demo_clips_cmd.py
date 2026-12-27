"""`python -m svo.demo clips`: the plumbing behind the demo's "Watch it drive" scrubber,
checked on a tiny synthetic sequence instead of the real two clips (the real replay is a
separate, slower compute run).

- A synthetic 5-frame "00" run folder (step_cov.npz with S_a/S_b/poses/step_ok) plus a matching
  tiny image set and GT poses stands in for a saved `<seq>_<start>-<stop>_frozen-v1` folder.
- `_replay_clip_frames` is swapped for a fixed fake (frame 0 excluded, on purpose: the first
  frame of any window has no VO step, the same convention svo.diagnose's seq01 replay uses, so
  this also exercises `cmd_clips`'s fallback image-read path).
- The written clips.json has the shape the demo page expects: thumbnails
  <= 400 px wide, est/gt positions, and an ellipse (a/b x raw/scaled) once two or more steps
  have accumulated since the clip start, null at the clip's own first frame.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from svo import demo
from svo import freeze as fz
from svo import report as rpt
from svo import run as runner


def _write_image(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((60, 80, 3), value, dtype=np.uint8)
    cv2.imwrite(str(path), img)


def _write_calib(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "P0: 300 0 40 0 0 300 30 0 0 0 1 0\n"
        "P1: 300 0 40 -150 0 300 30 0 0 0 1 0\n"
        "P2: 300 0 40 -150 0 300 30 0 0 0 1 0\n"
        "P3: 300 0 40 -150 0 300 30 0 0 0 1 0\n"
        "Tr: 1 0 0 0 0 1 0 0 0 0 1 0\n",
        encoding="utf-8")


def _make_fixture(tmp_path, seq="00", n=5):
    data_root = tmp_path / "data"
    for k in range(n):
        _write_image(data_root / "sequences" / seq / "image_0" / f"{k:06d}.png", 40 + k)
        _write_image(data_root / "sequences" / seq / "image_1" / f"{k:06d}.png", 40 + k)
    _write_calib(data_root / "sequences" / seq / "calib.txt")

    poses = np.tile(np.eye(4), (n, 1, 1))
    poses[:, 2, 3] = np.arange(n, dtype=np.float64)          # translate along z, 1 m/frame
    gt = poses.copy()
    gt[:, 0, 3] = 0.02 * np.arange(n, dtype=np.float64)       # a little GT drift along x
    (data_root / "poses").mkdir(parents=True, exist_ok=True)
    runner.write_poses(data_root / "poses" / f"{seq}.txt", gt)

    out_root = tmp_path / "runs"
    run_dir = out_root / f"{seq}_0-{n}_frozen-v1"
    run_dir.mkdir(parents=True, exist_ok=True)
    n_steps = n - 1
    Sa = np.tile(np.diag([1e-5, 1e-5, 1e-5, 0.01, 0.02, 0.03]), (n_steps, 1, 1))
    Sb = np.tile(np.diag([1e-5, 1e-5, 1e-5, 0.02, 0.03, 0.04]), (n_steps, 1, 1))
    np.savez_compressed(run_dir / "step_cov.npz", step_ok=np.ones(n_steps, dtype=bool),
                        poses=poses, inlier_depth=np.full(n_steps, 20.0),
                        n_inliers=np.full(n_steps, 50), S_a=Sa, S_b=Sb)
    runner.write_poses(run_dir / "poses_est.txt", poses)

    cfg_path = tmp_path / "frozen.json"
    from svo.vo import default_config
    cfg = default_config()
    cfg.update(k_t_fit={"a": 2.0, "b": 5.0})
    fz.write_frozen(cfg, cfg_path)
    return data_root, out_root, cfg_path


def test_clips_writes_thumbnails_and_clips_json(monkeypatch, tmp_path):
    data_root, out_root, frozen_path = _make_fixture(tmp_path)
    docs_dir = tmp_path / "docs"
    monkeypatch.setattr(demo, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(demo, "DOCS_DIR", docs_dir)
    monkeypatch.setattr(demo, "ASSETS_DIR", docs_dir / "assets")
    monkeypatch.setattr(demo, "CLIPS_JSON", docs_dir / "assets" / "clips.json")
    monkeypatch.setattr(demo, "CLIP_SPECS",
                        {"00_0-5": {"seq": "00", "start": 0, "stop": 5, "stride": 2}})

    left, _ = runner.sequence_frames(data_root, "00")

    def fake_replay(cfg, data_root_, seq, start, stop):
        assert (seq, start, stop) == ("00", 0, 5)
        return {
            2: (left[2], np.array([[10.0, 10.0], [20.0, 20.0]]), np.array([True, False])),
            4: (left[4], np.array([[15.0, 15.0]]), np.array([True])),
        }
    monkeypatch.setattr(demo, "_replay_clip_frames", fake_replay)

    a = argparse.Namespace(data_root=str(data_root), frozen=str(frozen_path), out=str(out_root))
    rc = demo.cmd_clips(a)
    assert rc == 0

    blob = json.loads((docs_dir / "assets" / "clips.json").read_text(encoding="utf-8"))
    clip = blob["clips"]["00_0-5"]
    assert "00_0-5_frozen-v1" in clip["run_dir"]
    assert clip["step_cov"].endswith("step_cov.npz")
    assert (tmp_path / clip["run_dir"]).is_dir()
    assert (tmp_path / clip["step_cov"]).is_file()

    frames = {f["frame"]: f for f in clip["frames"]}
    assert sorted(frames) == [0, 2, 4]

    for f in frames.values():
        assert len(f["est"]) >= 2 and all(np.isfinite(f["est"]))
        assert len(f["gt"]) >= 2 and all(np.isfinite(f["gt"]))
        thumb_path = docs_dir / f["thumb"]
        assert thumb_path.is_file()
        assert thumb_path.stat().st_size <= demo.THUMB_MAX_BYTES
        img = cv2.imread(str(thumb_path), cv2.IMREAD_UNCHANGED)
        assert img.shape[1] <= demo.THUMB_MAX_WIDTH

    # frame 0 is the clip's own start: no window has accumulated yet, so every ellipse is null.
    for m in ("a", "b"):
        for kind in ("raw", "scaled"):
            assert frames[0]["ellipse"][m][kind] is None

    # frames 2 and 4 each have >= 2 steps of accumulated (step_ok) covariance since the start.
    for fr in (2, 4):
        for m in ("a", "b"):
            for kind in ("raw", "scaled"):
                e = frames[fr]["ellipse"][m][kind]
                assert isinstance(e, list) and len(e) == 3
                assert all(np.isfinite(x) for x in e)
        # x sqrt(k) scaling: k_t (a)=2.0, (b)=5.0, so the scaled semi-axes are sqrt(k) times raw.
        raw_a, scaled_a = frames[fr]["ellipse"]["a"]["raw"], frames[fr]["ellipse"]["a"]["scaled"]
        assert scaled_a[0] == pytest.approx(raw_a[0] * np.sqrt(2.0), rel=1e-9)
        assert scaled_a[1] == pytest.approx(raw_a[1] * np.sqrt(2.0), rel=1e-9)


def test_clips_refuses_a_clip_outside_the_saved_run(monkeypatch, tmp_path):
    data_root, out_root, frozen_path = _make_fixture(tmp_path, n=5)
    monkeypatch.setattr(demo, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(demo, "DOCS_DIR", tmp_path / "docs")
    monkeypatch.setattr(demo, "ASSETS_DIR", tmp_path / "docs" / "assets")
    monkeypatch.setattr(demo, "CLIPS_JSON", tmp_path / "docs" / "assets" / "clips.json")
    monkeypatch.setattr(demo, "CLIP_SPECS",
                        {"00_0-9": {"seq": "00", "start": 0, "stop": 9, "stride": 1}})

    a = argparse.Namespace(data_root=str(data_root), frozen=str(frozen_path), out=str(out_root))
    with pytest.raises(SystemExit):
        demo.cmd_clips(a)


LEDGER_COLS = ["run_id", "date", "commit", "arm", "metric", "value", "baseline_run_id",
              "outcome", "notes", "config_hash", "sequence", "frames"]


def _write_ledger(path: Path, rows) -> None:
    """`rows`: [(arm, metric, value, sequence), ...] -> a minimal results/experiments.csv with
    sequential run ids, enough for svo.report.Ledger.get/cite to resolve every lookup
    svo.demo.cmd_build makes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    import csv
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LEDGER_COLS)
        w.writeheader()
        for i, (arm, metric, value, seq) in enumerate(rows, start=1):
            w.writerow({"run_id": f"r{i}", "date": "2026-06-12", "commit": "abc1234",
                       "arm": arm, "metric": metric, "value": value, "baseline_run_id": "",
                       "outcome": "kept", "notes": "[post-hoc] synthetic", "config_hash": "x",
                       "sequence": seq, "frames": "0:0"})


def _ledger_rows_for_build():
    from svo.batch import CONFOUND_SEQ_LABEL, FLOOR_SEQ_LABEL, MAD_MODEL
    return [
        ("frozen-v1 core", "t_rel_pct", 2.50, "05"),
        ("frozen-v1 core", "r_rel_deg100m", 1.00, "05"),
        ("B1", "t_rel_pct", 70.0, "05"),
        ("frozen-v1 stress", "t_rel_pct", 40.0, "01"),
        ("post-hoc A4", "seq01_ego_inconsistent_share_median", 0.90, "01"),
        ("post-hoc A4", "seq01_inliers_median", 50.0, "01"),
        ("post-hoc A1 model (a)", "sigma_too_small_factor_model_a", 40.0, CONFOUND_SEQ_LABEL),
        ("post-hoc A1 model (b)", "sigma_too_small_factor_model_b", 70.0, CONFOUND_SEQ_LABEL),
        ("post-hoc A1 model (a2)", "k_t_model_a2", 90000.0, CONFOUND_SEQ_LABEL),
        ("post-hoc A1 model (b2)", "k_t_model_b2", 280.0, CONFOUND_SEQ_LABEL),
        ("post-hoc A1 residual scale", "residual_scale_px_median", 0.38, CONFOUND_SEQ_LABEL),
        ("frozen-v1 model (a)", "k_t_model_a", 1500.0, "03+06+00"),
        ("frozen-v1 model (b)", "k_t_model_b", 6000.0, "03+06+00"),
        (f"frozen-v1 model ({MAD_MODEL})", f"k_t_model_{MAD_MODEL}", 170000.0, "03+06+00"),
        ("post-hoc A3 GT floor", "stationary_frames_strict", 61.0, FLOOR_SEQ_LABEL),
    ]


def _build_fixture(monkeypatch, tmp_path):
    data_root, out_root, frozen_path = _make_fixture(tmp_path, seq="05", n=6)
    docs_dir = tmp_path / "docs"
    ledger_path = tmp_path / "experiments.csv"
    _write_ledger(ledger_path, _ledger_rows_for_build())
    monkeypatch.setattr(demo, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(demo, "DOCS_DIR", docs_dir)
    monkeypatch.setattr(demo, "ASSETS_DIR", docs_dir / "assets")
    monkeypatch.setattr(demo, "CLIPS_JSON", docs_dir / "assets" / "clips.json")
    monkeypatch.setattr(demo, "LEDGER_PATH", ledger_path)
    (docs_dir / "assets").mkdir(parents=True, exist_ok=True)
    (docs_dir / "assets" / "clips.json").write_text(json.dumps({"clips": {
        "05_0-150": {"run_dir": "x", "step_cov": "x/step_cov.npz", "frames": []}}}),
        encoding="utf-8")
    return data_root, out_root, frozen_path, docs_dir


def test_build_assembles_real_page_and_removes_legacy(monkeypatch, tmp_path):
    data_root, out_root, frozen_path, docs_dir = _build_fixture(monkeypatch, tmp_path)
    legacy = tmp_path / "demo"
    (legacy / "assets").mkdir(parents=True)
    (legacy / "index.html").write_text("<html>old demo</html>", encoding="utf-8")
    (legacy / "assets" / "worst_1.png").write_bytes(b"\x89PNG\r\n")
    monkeypatch.setattr(demo, "LEGACY_DEMO_DIR", legacy)

    a = argparse.Namespace(data_root=str(data_root), frozen=str(frozen_path), out=str(out_root),
                           remove_legacy=True, blur_boxes=None)
    rc = demo.cmd_build(a)
    assert rc == 0

    page = (docs_dir / "index.html")
    assert page.is_file()
    html = page.read_text(encoding="utf-8")
    assert "two cameras" in html.lower()
    assert "fetch(" not in html and "XMLHttpRequest" not in html
    assert "window.DEMO_DATA" in html and "05_0-150" in html
    assert "40.00%" in html or "40.00" in html   # the highway-failure headline number

    lic = (docs_dir / "assets" / "LICENSE").read_text(encoding="utf-8")
    assert "CC BY-NC-SA 3.0" in lic and "Geiger" in lic and "downscaled" in lic.lower()

    assert not legacy.exists()


def test_build_blur_boxes_runs_without_error(monkeypatch, tmp_path):
    data_root, out_root, frozen_path, docs_dir = _build_fixture(monkeypatch, tmp_path)
    a = argparse.Namespace(data_root=str(data_root), frozen=str(frozen_path), out=str(out_root),
                           remove_legacy=False, blur_boxes=None)
    assert demo.cmd_build(a) == 0

    gallery_files = sorted((docs_dir / "assets").glob(f"{demo.GALLERY_PREFIX}_*.jpg"))
    assert gallery_files
    boxes_path = tmp_path / "boxes.json"
    boxes_path.write_text(json.dumps({gallery_files[0].name: [[0, 0, 5, 5]]}), encoding="utf-8")
    a2 = argparse.Namespace(data_root=str(data_root), frozen=str(frozen_path), out=str(out_root),
                            remove_legacy=False, blur_boxes=str(boxes_path))
    assert demo.cmd_build(a2) == 0
    img = cv2.imread(str(gallery_files[0]), cv2.IMREAD_COLOR)
    assert img is not None and img.shape[1] <= demo.THUMB_MAX_WIDTH
    assert gallery_files[0].stat().st_size <= demo.THUMB_MAX_BYTES


def test_headline_confound_sentence_pairs_a2_before_b():
    """Pins the pairing order of the above-the-fold confound sentence (found in a browser
    check): the second pairing must read "from {a2} to {b_}", not the reverse -- the reverse
    reads as model (b) becoming LESS honest, the wrong sign."""
    from svo.batch import CONFOUND_SEQ_LABEL

    def _row(arm, metric, value):
        return {"run_id": f"r{abs(hash((arm, metric)))% 10000}", "arm": arm, "metric": metric,
               "value": value, "sequence": CONFOUND_SEQ_LABEL}

    ledger = rpt.Ledger([
        _row("post-hoc A1 model (a)", "k_t_model_a", 111.0),
        _row("post-hoc A1 model (b)", "k_t_model_b", 5901.7),
        _row("post-hoc A1 model (a2)", "k_t_model_a2", 68847.6),
        _row("post-hoc A1 model (b2)", "k_t_model_b2", 22.0),
    ])
    html = demo._render_headline(ledger, {})
    second_pairing = html.split("at one noise scale")[1]
    assert second_pairing.index("68847.6") < second_pairing.index("5901.7")
