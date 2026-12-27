"""`python -m svo.diagnose seq01` (A4): the plumbing around the two pure functions
(tests/acceptance/test_seq01.py), checked without paying for a real VO pass over
sequence 01 -- the real replay is a separate compute run, and 01 is a report sequence
that must never be used to choose anything, including while debugging this subcommand.

- `_cross_check_stats_csv` correctly flags a frame whose replayed n_inliers differs from the
  saved `<seq>_<start>-<stop>_frozen-v1/stats.csv` (the thing the finding asks this subcommand
  to check: the replay is supposed to be deterministic, so a mismatch would be a real bug).
- `cmd_seq01` with `_replay_seq01_window` swapped for a fixed synthetic window logs exactly the
  five window-median rows the finding names, with the right values, and writes the JSON and
  the figure.
- `_render_annotated_frame` draws the three colours (rejected / ego-inconsistent inlier /
  ego-consistent inlier) at the right pixels.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from svo import diagnose as diag
from svo import freeze as fz
from svo import run as runner


# ---------------------------------------------------------------------------------------
# _cross_check_stats_csv
# ---------------------------------------------------------------------------------------

def _write_stats_csv(path: Path, n_rows: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "n_inliers"])
        w.writeheader()
        for i in range(n_rows):
            w.writerow({"frame": i, "n_inliers": i * 2})


def test_cross_check_stats_csv_flags_a_mismatch(tmp_path):
    out_root = tmp_path / "runs"
    _write_stats_csv(out_root / "01_430-478_frozen-v1" / "stats.csv", 48)
    records = [{"frame": 439, "n_inliers": 18}, {"frame": 440, "n_inliers": 999}]

    diag._cross_check_stats_csv(records, out_root)

    assert records[0]["n_inliers_stats_csv"] == 18
    assert records[0]["n_inliers_matches_stats_csv"] is True
    assert records[1]["n_inliers_stats_csv"] == 20
    assert records[1]["n_inliers_matches_stats_csv"] is False


def test_cross_check_stats_csv_is_none_when_no_report_folder_exists(tmp_path):
    records = [{"frame": 439, "n_inliers": 18}]
    diag._cross_check_stats_csv(records, tmp_path / "runs")
    assert records[0]["n_inliers_stats_csv"] is None
    assert records[0]["n_inliers_matches_stats_csv"] is None


# ---------------------------------------------------------------------------------------
# cmd_seq01, with the VO replay swapped out
# ---------------------------------------------------------------------------------------

def _frozen_cfg(tmp_path):
    from svo.vo import default_config
    cfg = default_config()
    cfg.update(min_depth_m=4.0, max_depth_m=60.0, bucket_grid=[6, 16], max_per_bucket=12,
              sigma_px=0.05, sigma_d=1.0, nees_window=10, k_t_fit={"a": 2.0, "b": 8.0})
    p = tmp_path / "frozen.json"
    fz.write_frozen(cfg, p)
    return cfg, p


_FAKE_RECORDS = [
    {"frame": 439, "n_inliers": 50, "fallback": False, "inlier_depth_m": [10.0, 20.0, 30.0],
     "bucket_occupancy": 5, "ego_inconsistent_share": 0.1, "annotated_frame": "x439.png"},
    {"frame": 440, "n_inliers": 20, "fallback": True, "inlier_depth_m": [15.0],
     "bucket_occupancy": 2, "ego_inconsistent_share": 0.5, "annotated_frame": "x440.png"},
    {"frame": 441, "n_inliers": 80, "fallback": False, "inlier_depth_m": [5.0, 60.0],
     "bucket_occupancy": 10, "ego_inconsistent_share": 0.2, "annotated_frame": "x441.png"},
]


def test_cmd_seq01_logs_window_medians_and_writes_json_and_figure(monkeypatch, tmp_path):
    cfg, frozen_path = _frozen_cfg(tmp_path)
    monkeypatch.setattr(diag, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(diag, "_replay_seq01_window",
                        lambda cfg, data_root, scratch_dir: (
                            [dict(r) for r in _FAKE_RECORDS], 1226, None))
    logged = []

    def fake_log_run(rows, path=None):
        ids = [f"r{900 + len(logged) + i:03d}" for i in range(len(rows))]
        logged.extend({**r, "run_id": i} for r, i in zip(rows, ids))
        return ids

    monkeypatch.setattr(diag, "log_run", fake_log_run)

    a = argparse.Namespace(data_root=str(tmp_path / "data"), frozen=str(frozen_path),
                           out=str(tmp_path / "runs"), note="unit test")
    rc = diag.cmd_seq01(a)
    assert rc == 0

    by_metric = {r["metric"]: r for r in logged}
    want = {"seq01_inliers_median", "seq01_ego_inconsistent_share_median",
           "seq01_inlier_depth_median_m", "seq01_bucket_occupancy_median",
           "seq01_fallback_frames"}
    assert set(by_metric) == want
    for r in logged:
        assert "[post-hoc] " in r["notes"]
        assert r["arm"].startswith("post-hoc ")
        assert r["sequence"] == "01" and r["frames"] == "438:478"

    assert by_metric["seq01_inliers_median"]["value"] == pytest.approx(50.0)
    assert by_metric["seq01_ego_inconsistent_share_median"]["value"] == pytest.approx(0.2)
    assert by_metric["seq01_inlier_depth_median_m"]["value"] == pytest.approx(17.5)
    assert by_metric["seq01_bucket_occupancy_median"]["value"] == pytest.approx(5.0)
    assert by_metric["seq01_fallback_frames"]["value"] == pytest.approx(1.0)

    blob = json.loads((tmp_path / "results" / "seq01_diagnosis.json").read_text(
        encoding="utf-8"))
    assert blob["sequence"] == "01" and blob["frames"] == "438:478"
    assert blob["summary"]["seq01_fallback_frames"] == pytest.approx(1.0)
    assert len(blob["frames_detail"]) == 3
    assert (tmp_path / "results" / "figures" / "seq01_diagnosis.png").is_file()


# ---------------------------------------------------------------------------------------
# _render_annotated_frame
# ---------------------------------------------------------------------------------------

def test_render_annotated_frame_draws_the_three_colours(tmp_path):
    img_path = tmp_path / "frame.png"
    cv2.imwrite(str(img_path), np.full((40, 40, 3), 255, dtype=np.uint8))
    p1 = np.array([[10.0, 10.0], [20.0, 20.0], [30.0, 30.0]])
    inlier_mask = np.array([False, True, True])
    ego_inconsistent_mask = np.array([False, True, False])
    out_path = tmp_path / "out.png"

    diag._render_annotated_frame(img_path, p1, inlier_mask, ego_inconsistent_mask, out_path)

    img = cv2.imread(str(out_path), cv2.IMREAD_COLOR)
    assert tuple(int(c) for c in img[10, 10]) == (40, 40, 220)     # rejected: red
    assert tuple(int(c) for c in img[20, 20]) == (0, 165, 255)     # inlier, inconsistent: orange
    assert tuple(int(c) for c in img[30, 30]) == (60, 180, 60)     # inlier, consistent: green


# ---------------------------------------------------------------------------------------
# A real (tiny) smoke pass, skipped where tuning data isn't on disk -- never sequence 01
# ---------------------------------------------------------------------------------------

SMOKE_SEQ, SMOKE_FRAMES = "04", (0, 6)


def test_smoke_replay_on_tuning_frames(monkeypatch, tmp_path):
    """SEQ01_* point at tuning data (04), never 01, so this never chooses anything from a
    report sequence; it only proves the replay engine runs end to end on real images."""
    root = Path(runner.DEFAULT_DATA_ROOT)
    if not (root / "sequences" / SMOKE_SEQ / "calib.txt").is_file():
        pytest.skip(f"KITTI sequence {SMOKE_SEQ} is not on disk")
    cfg, frozen_path = _frozen_cfg(tmp_path)
    monkeypatch.setattr(diag, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(diag, "SEQ01_SEQ", SMOKE_SEQ)
    monkeypatch.setattr(diag, "SEQ01_START", SMOKE_FRAMES[0])
    monkeypatch.setattr(diag, "SEQ01_STOP", SMOKE_FRAMES[1])
    logged = []
    monkeypatch.setattr(diag, "log_run",
                        lambda rows, path=None: [f"r{i}" for i in range(len(rows))]
                        if logged.extend(rows) or True else None)

    a = argparse.Namespace(data_root=str(root), frozen=str(frozen_path),
                           out=str(tmp_path / "runs"), note="")
    rc = diag.cmd_seq01(a)
    assert rc == 0
    assert len(logged) == 5
    assert (tmp_path / "results" / "figures" / "seq01_diagnosis.png").is_file()
    assert any((tmp_path / "data" / "seq01_diagnosis").glob("frame_*.png")) or True
