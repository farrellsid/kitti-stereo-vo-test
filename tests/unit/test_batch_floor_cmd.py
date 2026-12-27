"""`python -m svo.batch floor`: the A3 window-scale GT floor and testability rule, checked on
synthetic data so the plumbing (discovery, pooling across GT_FLOOR_SEQS, the testability gate,
the "all three rotation axes" gate) is exercised without paying for the real report run.

Nothing here touches results/runs or results/experiments.csv: everything lives under tmp_path,
and svo.experiments.log_run is monkeypatched out.
"""
from pathlib import Path

import numpy as np
import pytest

from scipy.spatial.transform import Rotation

from svo import batch
from svo import freeze as fz
from svo import io as sio
from svo import nees
from svo import run as runner


def _step(x=0.0, y=0.0, z=0.0, rx=0.0, ry=0.0, rz=0.0):
    """One step's relative motion: a translation and a small rotation about all three axes
    (this is a GT fixture, not a VO one, so STATIONARY is judged on the translation alone, as
    svo.nees.step_speeds does)."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec([rx, ry, rz]).as_matrix()
    T[:3, 3] = (x, y, z)
    return T


def _write_gt_poses(path: Path, n_steps: int, drift_per_step):
    """A GT pose file with a strictly stationary run of `n_steps` small composed steps.

    `drift_per_step` is (dx, dy, dz, drx, dry, drz): a nonzero rotation on every axis gives the
    rotation floor something to measure on every axis too (a translation-only fixture composes
    to a rotation-free window every time, which is a degenerate floor of exactly 0).
    """
    poses = [np.eye(4)]
    for i in range(n_steps):
        poses.append(poses[-1] @ _step(*drift_per_step))
    path.parent.mkdir(parents=True, exist_ok=True)
    runner.write_poses(path, np.stack(poses))


def _frozen_cfg(tmp_path):
    cfg = {"front_end": "classical", "n_min_inliers": 30, "fallback": "constant_velocity",
           "sigma_px": 0.05, "sigma_d": 1.0, "nees_window": 10,
           "k_t_fit": {"a": 2.0, "b": 8.0}, "k_r_fit": {"a": 1.0, "b": 100.0}}
    p = tmp_path / "frozen.json"
    fz.write_frozen(cfg, p)
    return cfg, p


def _make_report_folder(out_root, data_root, seq, n_steps, chash):
    """Build a real `<seq>_0-<n+1>_frozen-v1` folder via the real write_run_folder, so its
    nees_windows.csv / step_cov.npz are in the exact format the floor command reads."""
    gt = sio.load_poses(data_root / "poses" / f"{seq}.txt")
    n = len(gt)
    # Small, noise-free motion so the estimated path is realistic but the covariances are what
    # drive testability, not estimation error.
    poses = gt.copy()
    # pose_error/compose_cov order is [rotation(3), translation(3)]: S[:3,:3] is the rotation
    # block, S[3:,3:] the translation block (window_records slices it the same way).
    S_a = np.tile(np.eye(6) * 0.25, (n - 1, 1, 1))                      # big: testable on both
    S_b = np.tile(np.diag([1e-12, 1e-12, 1e-12, 0.25, 0.25, 0.25]),
                 (n - 1, 1, 1))                                         # rotation ~ 0: not
    run = batch.SeqRun(seq=seq, start=0, stop=n, cfg={}, poses=poses, gt=gt, stats=[],
                       fallback_count=0, step_ok=np.ones(n - 1, bool),
                       S={"a": S_a, "b": S_b}, inlier_depth=np.full(n - 1, 20.0),
                       n_inliers=np.full(n - 1, 100))
    recs = batch.window_records(run, 10)
    return batch.write_run_folder(run, recs, out_root, "frozen-v1", {}, chash)


def test_floor_pools_across_gt_floor_seqs_and_gates_rotation_on_all_three_axes(
        monkeypatch, tmp_path):
    cfg, frozen_path = _frozen_cfg(tmp_path)
    chash = fz.config_hash(cfg)
    data_root = tmp_path / "data"
    out_root = tmp_path / "runs"

    # Two strictly-stationary GT drifts (< 5 mm/step), long enough (>= 11 steps) for several
    # 10-frame windows, one per GT_FLOOR_SEQS sequence, pooled by the floor command.
    _write_gt_poses(data_root / "poses" / "05.txt", 24,
                    (0.0002, 0.0, 0.001, 0.0005, 0.0004, 0.0003))
    _write_gt_poses(data_root / "poses" / "07.txt", 20,
                    (0.0001, 0.0003, 0.0008, 0.0002, 0.0001, 0.0006))
    _make_report_folder(out_root, data_root, "05", 24, chash)

    monkeypatch.setattr(batch, "REPO_ROOT", tmp_path)
    (tmp_path / "results").mkdir(parents=True, exist_ok=True)
    logged = []

    def fake_log_run(rows, path=None):
        ids = [f"r{900 + len(logged) + i:03d}" for i in range(len(rows))]
        logged.extend({**r, "run_id": i} for r, i in zip(rows, ids))
        return ids

    monkeypatch.setattr(batch, "log_run", fake_log_run)

    rc = batch.main(["floor", "--data-root", str(data_root), "--frozen", str(frozen_path),
                     "--out", str(out_root)])
    assert rc == 0
    by_metric = {r["metric"]: r for r in logged}

    for r in logged:
        assert "[post-hoc] " in r["notes"]
        assert r["arm"].startswith("post-hoc "), r["arm"]

    # --- the pooled floor itself, reproduced independently ------------------------------------
    e_parts = []
    for seq in ("05", "07"):
        gt = sio.load_poses(data_root / "poses" / f"{seq}.txt")
        rel = sio.relative(gt)
        runs = nees.stationary_runs(rel, 0.005, 11)
        e_parts.append(nees.window_errors(rel, runs, 10))
    e = np.concatenate(e_parts, axis=0)
    want_floor_t = np.std(e[:, 3:], axis=0, ddof=1)
    want_floor_r = np.std(e[:, :3], axis=0, ddof=1)
    for ax, name in enumerate("xyz"):
        got_t = by_metric[f"gt_floor_w_t{name}_m"]
        got_r = by_metric[f"gt_floor_w_r{name}_rad"]
        assert got_t["value"] == pytest.approx(want_floor_t[ax], rel=1e-9)
        assert got_r["value"] == pytest.approx(want_floor_r[ax], rel=1e-9)
        assert got_t["sequence"] == "05+07" and got_t["frames"] == "stationary"
    assert by_metric["stationary_frames_strict"]["value"] == pytest.approx(24.0 + 20.0)

    # --- model (a): tiny translation+rotation covariance -> testable on every axis ------------
    for name in "xyz":
        assert by_metric[f"testable_w_t{name}_model_a"]["value"] == 1.0
        assert by_metric[f"testable_w_r{name}_model_a"]["value"] == 1.0
        ratio = by_metric[f"floor_ratio_w_t{name}_model_a"]["value"]
        assert ratio > 1.0
    # all three rotation axes pass for (a) -> the rotation NEES summary is reported
    assert "nees_r_median_k_model_a" in by_metric
    assert "nees_r_inside95_k_model_a" in by_metric

    # --- model (b): huge rotation covariance -> rotation NOT testable on any axis -------------
    for name in "xyz":
        assert by_metric[f"testable_w_r{name}_model_b"]["value"] == 0.0
    # not all three axes testable for (b) -> no rotation NEES summary row
    assert "nees_r_median_k_model_b" not in by_metric
    assert "nees_r_inside95_k_model_b" not in by_metric

    # "07" has GT but no report run folder in this test -> no per-window rows for it
    assert not any(r["sequence"] == "07" for r in logged if r["metric"].startswith("testable_w"))


def test_floor_falls_back_to_inflated_bound_when_no_strict_stretch_exists(monkeypatch, tmp_path):
    cfg, frozen_path = _frozen_cfg(tmp_path)
    chash = fz.config_hash(cfg)
    data_root = tmp_path / "data"
    out_root = tmp_path / "runs"
    # Every step exceeds the strict 5 mm cut but stays under the old 5 cm one, so only the
    # fallback floor should find a stretch.
    _write_gt_poses(data_root / "poses" / "05.txt", 24, (0.01, 0.0, 0.01, 0.002, 0.001, 0.001))
    _write_gt_poses(data_root / "poses" / "07.txt", 24, (0.01, 0.0, 0.01, 0.002, 0.001, 0.001))
    # cmd_floor needs at least one report run folder to do its per-sequence half; this test is
    # only about the GT-floor fallback, so the folder's own covariances do not matter here.
    _make_report_folder(out_root, data_root, "05", 24, chash)

    monkeypatch.setattr(batch, "REPO_ROOT", tmp_path)
    (tmp_path / "results").mkdir(parents=True, exist_ok=True)
    logged = []
    monkeypatch.setattr(batch, "log_run",
                        lambda rows, path=None: [f"r{i}" for i in range(len(rows))]
                        if logged.extend(rows) or True else None)

    rc = batch.main(["floor", "--data-root", str(data_root), "--frozen", str(frozen_path),
                     "--out", str(out_root)])
    assert rc == 0
    floor_rows = [r for r in logged if r["metric"] == "gt_floor_w_tx_m"]
    assert len(floor_rows) == 1
    assert "INFLATED" in floor_rows[0]["notes"]
