"""`python -m svo.batch confound`: the plumbing of the A1 rerun, checked before it is paid for.

The real rerun is three full tuning sequences (about 2400 frames), so everything that can go
wrong in the wiring is exercised here instead of being discovered on the real run:

- a short real pass over sequence 04 (tuning smoke data, never a report sequence) writes a
  `posthoc-tuning` run folder whose step_cov.npz carries S_a2, S_b2 and s_px, with
  S_a2 == S_a * (sigma_px / s)^2 on every step, the identity that defines the (a2) corner;
- the reproduction gate refuses a rerun whose k_t(a)/k_t(b) drift from the frozen fit, and logs
  nothing when it does;
- on a reproducing run, the ledger gets one row per number, on the tuning label, with the
  baselines the 2x2 argument needs (a2 against b, b2 against a) and sqrt(k) beside each k.

Nothing here appends to results/experiments.csv: the real pass is a separate compute step.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from svo import batch
from svo import run as runner

REPO_ROOT = Path(__file__).resolve().parents[2]
SMOKE_SEQ, SMOKE_FRAMES = "04", (0, 40)


def _frozen_or_skip():
    p = REPO_ROOT / "configs" / "frozen-v1.json"
    if not p.is_file():
        pytest.skip("configs/frozen-v1.json is not present")
    return json.loads(p.read_text(encoding="utf-8"))["config"]


def _smoke_data_or_skip():
    root = Path(runner.DEFAULT_DATA_ROOT)
    if not (root / "sequences" / SMOKE_SEQ / "calib.txt").is_file():
        pytest.skip(f"KITTI sequence {SMOKE_SEQ} is not on disk")
    return root


def test_confound_smoke_on_04_writes_the_four_corners_and_s_px(tmp_path):
    """One real 40-frame pass. 04 is smoke-only tuning data and cannot reproduce the frozen k,
    so the subcommand is expected to stop at the reproduction gate with code 3 -- after writing
    the run folder, which is what this test is about."""
    cfg = _frozen_or_skip()
    data_root = _smoke_data_or_skip()
    rc = batch.main(["confound", "--runs", f"{SMOKE_SEQ}:{SMOKE_FRAMES[0]}:{SMOKE_FRAMES[1]}",
                     "--data-root", str(data_root), "--out", str(tmp_path),
                     "--preload", "off", "--no-log"])
    assert rc == 3, "04 must not pass the reproduction gate built for the tuning fit"

    d = tmp_path / f"{SMOKE_SEQ}_{SMOKE_FRAMES[0]}-{SMOKE_FRAMES[1]}_posthoc-tuning"
    assert (d / "summary.json").is_file()
    with np.load(d / "step_cov.npz") as z:
        for key in ("S_a", "S_b", "S_a2", "S_b2", "s_px", "step_ok"):
            assert key in z.files, key
        Sa, Sa2, Sb, Sb2 = z["S_a"], z["S_a2"], z["S_b"], z["S_b2"]
        s, ok = z["s_px"], z["step_ok"].astype(bool)
    n = SMOKE_FRAMES[1] - SMOKE_FRAMES[0] - 1
    assert Sa.shape == Sa2.shape == (n, 6, 6) and s.shape == (n,)
    assert ok.any(), "the smoke pass produced no step with a covariance"
    assert np.isfinite(s[ok]).all() and (s[ok] > 0).all()
    assert np.isnan(s[~ok]).all()

    sigma_px = float(cfg["sigma_px"])
    for i in np.flatnonzero(ok):
        np.testing.assert_allclose(Sa2[i], Sa[i] * (sigma_px / s[i]) ** 2, rtol=1e-9, atol=0.0)
        # (b2) uses the step's own s in both terms, so it is strictly larger than (b), which
        # asserts a sigma_px well below the residual scale. This is finding A1 in one line.
        assert s[i] > sigma_px
        assert np.trace(Sb2[i][3:, 3:]) > np.trace(Sb[i][3:, 3:])


# ---------------------------------------------------------------------------------------
# The gate and the ledger rows, without paying for a VO pass
# ---------------------------------------------------------------------------------------

def _synthetic_run(n_steps: int = 30, seed: int = 11) -> batch.SeqRun:
    """A SeqRun shaped like a confound pass: four models, a per-step s, a noisy straight line."""
    rng = np.random.default_rng(seed)
    T = np.eye(4)
    T[:3, 3] = (0.0, 0.0, 1.0)
    poses = np.stack([np.linalg.matrix_power(T, i) for i in range(n_steps + 1)])
    gt = np.array(poses)
    gt[:, :3, 3] += rng.normal(0.0, 0.02, (n_steps + 1, 3))
    var = {"a": 1e-4, "a2": 4e-6, "b": 2e-4, "b2": 9e-4}
    S = {m: np.tile(np.eye(6) * v, (n_steps, 1, 1)) for m, v in var.items()}
    return batch.SeqRun(seq="03", start=0, stop=n_steps + 1, cfg={}, poses=poses, gt=gt,
                        stats=[], fallback_count=0, step_ok=np.ones(n_steps, bool), S=S,
                        inlier_depth=np.full(n_steps, 20.0), n_inliers=np.full(n_steps, 100),
                        s_px=np.linspace(0.20, 0.40, n_steps))


def _patch_run(monkeypatch, tmp_path, ledger_value):
    """Replace the VO pass, the ledger read and the ledger write; keep everything else real."""
    run = _synthetic_run()
    monkeypatch.setattr(batch, "run_sequence", lambda *args, **kw: run)
    monkeypatch.setattr(batch, "_ledger_value", lambda rid, path=None: ledger_value)
    monkeypatch.setattr(batch, "REPO_ROOT", tmp_path)
    (tmp_path / "results").mkdir(parents=True, exist_ok=True)
    logged = []

    def fake_log_run(rows, path=None):
        ids = [f"r{900 + len(logged) + i:03d}" for i in range(len(rows))]
        logged.extend({**r, "run_id": i} for r, i in zip(rows, ids))
        return ids

    monkeypatch.setattr(batch, "log_run", fake_log_run)
    return run, logged


def _argv(tmp_path):
    return ["confound", "--runs", "03", "--out", str(tmp_path / "runs"), "--preload", "off"]


def test_reproduction_gate_refuses_a_drifting_rerun(monkeypatch, tmp_path):
    _frozen_or_skip()
    _, logged = _patch_run(monkeypatch, tmp_path, ledger_value=1.0)
    assert batch.main(_argv(tmp_path)) == 3
    assert logged == [], "a rerun that does not reproduce the frozen k must log nothing"
    assert not (tmp_path / "results" / "confound.json").exists()


def test_reproducing_rerun_logs_one_row_per_number_with_its_comparand(monkeypatch, tmp_path):
    _frozen_or_skip()
    # A tolerance wide enough that any finite reference passes: the gate itself is tested above,
    # and what this test is about is the rows a passing rerun writes.
    monkeypatch.setattr(batch, "CONFOUND_REPRO_RTOL", 1e9)
    run, logged = _patch_run(monkeypatch, tmp_path, ledger_value=1.0)
    assert batch.main(_argv(tmp_path)) == 0

    by_metric = {r["metric"]: r for r in logged}
    want = ({f"k_t_model_{m}" for m in batch.CONFOUND_ALL}
            | {f"sigma_too_small_factor_model_{m}" for m in batch.CONFOUND_ALL}
            | {"residual_scale_px_median", "residual_scale_px_q90"})
    assert set(by_metric) == want
    assert len(logged) == len(want), "one row per number, no duplicates"

    for r in logged:
        assert "[post-hoc] " in r["notes"]
        assert r["arm"].startswith("post-hoc ")
        assert (r["sequence"], r["frames"]) == ("03+06+00 tuning", "tuning")

    # The reproduced corners cite the frozen rows; each new corner cites the corner it differs
    # from in the landmark term alone; every sqrt(k) cites its own k.
    assert by_metric["k_t_model_a"]["baseline_run_id"] == batch.CONFOUND_REPRO["a"]
    assert by_metric["k_t_model_b"]["baseline_run_id"] == batch.CONFOUND_REPRO["b"]
    assert (by_metric["k_t_model_a2"]["baseline_run_id"]
            == by_metric["k_t_model_b"]["run_id"])
    assert (by_metric["k_t_model_b2"]["baseline_run_id"]
            == by_metric["k_t_model_a"]["run_id"])
    for m in batch.CONFOUND_ALL:
        k = by_metric[f"k_t_model_{m}"]
        f = by_metric[f"sigma_too_small_factor_model_{m}"]
        assert f["baseline_run_id"] == k["run_id"]
        assert f["value"] == pytest.approx(np.sqrt(k["value"]), rel=1e-12)

    # The scale rows are the pooled per-step s of the pass, and k is the fit on its own windows.
    s = run.s_px
    assert by_metric["residual_scale_px_median"]["value"] == pytest.approx(float(np.median(s)))
    assert by_metric["residual_scale_px_q90"]["value"] == pytest.approx(
        float(np.quantile(s, 0.9)))
    recs = batch.window_records(run, 10)
    for m in batch.CONFOUND_ALL:
        from svo import nees
        want_k = nees.fit_k([r[f"nees_t_{m}"] for r in recs], dof=3)
        assert by_metric[f"k_t_model_{m}"]["value"] == pytest.approx(want_k, rel=1e-12)

    blob = json.loads((tmp_path / "results" / "confound.json").read_text(encoding="utf-8"))
    assert blob["tag"] == "posthoc-tuning"
    assert set(blob["k_t"]) == set(batch.CONFOUND_ALL)
