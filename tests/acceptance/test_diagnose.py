"""Post-hoc analyses A2 / A5 / A7: the pure functions of svo/diagnose.py.

Interface (svo.diagnose):
- step_length_ratio(rel_est, rel_gt, min_gt_step_m=0.05) -> float: estimated-to-GT step-length
  ratio over the steps whose GT step is at least min_gt_step_m; slower steps are ignored.
- step_error_decomposition(rel_est, rel_gt) -> (mean (3,), resid_std (3,)): per-step translation
  error e_i = svo.cov.pose_error(rel_est[i], rel_gt[i])[3:] (the NEES convention, camera frame
  of the estimate), split into its mean and the std around that mean.
- ks_chi2(values, dof=3) -> (stat, p) equal to scipy.stats.kstest(values, chi2(dof).cdf).
- scale_corrected(rel, c) -> a NEW (N, 4, 4) array with translations divided by c, rotations
  and the bottom row untouched; the input is not modified.
- bootstrap_t_rel_ci(gt, est, block=20, B=2000, seed=20261224) -> (lo, hi) in percent (a dict
  with "lo"/"hi" is also accepted): moving-block bootstrap over per-start-frame mean segment
  errors (svo.evaluate.segment_errors). Same seed, same answer.
"""
import numpy as np
import pytest

diag = pytest.importorskip("svo.diagnose")
cov = pytest.importorskip("svo.cov")
ev = pytest.importorskip("svo.evaluate")

from scipy.spatial.transform import Rotation  # noqa: E402
from scipy.stats import chi2, kstest  # noqa: E402


def random_rel(n, seed, min_step=0.3):
    rng = np.random.default_rng(seed)
    rel = np.tile(np.eye(4), (n, 1, 1))
    rel[:, :3, :3] = Rotation.from_rotvec(rng.normal(0, 0.02, (n, 3))).as_matrix()
    t = rng.normal(0, 0.1, (n, 3))
    t[:, 2] = rng.uniform(min_step, 1.5, n)
    rel[:, :3, 3] = t
    return rel


def lohi(r):
    if isinstance(r, dict):
        return float(r["lo"]), float(r["hi"])
    r = list(r)
    return float(r[-2]), float(r[-1])


def test_step_length_ratio_ignores_slow_steps():
    gt = random_rel(60, 1)
    slow = np.arange(0, 60, 6)                       # 10 slow steps, GT < 0.05 m
    gt[slow, :3, 3] = gt[slow, :3, 3] / np.linalg.norm(gt[slow, :3, 3], axis=1)[:, None] * 0.02
    est = gt.copy()
    est[:, :3, 3] *= 1.02
    est[slow, :3, 3] = gt[slow, :3, 3] * 5.0          # wildly off, must not count
    assert diag.step_length_ratio(est, gt) == pytest.approx(1.02, rel=1e-9)
    assert diag.step_length_ratio(est, gt, min_gt_step_m=0.05) == pytest.approx(1.02, rel=1e-9)


def test_step_error_decomposition_recovers_planted_offset():
    gt = random_rel(80, 2)
    delta = np.array([0.03, -0.01, 0.05])
    xi = np.concatenate([np.zeros(3), delta])
    # rel_gt = perturb(rel_est, xi)  <=>  rel_est = rel_gt @ inv(E(xi)), so that
    # pose_error(rel_est, rel_gt) == xi on every step: a constant camera-frame offset.
    est = np.stack([g @ np.linalg.inv(cov.E(xi)) for g in gt])
    mean, resid = diag.step_error_decomposition(est, gt)
    np.testing.assert_allclose(mean, delta, atol=1e-12)
    np.testing.assert_allclose(resid, 0.0, atol=1e-9)


def test_ks_chi2_matches_scipy():
    rng = np.random.default_rng(3)
    v = rng.chisquare(3, 400) * 1.3
    stat, p = diag.ks_chi2(v, 3)
    ref = kstest(v, chi2(3).cdf)
    assert stat == pytest.approx(ref.statistic, rel=1e-12)
    assert p == pytest.approx(ref.pvalue, rel=1e-9)


def test_scale_corrected_divides_translations_only():
    rel = random_rel(20, 4)
    before = rel.copy()
    out = diag.scale_corrected(rel, 1.25)
    assert np.array_equal(rel, before)               # input untouched
    np.testing.assert_allclose(out[:, :3, 3], rel[:, :3, 3] / 1.25, rtol=1e-15)
    assert np.array_equal(out[:, :3, :3], rel[:, :3, :3])
    assert np.array_equal(out[:, 3, :], rel[:, 3, :])


def straight(n, step=1.0):
    P = np.tile(np.eye(4), (n, 1, 1))
    P[:, 2, 3] = np.arange(n) * step
    return P


def per_start_mean_pct(gt, est):
    by = {}
    for e in ev.segment_errors(gt, est):
        by.setdefault(e.first, []).append(e.t_err)
    return float(np.mean([np.mean(v) for v in by.values()])) * 100.0


def test_bootstrap_ci_brackets_constant_error_and_is_deterministic():
    gt = straight(1000)
    # Zero error: every resample is 0, so the CI is exactly the point.
    lo, hi = lohi(diag.bootstrap_t_rel_ci(gt, gt.copy(), block=20, B=200, seed=20261224))
    assert lo == pytest.approx(0.0, abs=1e-12) and hi == pytest.approx(0.0, abs=1e-12)

    # A constant 1% scale error: every segment error lies in [1.0, 1.01] % (a KITTI segment
    # ends at the first frame STRICTLY past its length), so the CI must too, and it must
    # bracket the statistic it resamples (the mean of the per-start-frame mean errors).
    est = gt.copy()
    est[:, 2, 3] *= 1.01
    lo, hi = lohi(diag.bootstrap_t_rel_ci(gt, est, block=20, B=2000, seed=20261224))
    assert 1.0 <= lo <= per_start_mean_pct(gt, est) <= hi <= 1.01 + 1e-12

    rng = np.random.default_rng(5)
    noisy = gt.copy()
    noisy[:, :3, 3] += np.cumsum(rng.normal(0, 0.05, (1000, 3)), axis=0)
    r1 = lohi(diag.bootstrap_t_rel_ci(gt, noisy, block=20, B=300, seed=20261224))
    r2 = lohi(diag.bootstrap_t_rel_ci(gt, noisy, block=20, B=300, seed=20261224))
    assert r1 == r2
    assert r1[0] < per_start_mean_pct(gt, noisy) < r1[1]
