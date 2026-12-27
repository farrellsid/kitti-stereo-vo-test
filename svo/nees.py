"""NEES: is the VO's own uncertainty honest? Tests:
tests/acceptance/test_cov.py.

The normalised estimation error squared of a pose error e against its predicted covariance S is
e^T S^-1 e. If S is honest and the error is Gaussian, translation NEES (3 degrees of freedom)
follows chi2_3: mean 3, median about 2.366, and 95 % of samples inside
[chi2_3.ppf(0.025), chi2_3.ppf(0.975)] = [0.216, 9.348]. A NEES much above 3 means the
estimator is overconfident, below 3 that it is pessimistic.

Protocol:
- NON-OVERLAPPING 10-frame windows, so the samples are not correlated by construction.
- ONE numerical Jacobian of the whole window composition with respect to the stacked per-step
  xi (compose_cov), not a per-step compounding recursion.
- A single scalar k per model, fitted on TUNING windows only (fit_k), is then divided out; how
  far model (b) moves k towards 1 compared with model (a) is the headline.
- A GT noise floor (gt_floor / testable): KITTI's ground truth is itself noisy, so a component
  whose GT spread is as large as the VO's predicted sigma is reported as "not testable on
  KITTI GT" rather than as a result.

The independence assumption in compose_cov (steps treated as independent) is violated on real
data, because consecutive steps share an image: scripts/monte_carlo.py measures the size of
that violation on a synthetic chain and the number is reported, not hidden. Measured
(2026-06-12, 10-step windows, 500 trials per point): independence OVERSTATES the window
translation covariance by 1.05x in trace when a frame's two roles carry independent noise
(r256) and by 3.71x when they carry the same noise (r264), with rho = 0.25/0.5/0.75 at
1.29x/1.67x/2.34x (r258/r260/r262). The error is therefore conservative - window NEES flatters
both models - and the README quotes the bound rather than a single number.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import chi2

from svo import cov

__all__ = ["nees", "windows", "compose", "compose_cov", "fit_k", "summary", "bounds95",
           "inside95_flags", "gt_floor", "testable", "stationary_runs", "step_speeds",
           "step_rotation_rates", "window_errors", "window_floor", "testable_scaled"]

# Central-difference step for compose_cov's Jacobian. The composition is a product of rigid
# transforms, so truncation error is O(h^2 / 6) relative and roundoff O(eps / h); 1e-6 puts
# both near 1e-10, far inside the acceptance test's rtol of 1e-4 on the lever-arm case.
JACOBIAN_H = 1e-6


# ---------------------------------------------------------------------------------------
# The statistic
# ---------------------------------------------------------------------------------------

def nees(e, S) -> float:
    """e^T S^-1 e, solved rather than inverted."""
    e = np.asarray(e, dtype=np.float64).reshape(-1)
    S = np.asarray(S, dtype=np.float64).reshape(e.size, e.size)
    return float(e @ np.linalg.solve(S, e))


def bounds95(dof: int = 3):
    """The two-sided 95 % chi2 bounds the share-inside test uses."""
    return float(chi2.ppf(0.025, dof)), float(chi2.ppf(0.975, dof))


def summary(values, dof: int = 3) -> dict:
    """mean, median and the share inside the 95 % chi2_dof bounds (plus n and the bounds)."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    lo, hi = bounds95(dof)
    if v.size == 0:
        return {"n": 0, "mean": float("nan"), "median": float("nan"),
                "inside95": float("nan"), "lo": lo, "hi": hi}
    return {
        "n": int(v.size),
        "mean": float(np.mean(v)),
        "median": float(np.median(v)),
        "inside95": float(np.mean((v >= lo) & (v <= hi))),
        "lo": lo,
        "hi": hi,
    }


def inside95_flags(values, dof: int = 3) -> np.ndarray:
    """Per-sample 0/1 indicator of being inside the 95 % bounds (the bootstrap's input)."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    lo, hi = bounds95(dof)
    return ((v >= lo) & (v <= hi)).astype(np.float64)


def fit_k(values, dof: int = 3) -> float:
    """The single scale factor that puts the sample MEDIAN on the chi2_dof median.

    Median rather than mean because NEES is heavy-tailed: a handful of near-degenerate frames
    would otherwise set the calibration for the whole sequence. Fitted on TUNING windows only
    ("Calibration"); applying it is dividing the NEES by k.
    """
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    if v.size == 0:
        return float("nan")
    return float(np.median(v) / chi2(dof).median())


# ---------------------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------------------

def windows(n_rel: int, size: int = 10):
    """Non-overlapping FULL windows over n_rel relative motions: [(0, 10), (10, 20), ...].

    A trailing partial window is dropped: a shorter window has a different error scale, and
    including it would quietly mix two populations.
    """
    size = int(size)
    k = int(n_rel) // size
    return [(i * size, (i + 1) * size) for i in range(k)]


def compose(rel_T) -> np.ndarray:
    """rel_T[0] @ rel_T[1] @ ... : the motion over a whole window."""
    T = np.eye(4, dtype=np.float64)
    for R in np.asarray(rel_T, dtype=np.float64).reshape(-1, 4, 4):
        T = T @ R
    return T


def _compose_perturbed(rel_T, xi_stacked) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    for i, R in enumerate(rel_T):
        T = T @ cov.perturb(R, xi_stacked[6 * i:6 * i + 6])
    return T


def compose_cov(rel_T, rel_S, h: float = JACOBIAN_H):
    """Window motion and its covariance. -> (T_window (4,4), S_window (6,6)).

    S_window = J blkdiag(S_i) J^T = sum_i J_i S_i J_i^T, where J (6, 6k) is ONE central-difference
    Jacobian of pose_error(T_window, product of perturb(rel_T[i], xi_i)) with respect to the
    stacked xi of every step, evaluated at xi = 0. Steps are treated as independent, which is
    the assumption scripts/monte_carlo.py quantifies.
    """
    rel_T = np.asarray(rel_T, dtype=np.float64).reshape(-1, 4, 4)
    rel_S = np.asarray(rel_S, dtype=np.float64).reshape(-1, 6, 6)
    k = len(rel_T)
    if len(rel_S) != k:
        raise ValueError(f"{k} motions but {len(rel_S)} covariances")
    T0 = compose(rel_T)
    if k == 0:
        return T0, np.zeros((6, 6))

    J = np.empty((6, 6 * k), dtype=np.float64)
    xi = np.zeros(6 * k, dtype=np.float64)
    for c in range(6 * k):
        xp, xm = xi.copy(), xi.copy()
        xp[c], xm[c] = h, -h
        J[:, c] = (cov.pose_error(T0, _compose_perturbed(rel_T, xp))
                   - cov.pose_error(T0, _compose_perturbed(rel_T, xm))) / (2.0 * h)

    S = np.zeros((6, 6), dtype=np.float64)
    for i in range(k):
        Ji = J[:, 6 * i:6 * i + 6]
        S += Ji @ rel_S[i] @ Ji.T
    return T0, 0.5 * (S + S.T)


# ---------------------------------------------------------------------------------------
# The ground-truth noise floor
# ---------------------------------------------------------------------------------------

def gt_floor(translations) -> np.ndarray:
    """Per-axis std of the given relative translations: the GT noise floor.

    Fed the GT relative motions of a STATIONARY stretch, where the true motion is zero, so the
    spread that remains is the ground truth's own noise. Whether OXTS smooths or clamps while
    stopped is UNVERIFIED and the report says so.
    """
    t = np.asarray(translations, dtype=np.float64).reshape(-1, 3)
    return np.std(t, axis=0, ddof=1)


def testable(floor, predicted_std) -> np.ndarray:
    """True where the GT floor is SMALLER than the VO's predicted sigma, i.e. where a NEES on
    that component measures the estimator rather than the ground truth."""
    return np.asarray(floor, dtype=np.float64) < np.asarray(predicted_std, dtype=np.float64)


def window_errors(rel_gt, runs, window: int = 10) -> np.ndarray:
    """[rotvec, translation] of every `window`-step composed GT motion, for every window that
    lies inside a run. -> (n, 6) array (n = 0 if no run is at least `window` steps long).

    Windows SLIDE (every start s with a run (a, b): a <= s and s + window <= b), not just the
    non-overlapping ones compose_cov uses for NEES itself: the floor is a property of the GT
    noise process, and a sliding window uses every sample a stationary stretch offers.
    """
    rel_gt = np.asarray(rel_gt, dtype=np.float64).reshape(-1, 4, 4)
    window = int(window)
    I = np.eye(4, dtype=np.float64)
    out = [cov.pose_error(I, compose(rel_gt[s:s + window]))
           for a, b in runs for s in range(int(a), int(b) - window + 1)]
    return np.array(out, dtype=np.float64).reshape(-1, 6) if out else np.zeros((0, 6))


def window_floor(rel_gt, runs, window: int = 10):
    """Per-axis std (ddof=1) of the composed `window`-step GT motion, over every window lying
    inside a run (analysis A3, post-hoc 2026-06-12: the floor at the SAME scale NEES is
    computed at, replacing the old per-step floor). -> (floor_t (3,), floor_r (3,)).
    """
    e = window_errors(rel_gt, runs, window)
    if len(e) < 2:
        return np.full(3, np.nan), np.full(3, np.nan)
    return np.std(e[:, 3:], axis=0, ddof=1), np.std(e[:, :3], axis=0, ddof=1)


def testable_scaled(floor, predicted_std, k) -> np.ndarray:
    """True where the GT floor is SMALLER than sqrt(k) times the VO's predicted sigma (analysis
    A3, post-hoc 2026-06-12): the floor must be compared against the SCALED sigma, since that is
    the one the NEES test actually uses. Strict `<`, matching `testable`."""
    floor = np.asarray(floor, dtype=np.float64)
    pred = np.asarray(predicted_std, dtype=np.float64)
    return floor < (np.sqrt(float(k)) * pred)


def step_speeds(rel_T) -> np.ndarray:
    """Per-step translation magnitude (metres per frame)."""
    rel_T = np.asarray(rel_T, dtype=np.float64).reshape(-1, 4, 4)
    return np.linalg.norm(rel_T[:, :3, 3], axis=1)


def step_rotation_rates(rel_T) -> np.ndarray:
    """Per-step rotation magnitude (degrees per frame)."""
    rel_T = np.asarray(rel_T, dtype=np.float64).reshape(-1, 4, 4)
    if len(rel_T) == 0:
        return np.zeros(0)
    return np.degrees(Rotation.from_matrix(rel_T[:, :3, :3]).magnitude())


def stationary_runs(rel_T, max_step_m: float = 0.05, min_len: int = 20):
    """Contiguous stretches of (near) zero GT motion, longest first. -> [(start, stop), ...].

    `start`/`stop` index into rel_T (half-open). The plan expects one such stretch in 05
    (63 frames) and one in 07 (60 frames); they are found from GT speed rather than hard-coded
    frame numbers so the rule is reproducible on any sequence.
    """
    speed = step_speeds(rel_T)
    slow = speed < float(max_step_m)
    runs, start = [], None
    for i, s in enumerate(slow):
        if s and start is None:
            start = i
        elif not s and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(slow)))
    runs = [r for r in runs if r[1] - r[0] >= int(min_len)]
    return sorted(runs, key=lambda r: r[1] - r[0], reverse=True)
