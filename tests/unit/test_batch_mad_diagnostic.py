"""The diagnostic third covariance `freeze` carries (svo.batch.MAD_MODEL).

`python -m svo.batch freeze` is a compute run that costs several full VO passes, so the
plumbing that makes model (b)'s k reportable under BOTH noise estimators is checked here
instead of being discovered on the real run: a third covariance appears when (and only when)
MAD sigmas are passed, it is model (b)'s formula with smaller sigmas (hence a smaller
covariance and a larger NEES), and everything downstream of the per-step Sigma follows the run's
own model list rather than the hard-coded pair.
"""
import numpy as np

from svo import batch
from svo import cov
from svo.vo import MotionResult, triangulate

K = np.array([[718.856, 0.0, 607.1928], [0.0, 718.856, 185.2157], [0.0, 0.0, 1.0]])
BASELINE = 386.1448 / 718.856


def _step(n=120, seed=3):
    """One step's worth of real geometry: landmarks, their left pixels and the t+1 pixels."""
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.uniform(-8.0, 8.0, n), rng.uniform(-2.0, 2.0, n),
                         rng.uniform(6.0, 40.0, n)])
    T = np.eye(4)
    T[:3, 3] = (0.02, 0.01, 0.9)
    uv = cov.project(X, K)
    d = cov.disparity_from_depth(X[:, 2], K, BASELINE)
    X = triangulate(uv, uv - np.column_stack([d, np.zeros_like(d)]), K, BASELINE)
    p1 = cov.project(cov.to_next_frame(T, X), K) + rng.normal(0.0, 0.3, (n, 2))
    res = MotionResult(T=T, inliers=np.ones(n, bool), n_inliers=n, ok=True)
    return {"X": X, "uv": uv, "p1": p1, "result": res}


def test_mad_diagnostic_appears_only_when_asked_for():
    step = _step()
    plain = batch.step_covariances(step, K, BASELINE, 0.5, 0.5)
    assert set(plain["S"]) == {"a", "b"}

    both = batch.step_covariances(step, K, BASELINE, 0.5, 0.5, sigma_mad=(0.05, 0.05))
    assert set(both["S"]) == {"a", "b", batch.MAD_MODEL}
    # Same formula, same inliers, sigmas 10x smaller: the covariance must shrink with them
    # (~100x in trace), which is exactly the overconfidence the MAD row is there to show.
    t_b = np.trace(both["S"]["b"][3:, 3:])
    t_mad = np.trace(both["S"][batch.MAD_MODEL][3:, 3:])
    assert t_mad < t_b
    assert 50.0 < t_b / t_mad < 200.0
    # The frozen model must not be perturbed by carrying the diagnostic.
    assert np.allclose(both["S"]["b"], plain["S"]["b"])
    assert np.allclose(both["S"]["a"], plain["S"]["a"])


def _run_with(models, n_steps=20, seed=5):
    """A SeqRun carrying `models` identical-per-step covariances over a straight-line GT."""
    rng = np.random.default_rng(seed)
    T = np.eye(4)
    T[:3, 3] = (0.0, 0.0, 1.0)
    poses = np.stack([np.linalg.matrix_power(T, i) for i in range(n_steps + 1)])
    gt = np.array(poses)
    gt[:, :3, 3] += rng.normal(0.0, 0.01, (n_steps + 1, 3))
    S = {m: np.tile(np.eye(6) * (0.01 if m == "b" else 0.0001), (n_steps, 1, 1))
         for m in models}
    return batch.SeqRun(seq="03", start=0, stop=n_steps + 1, cfg={}, poses=poses, gt=gt,
                        stats=[], fallback_count=0, step_ok=np.ones(n_steps, bool), S=S,
                        inlier_depth=np.full(n_steps, 20.0),
                        n_inliers=np.full(n_steps, 100))


def test_window_and_frame_records_follow_the_runs_own_models():
    run = _run_with(("a", "b", batch.MAD_MODEL))
    recs = batch.window_records(run, 10)
    assert len(recs) == 2
    for r in recs:
        for m in ("a", "b", batch.MAD_MODEL):
            assert np.isfinite(r[f"nees_t_{m}"])
        # The smaller covariance must give the bigger NEES on the same error.
        assert r[f"nees_t_{batch.MAD_MODEL}"] > r["nees_t_b"]
    assert set(batch.frame_records(run)) == {"a", "b", batch.MAD_MODEL}

    # report/long-drive runs carry two models and must be untouched by any of this.
    plain = batch.window_records(_run_with(("a", "b")), 10)
    assert all(batch.MAD_MODEL not in k for k in plain[0])
    assert [r["nees_t_b"] for r in plain] == [r["nees_t_b"] for r in recs]
