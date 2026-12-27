"""Post-hoc analysis A1: the 2x2 that separates the noise SCALE from the depth TERM.

Model (a) reads its noise scale s from its own residuals; model (b) asserts sigma_px. So the
(a)-vs-(b) comparison changes two things at once. With confound=True, step_covariances adds the
two missing corners, on the SAME final-LM inliers:

    S["a2"] = cov_landmark_aware(X, T, K, 0, sigma_px)            = S_a * (sigma_px / s)^2
    S["b2"] = cov_landmark_aware(X, T, K, Sp(s, sigma_d), s)      model (b) at the step's own s
    out["s_px"] = s = sqrt(r.r / (2N - 6))                        top-level key, a float

Interface (svo.batch):
- step_covariances(step, K, baseline, sigma_px, sigma_d, sigma_mad=None, confound=False).
  confound=False output is exactly today's (top-level keys {"S", "depth", "n"}, S keys {a, b}).
- SeqRun(..., s_px=<(N-1,) array>) carries the per-step s; write_run_folder saves S_<m> for every
  model in run.S plus "s_px" in step_cov.npz.
"""
import inspect

import numpy as np
import pytest

batch = pytest.importorskip("svo.batch")
cov = pytest.importorskip("svo.cov")
vo = pytest.importorskip("svo.vo")
if "confound" not in inspect.signature(batch.step_covariances).parameters:
    pytest.skip("step_covariances has no confound parameter yet", allow_module_level=True)

from scipy.spatial.transform import Rotation  # noqa: E402

# The scene of tests/acceptance/test_cov.py: KITTI intrinsics/baseline, motion() = 1 deg yaw
# plus (0.05, 0.01, 1.0) m.
FX, CX, CY, B = 718.856, 607.1928, 185.2157, 386.1448 / 718.856
K = np.array([[FX, 0, CX], [0, FX, CY], [0, 0, 1.0]])
SIGMA_PX, SIGMA_D = 0.0566, 1.2565          # the frozen values (configs/frozen-v1.json)


def motion():
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("y", 1.0, degrees=True).as_matrix()
    T[:3, 3] = [0.05, 0.01, 1.0]
    return T


def make_step(n=120, n_out=10, seed=7):
    """Landmarks triangulated from exact stereo, t+1 pixels with 0.3 px noise (so s != sigma_px),
    and n_out outliers with wild t+1 pixels that the inlier mask excludes."""
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.uniform(-10, 10, n), rng.uniform(-2, 2, n), rng.uniform(5, 40, n)])
    T = motion()
    uv = cov.project(X, K)
    d = cov.disparity_from_depth(X[:, 2], K, B)
    X = vo.triangulate(uv, uv - np.column_stack([d, np.zeros_like(d)]), K, B)
    p1 = cov.project(cov.to_next_frame(T, X), K) + rng.normal(0.0, 0.3, (n, 2))
    inl = np.ones(n, bool)
    inl[:n_out] = False
    p1[:n_out] += 50.0
    res = vo.MotionResult(T=T, inliers=inl, n_inliers=int(inl.sum()), ok=True)
    return {"X": X, "uv": uv, "p1": p1, "result": res}, inl


def inlier_parts(step, inl):
    X = np.asarray(step["X"], float)[inl]
    uv = np.asarray(step["uv"], float)[inl]
    p1 = np.asarray(step["p1"], float)[inl]
    T = np.asarray(step["result"].T, float)
    return X, uv, p1, T


def own_s(X, p1, T):
    r = cov.reprojection_residuals(X, p1, T, K).reshape(-1)
    return float(np.sqrt(r @ r / (r.size - 6)))


def test_confound_keys_and_residual_scale():
    step, inl = make_step()
    out = batch.step_covariances(step, K, B, SIGMA_PX, SIGMA_D, confound=True)
    assert out is not None
    assert set(out["S"]) == {"a", "b", "a2", "b2"}
    X, _, p1, T = inlier_parts(step, inl)
    assert float(out["s_px"]) == pytest.approx(own_s(X, p1, T), rel=1e-12)
    with_mad = batch.step_covariances(step, K, B, SIGMA_PX, SIGMA_D, sigma_mad=(0.013, 0.066),
                                      confound=True)
    assert set(with_mad["S"]) == {"a", "b", "a2", "b2", batch.MAD_MODEL}


def test_model_a_is_landmark_aware_with_zero_point_cov_at_s():
    step, inl = make_step()
    out = batch.step_covariances(step, K, B, SIGMA_PX, SIGMA_D, confound=True)
    X, _, p1, T = inlier_parts(step, inl)
    s = own_s(X, p1, T)
    S0 = cov.cov_landmark_aware(X, T, K, np.zeros((len(X), 3, 3)), s)
    np.testing.assert_allclose(S0, out["S"]["a"], rtol=1e-9, atol=0)


def test_a2_is_a_rescaled_to_sigma_px():
    step, inl = make_step()
    out = batch.step_covariances(step, K, B, SIGMA_PX, SIGMA_D, confound=True)
    s = float(out["s_px"])
    np.testing.assert_allclose(out["S"]["a2"], out["S"]["a"] * (SIGMA_PX / s) ** 2,
                               rtol=1e-9, atol=0)


def test_b2_is_model_b_formula_at_own_scale():
    step, inl = make_step()
    out = batch.step_covariances(step, K, B, SIGMA_PX, SIGMA_D, confound=True)
    X, uv, p1, T = inlier_parts(step, inl)
    s = own_s(X, p1, T)
    d = cov.disparity_from_depth(X[:, 2], K, B)
    Sp = cov.stereo_point_covs(uv, d, K, B, s, SIGMA_D)
    want = cov.cov_landmark_aware(X, T, K, Sp, s)
    np.testing.assert_allclose(out["S"]["b2"], want, rtol=1e-12, atol=0)


def test_default_output_unchanged():
    step, inl = make_step()
    plain = batch.step_covariances(step, K, B, SIGMA_PX, SIGMA_D)
    explicit = batch.step_covariances(step, K, B, SIGMA_PX, SIGMA_D, confound=False)
    X, uv, p1, T = inlier_parts(step, inl)
    J = cov.reprojection_jacobian(X, T, K)
    Sa = cov.cov_reprojection(J, cov.reprojection_residuals(X, p1, T, K))
    d = cov.disparity_from_depth(X[:, 2], K, B)
    Sb = cov.cov_landmark_aware(X, T, K, cov.stereo_point_covs(uv, d, K, B, SIGMA_PX, SIGMA_D),
                                SIGMA_PX)
    for out in (plain, explicit):
        assert set(out) == {"S", "depth", "n"}
        assert set(out["S"]) == {"a", "b"}
        assert np.array_equal(out["S"]["a"], Sa)
        assert np.array_equal(out["S"]["b"], Sb)
        assert out["n"] == int(inl.sum())
        assert out["depth"] == float(np.median(X[:, 2]))


def _run(models, with_s):
    n = 6
    T = np.eye(4)
    T[2, 3] = 1.0
    poses = np.stack([np.linalg.matrix_power(T, i) for i in range(n + 1)])
    S = {m: np.tile(np.eye(6) * (i + 1) * 1e-4, (n, 1, 1)) for i, m in enumerate(models)}
    kw = {"s_px": np.linspace(0.2, 0.4, n)} if with_s else {}
    return batch.SeqRun(seq="03", start=0, stop=n + 1, cfg={}, poses=poses, gt=poses.copy(),
                        stats=[], fallback_count=0, step_ok=np.ones(n, bool), S=S,
                        inlier_depth=np.full(n, 20.0), n_inliers=np.full(n, 100), **kw)


def test_write_run_folder_saves_confound_models_and_s(tmp_path):
    run = _run(("a", "b", "a2", "b2"), with_s=True)
    d = batch.write_run_folder(run, [], tmp_path, "posthoc-tuning", {}, "hash")
    with np.load(d / "step_cov.npz") as z:
        for m in ("a", "b", "a2", "b2"):
            assert np.array_equal(z[f"S_{m}"], run.S[m])
        assert np.allclose(z["s_px"], np.linspace(0.2, 0.4, 6))
    plain = batch.write_run_folder(_run(("a", "b"), with_s=False), [], tmp_path / "p",
                                   "frozen-v1", {}, "hash")
    with np.load(plain / "step_cov.npz") as z:
        assert {"S_a", "S_b"} <= set(z.files)
        assert "S_a2" not in z.files and "S_b2" not in z.files
