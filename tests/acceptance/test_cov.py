"""Acceptance tests for the two covariance models and NEES (svo.cov, svo.nees).

ONE pose convention everywhere:
- perturb(T, xi) = T @ E(xi), xi = [rotvec (3), translation (3)],
  E(xi) = [[Rotation.from_rotvec(xi[:3]).as_matrix(), xi[3:]], [0, 0, 0, 1]].
- pose_error(T_ref, T) = [rotvec(R_D), t_D] with D = inv(T_ref) @ T, so that
  pose_error(T, perturb(T, xi)) == xi exactly.
- Covariances of a pose are 6x6 over xi in this order (rotation first, then translation).

svo.cov:
- stereo_point_cov(u, v, d, K, baseline, sigma_px, sigma_d) -> (3, 3) first-order covariance
  of the triangulated point (X = (u - cx) Z / fx, Y = (v - cy) Z / fy, Z = fx b / d) with
  independent noise sigma_px on u and v and sigma_d on the disparity d.
- reprojection_jacobian(X_t, T, K) -> (2N, 6): d pixel_{t+1} / d xi at xi = 0, where
  pixel_{t+1} = proj(K, inv(perturb(T, xi)) @ X_t), rows ordered (u_0, v_0, u_1, v_1, ...).
- cov_reprojection(J, residuals) -> s^2 (J^T J)^-1, s^2 = sum(residuals^2) / (2N - 6).
  Model (a): ignores that X_t itself is noisy.
- cov_landmark_aware(X_t, T, K, point_covs, sigma_px) -> (J^T W J)^-1 with block-diagonal
  W_i = (sigma_px^2 I + J_p,i S_p,i J_p,i^T)^-1, J_p,i = d pixel_i / d X_t,i (2x3). Model (b).
Also uses svo.vo.refine_motion(X_t, p_t1, K, T_init) -> 4x4 T_t_{t+1}: Levenberg-Marquardt on
all given points, no RANSAC. The Monte-Carlo test checks the covariance FORMULAS in isolation;
RANSAC's inlier selection is a separate effect (with stereo depth noise a
tight threshold drops the near points that constrain translation, inflating its variance).
svo.nees:
- nees(e, S) -> e^T S^-1 e.
- windows(n_rel, size=10) -> non-overlapping full windows [(0, 10), (10, 20), ...].
- compose_cov(rel_T (k,4,4), rel_S (k,6,6)) -> (T_window, S_window): the window motion
  rel_T[0] @ ... @ rel_T[k-1] and its covariance from one numerical Jacobian of that product
  w.r.t. the stacked xi of every step (steps independent).
- fit_k(values, dof=3) -> median(values) / chi2(dof).median().
- summary(values, dof=3) -> dict mean, median, inside95 (share in [chi2.ppf(.025), chi2.ppf(.975)]).
- gt_floor(translations (M, 3)) -> per-axis std; testable(floor, predicted_std) -> bool array,
  True where floor < predicted_std.
"""
import math

import numpy as np
import pytest

cov = pytest.importorskip("svo.cov")
nees = pytest.importorskip("svo.nees")
vo = pytest.importorskip("svo.vo")
from scipy.spatial.transform import Rotation  # noqa: E402
from scipy.stats import chi2  # noqa: E402

FX, CX, CY, B = 718.856, 607.1928, 185.2157, 386.1448 / 718.856
K = np.array([[FX, 0, CX], [0, FX, CY], [0, 0, 1.0]])
W, H = 1241, 376


def E(xi):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(xi[:3]).as_matrix()
    T[:3, 3] = xi[3:]
    return T


def motion():
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("y", 1.0, degrees=True).as_matrix()
    T[:3, 3] = [0.05, 0.01, 1.0]
    return T


def project(X):
    x = (K @ X.T).T
    return x[:, :2] / x[:, 2:3]


def to_t1(T, X):
    return (np.linalg.inv(T) @ np.column_stack([X, np.ones(len(X))]).T).T[:, :3]


def test_pose_error_inverts_perturb():
    rng = np.random.default_rng(0)
    T = motion()
    for _ in range(5):
        xi = rng.normal(0, 0.05, 6)
        assert np.allclose(cov.pose_error(T, cov.perturb(T, xi)), xi, atol=1e-10)
        assert np.allclose(cov.perturb(T, xi), T @ E(xi), atol=1e-12)


def test_stereo_point_cov_on_optical_axis():
    # On the axis (u = cx, v = cy): Z = fx b / d does not depend on u, so
    # var Z = (Z^2 / (fx b))^2 sigma_d^2, and var X = (Z / fx)^2 sigma_px^2.
    Z, sp, sd = 20.0, 0.5, 0.3
    d = FX * B / Z
    S = cov.stereo_point_cov(CX, CY, d, K, B, sp, sd)
    assert S.shape == (3, 3) and np.allclose(S, S.T)
    assert S[2, 2] == pytest.approx((Z ** 2 / (FX * B)) ** 2 * sd ** 2, rel=1e-6)
    assert S[0, 0] == pytest.approx((Z / FX) ** 2 * sp ** 2, rel=1e-6)
    assert S[1, 1] == pytest.approx((Z / FX) ** 2 * sp ** 2, rel=1e-6)


def test_reprojection_jacobian_matches_finite_differences():
    rng = np.random.default_rng(1)
    T = motion()
    X = np.column_stack([rng.uniform(-10, 10, 20), rng.uniform(-2, 2, 20), rng.uniform(5, 40, 20)])
    J = cov.reprojection_jacobian(X, T, K)
    assert J.shape == (40, 6)
    h = 1e-6
    for k in range(6):
        dx = np.zeros(6)
        dx[k] = h
        fp = project(to_t1(T @ E(dx), X)).reshape(-1)
        fm = project(to_t1(T @ E(-dx), X)).reshape(-1)
        assert np.allclose(J[:, k], (fp - fm) / (2 * h), rtol=1e-4, atol=1e-4)


def test_model_b_reduces_to_model_a_form_without_point_noise():
    rng = np.random.default_rng(2)
    T = motion()
    X = np.column_stack([rng.uniform(-10, 10, 50), rng.uniform(-2, 2, 50), rng.uniform(5, 40, 50)])
    J = cov.reprojection_jacobian(X, T, K)
    sp = 0.7
    Sb = cov.cov_landmark_aware(X, T, K, np.zeros((50, 3, 3)), sp)
    assert np.allclose(Sb, sp ** 2 * np.linalg.inv(J.T @ J), rtol=1e-8)
    Sa = cov.cov_reprojection(J, np.full(100, sp))   # s^2 = 100 sp^2 / 94
    assert np.allclose(Sa, sp ** 2 * 100 / 94 * np.linalg.inv(J.T @ J), rtol=1e-8)


def test_monte_carlo_model_b_formula_matches_empirical():
    # Stereo-noisy landmarks (sigma_d) and noisy t+1 pixels (sigma_px), 300 LM solves.
    # Model (b)'s predicted translation covariance matches the empirical one (trace ratio
    # in [0.67, 1.5]): this validates the FORMULA. How overconfident model (a) is, is the
    # research question, so no test asserts it; it is only required to be finite here.
    # (A pre-study on one synthetic scene: (a) about 1.4x overconfident in trace.)
    rng = np.random.default_rng(3)
    T = motion()
    n = 250
    X = np.column_stack([rng.uniform(-15, 15, n), rng.uniform(-2, 2, n), rng.uniform(5, 60, n)])
    X1 = to_t1(T, X)
    keep = (project(X)[:, 0] > 0) & (project(X)[:, 0] < W) & (project(X1)[:, 0] > 0) & (project(X1)[:, 0] < W)
    X, X1 = X[keep], X1[keep]
    sp, sd = 0.5, 0.5
    uv = project(X)
    d = FX * B / X[:, 2]
    p1 = project(X1)
    errs, Sa_list = [], []
    for _ in range(300):
        uvn = uv + rng.normal(0, sp, uv.shape)
        dn = d + rng.normal(0, sd, len(d))
        Xn = vo.triangulate(uvn, uvn - np.column_stack([dn, np.zeros_like(dn)]), K, B)
        p1n = p1 + rng.normal(0, sp, p1.shape)
        Te = vo.refine_motion(Xn, p1n, K, T)
        errs.append(cov.pose_error(T, Te))
        r = (project(to_t1(Te, Xn)) - p1n).reshape(-1)
        Sa_list.append(cov.cov_reprojection(cov.reprojection_jacobian(Xn, Te, K), r))
    emp = np.cov(np.array(errs)[:, 3:].T)
    Sp = np.stack([cov.stereo_point_cov(u, v, dd, K, B, sp, sd) for (u, v), dd in zip(uv, d)])
    Sb = cov.cov_landmark_aware(X, T, K, Sp, sp)
    Sa = np.mean(Sa_list, axis=0)
    ratio_b = np.trace(emp) / np.trace(Sb[3:, 3:])
    ratio_a = np.trace(emp) / np.trace(Sa[3:, 3:])
    assert 0.67 < ratio_b < 1.5, ratio_b
    assert np.isfinite(ratio_a) and ratio_a > 0


def test_nees_basics():
    S = np.diag([1.0, 4.0, 9.0])
    assert nees.nees(np.array([1.0, 2.0, 3.0]), S) == pytest.approx(3.0)
    assert nees.windows(25, size=10) == [(0, 10), (10, 20)]
    rng = np.random.default_rng(4)
    e = rng.multivariate_normal(np.zeros(3), S, 4000)
    vals = np.array([nees.nees(x, S) for x in e])
    s = nees.summary(vals, dof=3)
    assert s["mean"] == pytest.approx(3.0, abs=0.15)
    assert s["inside95"] == pytest.approx(0.95, abs=0.015)
    assert nees.fit_k(4.0 * vals, dof=3) == pytest.approx(4.0, rel=0.06)


def test_compose_cov_translation_adds():
    # Pure translations, no rotation noise: window translation covariance is the sum.
    rel = np.tile(np.eye(4), (3, 1, 1))
    rel[:, 2, 3] = 1.0
    S = np.zeros((3, 6, 6))
    for i, v in enumerate([0.01, 0.02, 0.03]):
        S[i, 3:, 3:] = np.eye(3) * v
    Tw, Sw = nees.compose_cov(rel, S)
    assert np.allclose(Tw[:3, 3], [0, 0, 3])
    assert np.allclose(Sw[3:, 3:], np.eye(3) * 0.06, atol=1e-8)


def test_compose_cov_rotation_lever_arm():
    # Step 1: no motion, yaw (about y) variance s2. Step 2: move L along z.
    # A yaw error d in step 1 swings step 2's translation sideways by L d, so var x = L^2 s2.
    L, s2 = 10.0, 1e-4
    rel = np.tile(np.eye(4), (2, 1, 1))
    rel[1, 2, 3] = L
    S = np.zeros((2, 6, 6))
    S[0, 1, 1] = s2
    _, Sw = nees.compose_cov(rel, S)
    assert Sw[3, 3] == pytest.approx(L ** 2 * s2, rel=1e-4)
    assert Sw[1, 1] == pytest.approx(s2, rel=1e-6)


def test_gt_floor_rule():
    rng = np.random.default_rng(5)
    t = rng.normal(0, [0.001, 0.01, 0.002], (500, 3))
    f = nees.gt_floor(t)
    assert np.allclose(f, [0.001, 0.01, 0.002], rtol=0.1)
    assert list(nees.testable(f, np.array([0.005, 0.005, 0.005]))) == [True, False, True]
