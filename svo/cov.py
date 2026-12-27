"""The two pose-covariance models and the one pose convention the whole project uses.

This module is the research question: a stereo VO
should say how unsure it is, and we compare

    (a) cov_reprojection      Sigma_a = s^2 (J^T J)^-1          -- ignores stereo depth noise
    (b) cov_landmark_aware    Sigma_b = (J^T W J)^-1            -- models it, via
                              W_i^-1 = sigma_px^2 I + J_p,i Sigma_p,i J_p,i^T

where Sigma_p,i is the first-order covariance of the triangulated landmark i under pixel noise
sigma_px and disparity noise sigma_d (stereo_point_cov). Whether (b) makes the uncertainty
honest is measured by svo.nees; nothing here asserts an answer.

ONE pose convention everywhere (fixed by tests/acceptance/test_cov.py, matching svo.io and
svo.vo). Poses are 4x4 camera-to-world or relative motions T_t_{t+1}; a 6-vector xi is
[rotvec (3), translation (3)], rotation FIRST:

    E(xi)            = [[Rotation.from_rotvec(xi[:3]).as_matrix(), xi[3:]], [0, 0, 0, 1]]
    perturb(T, xi)   = T @ E(xi)                      (right perturbation, local frame)
    pose_error(A, B) = [rotvec(R_D), t_D],  D = inv(A) @ B,  so pose_error(T, perturb(T, xi)) == xi

A 6x6 pose covariance is therefore a covariance over xi in that order: block [:3, :3] is
rotation (rad^2), block [3:, 3:] is translation (m^2).

Geometry of one VO step. A landmark is triangulated in the camera frame at time t (X_t) and
observed again at t+1 at pixel p_{t+1}; the motion T = T_t_{t+1} maps the frame at t+1 into the
frame at t, so the point seen by the second camera is inv(T) @ X_t and

    pixel_{t+1}(xi) = proj(K, inv(perturb(T, xi)) @ X_t),  reprojection_jacobian = d/dxi at xi = 0.

Rows of every stacked Jacobian/residual are ordered (u_0, v_0, u_1, v_1, ...).

Covariances are always computed on the inliers the final LM actually used (design decision,
see docs/DESIGN.md: with stereo depth noise a tight RANSAC threshold drops the near points that
pin down translation, so which points were used is part of the measurement, not an afterthought).
"""
import numpy as np
from scipy.spatial.transform import Rotation

__all__ = [
    "E", "perturb", "pose_error", "project", "to_next_frame", "pixel_jacobian",
    "reprojection_jacobian", "reprojection_residuals", "landmark_pixel_jacobian",
    "stereo_point_cov", "stereo_point_covs", "cov_reprojection", "cov_landmark_aware",
    "disparity_from_depth",
]


# ---------------------------------------------------------------------------------------
# The pose convention
# ---------------------------------------------------------------------------------------

def E(xi) -> np.ndarray:
    """The 4x4 exponential of xi = [rotvec (3), translation (3)].

    Note this is NOT the SE(3) exponential map (no left-Jacobian coupling of rotation into
    translation): it is the simple "rotate then offset" chart, which is the chart the acceptance
    test pins and which svo.nees differentiates numerically. One chart, used identically for
    the Jacobians and for the errors, is what matters; mixing two is how a consistency study
    silently invalidates itself.
    """
    xi = np.asarray(xi, dtype=np.float64).reshape(6)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_rotvec(xi[:3]).as_matrix()
    T[:3, 3] = xi[3:]
    return T


def perturb(T, xi) -> np.ndarray:
    """T @ E(xi): a right (local-frame) perturbation of the pose T."""
    return np.asarray(T, dtype=np.float64) @ E(xi)


def pose_error(T_ref, T) -> np.ndarray:
    """[rotvec, translation] of D = inv(T_ref) @ T; the exact inverse of perturb.

    pose_error(T, perturb(T, xi)) == xi, so this is the error coordinate that a covariance
    produced by this module (or composed by svo.nees.compose_cov) is a covariance OF.
    """
    D = np.linalg.inv(np.asarray(T_ref, dtype=np.float64)) @ np.asarray(T, dtype=np.float64)
    return np.concatenate([Rotation.from_matrix(D[:3, :3]).as_rotvec(), D[:3, 3]])


# ---------------------------------------------------------------------------------------
# Projection and its Jacobians
# ---------------------------------------------------------------------------------------

def project(X, K) -> np.ndarray:
    """(N, 3) camera-frame points -> (N, 2) pixels, via the full 3x3 K (skew included)."""
    X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
    x = X @ np.asarray(K, dtype=np.float64).T
    return x[:, :2] / x[:, 2:3]


def to_next_frame(T, X_t) -> np.ndarray:
    """Points given in the camera frame at t, expressed in the camera frame at t+1.

    T is T_t_{t+1} (the pose of camera t+1 in camera t's frame), so this is inv(T) @ X_t.
    """
    T = np.asarray(T, dtype=np.float64)
    X_t = np.asarray(X_t, dtype=np.float64).reshape(-1, 3)
    R, t = T[:3, :3], T[:3, 3]
    return (X_t - t) @ R


def _skew(v) -> np.ndarray:
    """(N, 3) -> (N, 3, 3) with skew(v) @ w == cross(v, w)."""
    v = np.asarray(v, dtype=np.float64).reshape(-1, 3)
    S = np.zeros((len(v), 3, 3), dtype=np.float64)
    S[:, 0, 1], S[:, 0, 2] = -v[:, 2], v[:, 1]
    S[:, 1, 0], S[:, 1, 2] = v[:, 2], -v[:, 0]
    S[:, 2, 0], S[:, 2, 1] = -v[:, 1], v[:, 0]
    return S


def pixel_jacobian(X_c, K) -> np.ndarray:
    """d pixel / d (camera-frame point), (N, 2, 3), analytic.

    With x = K X_c and pixel = x[:2] / x[2], row r is (K[r] - pixel[r] * K[2]) / x[2].
    """
    X_c = np.asarray(X_c, dtype=np.float64).reshape(-1, 3)
    K = np.asarray(K, dtype=np.float64)
    x = X_c @ K.T
    uv = x[:, :2] / x[:, 2:3]
    J = np.empty((len(X_c), 2, 3), dtype=np.float64)
    for r in range(2):
        J[:, r, :] = (K[r][None, :] - uv[:, r:r + 1] * K[2][None, :]) / x[:, 2:3]
    return J


def reprojection_jacobian(X_t, T, K) -> np.ndarray:
    """d pixel_{t+1} / d xi at xi = 0, stacked to (2N, 6). Analytic.

    With Y = inv(T) @ X_t the point in the frame at t+1, a right perturbation gives
    inv(T @ E(xi)) @ X_t = inv(E(xi)) @ Y, whose derivative at xi = 0 is
    [skew(Y), -I] (rotation columns first), so the pixel Jacobian is
    (d pixel / d Y) @ [skew(Y), -I].
    """
    Y = to_next_frame(T, X_t)
    Jp = pixel_jacobian(Y, K)
    return np.concatenate([Jp @ _skew(Y), -Jp], axis=2).reshape(-1, 6)


def reprojection_residuals(X_t, p_t1, T, K) -> np.ndarray:
    """(2N,) predicted-minus-measured pixel residuals, ordered (u_0, v_0, u_1, v_1, ...)."""
    p = np.asarray(p_t1, dtype=np.float64).reshape(-1, 2)
    return (project(to_next_frame(T, X_t), K) - p).reshape(-1)


def landmark_pixel_jacobian(X_t, T, K) -> np.ndarray:
    """J_p = d pixel_{t+1} / d X_t, (N, 2, 3): model (b)'s per-point 2x3 Jacobian.

    The landmark's noise lives in the frame it was triangulated in (t), and the chain rule to
    the frame it is observed in (t+1) is just the rotation: d(inv(T) @ X_t) / d X_t = R^T.
    """
    T = np.asarray(T, dtype=np.float64)
    Jp = pixel_jacobian(to_next_frame(T, X_t), K)
    return Jp @ T[:3, :3].T


# ---------------------------------------------------------------------------------------
# Stereo triangulation noise -> Sigma_p
# ---------------------------------------------------------------------------------------

def disparity_from_depth(Z, K, baseline) -> np.ndarray:
    """The disparity a depth implies: d = fx * baseline / Z (the inverse of svo.vo.triangulate)."""
    K = np.asarray(K, dtype=np.float64)
    return K[0, 0] * float(baseline) / np.asarray(Z, dtype=np.float64)


def stereo_point_cov(u, v, d, K, baseline, sigma_px, sigma_d) -> np.ndarray:
    """(3, 3) first-order covariance of one triangulated point (model (b)'s Sigma_p).

    Differentiates exactly the parameterisation svo.vo.triangulate uses,

        Z = fx b / d,   X = (u - cx) Z / fx,   Y = (v - cy) Z / fy,

    with independent noise sigma_px on the left pixel (u, v) and sigma_d on the disparity d.
    dZ/dd = -Z/d, so depth variance grows as Z^4: at 50 m a KITTI stereo pair has ~7.7 px of
    disparity, which is why the far points this gate admits are the ones model (a) is blind to.
    """
    K = np.asarray(K, dtype=np.float64)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    d = float(d)
    Z = fx * float(baseline) / d
    dZ_dd = -Z / d

    # J = d(X, Y, Z) / d(u, v, d)
    J = np.zeros((3, 3), dtype=np.float64)
    J[0, 0] = Z / fx
    J[0, 2] = (float(u) - cx) / fx * dZ_dd
    J[1, 1] = Z / fy
    J[1, 2] = (float(v) - cy) / fy * dZ_dd
    J[2, 2] = dZ_dd

    S = J @ np.diag([sigma_px ** 2, sigma_px ** 2, sigma_d ** 2]) @ J.T
    return 0.5 * (S + S.T)


def stereo_point_covs(uv, d, K, baseline, sigma_px, sigma_d) -> np.ndarray:
    """stereo_point_cov for a whole point set. -> (N, 3, 3)."""
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    d = np.asarray(d, dtype=np.float64).reshape(-1)
    return np.stack([stereo_point_cov(u, v, dd, K, baseline, sigma_px, sigma_d)
                     for (u, v), dd in zip(uv, d)]) if len(uv) else np.zeros((0, 3, 3))


# ---------------------------------------------------------------------------------------
# The two models
# ---------------------------------------------------------------------------------------

def cov_reprojection(J, residuals) -> np.ndarray:
    """Model (a): Sigma_a = s^2 (J^T J)^-1, s^2 = sum(residuals^2) / (2N - 6).

    The textbook least-squares covariance: it takes the residual spread as the only evidence
    about the noise and assumes the landmarks X_t are exact. That assumption is the thing
    under test.
    """
    J = np.asarray(J, dtype=np.float64).reshape(-1, 6)
    r = np.asarray(residuals, dtype=np.float64).reshape(-1)
    dof = r.size - 6
    if dof <= 0:
        raise ValueError(f"model (a) needs more than 3 points: {r.size} residuals, 6 parameters")
    s2 = float(r @ r) / dof
    S = s2 * np.linalg.inv(J.T @ J)
    return 0.5 * (S + S.T)


def cov_landmark_aware(X_t, T, K, point_covs, sigma_px) -> np.ndarray:
    """Model (b): Sigma_b = (J^T W J)^-1 with per-point W_i^-1 = sigma_px^2 I + J_p,i S_p,i J_p,i^T.

    Each landmark's own triangulation uncertainty is pushed into the image as an extra 2x2
    pixel covariance, so a far (low-disparity) point is down-weighted exactly as much as its
    depth is uncertain. With point_covs = 0 this collapses to sigma_px^2 (J^T J)^-1, i.e. to
    model (a)'s form with the noise asserted a priori instead of read off the residuals.
    """
    X_t = np.asarray(X_t, dtype=np.float64).reshape(-1, 3)
    T = np.asarray(T, dtype=np.float64)
    Sp = np.asarray(point_covs, dtype=np.float64).reshape(-1, 3, 3)
    if len(Sp) != len(X_t):
        raise ValueError(f"{len(X_t)} points but {len(Sp)} point covariances")
    if len(X_t) < 4:
        raise ValueError(f"model (b) needs at least 4 points, got {len(X_t)}")

    Y = to_next_frame(T, X_t)
    Jp = pixel_jacobian(Y, K)                                   # d pixel / d Y      (N, 2, 3)
    J = np.concatenate([Jp @ _skew(Y), -Jp], axis=2)            # d pixel / d xi     (N, 2, 6)
    Jp_t = Jp @ T[:3, :3].T                                     # d pixel / d X_t    (N, 2, 3)

    W_inv = (float(sigma_px) ** 2 * np.eye(2)[None, :, :]
             + Jp_t @ Sp @ np.swapaxes(Jp_t, 1, 2))             # (N, 2, 2)
    W = np.linalg.inv(W_inv)
    A = np.einsum("nji,njk,nkl->il", J, W, J, optimize=True)
    S = np.linalg.inv(A)
    return 0.5 * (S + S.T)
