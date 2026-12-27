"""Acceptance tests for the stereo VO core (svo.vo).

Everything here runs on synthetic data with a known answer, using KITTI's intrinsics and
baseline (fx = fy = 718.856, cx = 607.1928, cy = 185.2157, b = 0.5371 m, 1241 x 376 images).

Interface fixed here:
- default_config() -> dict of every parameter (pixel-dependent ones as fractions of the
  image size, depth gates in metres).
- triangulate(pts_l, pts_r, K, baseline) -> (N, 3) points in the LEFT camera frame at time t,
  for rectified stereo (right camera at +baseline along x).
- estimate_motion(pts3d_t, pts2d_t1, K, cfg) -> result with .T (4x4, T_t_{t+1}: pose of the
  camera at t+1 in the frame of the camera at t, so X_{t+1} = inv(T) @ X_t), .inliers (bool
  array, len N), .n_inliers (int), .ok (bool: False when fewer than cfg["n_min_inliers"]).
- refine_motion(X_t, p_t1, K, T_init) -> 4x4 T_t_{t+1}: Levenberg-Marquardt on all points.
- ClassicalFrontEnd(cfg): .detect(img) -> (N, 2) float32 pixel coords (x, y), bucketed over the
  image; .match_stereo(img_l, img_r, pts) -> (pts_r, valid) with len(pts) rows; .track(img_a,
  img_b, pts) -> (pts_b, valid) with len(pts) rows.
- VisualOdometry(K, baseline, cfg, front_end=None): .update(result) -> the T_t_{t+1} actually
  used: result.T when result.ok, otherwise the last used motion (constant-velocity fallback),
  or identity if there is none; .fallback_count counts fallbacks.
"""
import math
from types import SimpleNamespace

import numpy as np
import pytest

vo = pytest.importorskip("svo.vo")
cv2 = pytest.importorskip("cv2")
from scipy.spatial.transform import Rotation  # noqa: E402

FX, CX, CY, B = 718.856, 607.1928, 185.2157, 386.1448 / 718.856
K = np.array([[FX, 0, CX], [0, FX, CY], [0, 0, 1.0]])
W, H = 1241, 376


def project(X, K):
    x = (K @ X.T).T
    return x[:, :2] / x[:, 2:3]


def scene(rng, n=300):
    X = np.column_stack([rng.uniform(-20, 20, n), rng.uniform(-3, 2, n), rng.uniform(5, 50, n)])
    return X


def motion(yaw_deg=1.0, t=(0.05, 0.01, 1.0)):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("y", yaw_deg, degrees=True).as_matrix()
    T[:3, 3] = t
    return T


def in_view(X, K):
    p = project(X, K)
    return (X[:, 2] > 1) & (p[:, 0] >= 0) & (p[:, 0] < W) & (p[:, 1] >= 0) & (p[:, 1] < H)


def rot_err_deg(Ra, Rb):
    return math.degrees(np.linalg.norm(Rotation.from_matrix(Ra.T @ Rb).as_rotvec()))


def test_default_config_has_the_frozen_keys():
    cfg = vo.default_config()
    for k in ("n_min_inliers", "fallback", "min_depth_m", "max_depth_m"):
        assert k in cfg


def test_triangulate_exact():
    rng = np.random.default_rng(0)
    X = scene(rng)
    pl = project(X, K)
    pr = project(X - np.array([B, 0, 0]), K)
    Xh = vo.triangulate(pl, pr, K, B)
    assert np.allclose(Xh, X, atol=1e-6)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_pnp_recovers_known_motion_with_noise_and_outliers(seed):
    rng = np.random.default_rng(seed)
    T_true = motion()
    X = scene(rng, 400)
    X1 = (np.linalg.inv(T_true) @ np.column_stack([X, np.ones(len(X))]).T).T[:, :3]
    keep = in_view(X, K) & in_view(X1, K)
    X, X1 = X[keep], X1[keep]
    p1 = project(X1, K) + rng.normal(0, 0.5, (len(X1), 2))
    n_out = int(0.3 * len(p1))
    out = rng.choice(len(p1), n_out, replace=False)
    p1[out] = np.column_stack([rng.uniform(0, W, n_out), rng.uniform(0, H, n_out)])
    cfg = vo.default_config()
    res = vo.estimate_motion(X, p1.astype(np.float64), K, cfg)
    assert res.ok
    assert rot_err_deg(res.T[:3, :3], T_true[:3, :3]) < 0.05
    assert np.linalg.norm(res.T[:3, 3] - T_true[:3, 3]) < 0.03
    # outliers are rejected, inliers mostly kept
    assert res.inliers[out].mean() < 0.05
    good = np.setdiff1d(np.arange(len(p1)), out)
    assert res.inliers[good].mean() > 0.9


def test_refine_motion_improves_a_perturbed_start():
    rng = np.random.default_rng(7)
    T_true = motion()
    X = scene(rng, 200)
    X1 = (np.linalg.inv(T_true) @ np.column_stack([X, np.ones(len(X))]).T).T[:, :3]
    keep = in_view(X, K) & in_view(X1, K)
    X, X1 = X[keep], X1[keep]
    p1 = project(X1, K) + rng.normal(0, 0.3, (len(X1), 2))
    T0 = T_true.copy()
    T0[:3, 3] += [0.05, -0.03, 0.08]
    T0[:3, :3] = T0[:3, :3] @ Rotation.from_rotvec([0.01, -0.01, 0.005]).as_matrix()
    T = vo.refine_motion(X, p1, K, T0)
    assert np.linalg.norm(T[:3, 3] - T_true[:3, 3]) < 0.02
    assert rot_err_deg(T[:3, :3], T_true[:3, :3]) < 0.05


def test_pnp_fails_cleanly_on_too_few_points():
    rng = np.random.default_rng(5)
    X = scene(rng, 5)
    res = vo.estimate_motion(X, project(X, K), K, vo.default_config())
    assert res.ok is False


def test_constant_velocity_fallback():
    v = vo.VisualOdometry(K, B, vo.default_config())
    T1 = motion()
    bad = SimpleNamespace(ok=False, T=np.eye(4), inliers=np.zeros(0, bool), n_inliers=0)
    good = SimpleNamespace(ok=True, T=T1, inliers=np.ones(50, bool), n_inliers=50)
    assert np.allclose(v.update(bad), np.eye(4))      # nothing to repeat yet
    assert v.fallback_count == 1
    assert np.allclose(v.update(good), T1)
    assert np.allclose(v.update(bad), T1)             # repeats the last motion
    assert v.fallback_count == 2


def texture(rng, h=H, w=W + 60, strength=40.0):
    img = rng.normal(128, strength, (h, w)).astype(np.float32)
    img = cv2.GaussianBlur(img, (0, 0), 2.0)
    img = (img - img.mean()) / (img.std() + 1e-6) * strength + 128
    return np.clip(img, 0, 255).astype(np.uint8)


def test_stereo_matching_recovers_known_disparity():
    rng = np.random.default_rng(0)
    base = texture(rng)
    d = 12
    left = base[:, 30:30 + W].copy()
    right = base[:, 30 + d:30 + d + W].copy()      # a point at x in left is at x - d in right
    fe = vo.ClassicalFrontEnd(vo.default_config())
    pts = fe.detect(left)
    assert len(pts) >= 100
    pr, valid = fe.match_stereo(left, right, pts)
    assert len(pr) == len(pts) and len(valid) == len(pts)
    assert valid.mean() > 0.7
    disp = pts[valid, 0] - pr[valid, 0]
    assert abs(np.median(disp) - d) < 0.5
    assert np.median(np.abs(pts[valid, 1] - pr[valid, 1])) < 0.5


def test_tracking_recovers_known_shift():
    rng = np.random.default_rng(1)
    base = texture(rng, h=H + 20)
    a = base[10:10 + H, 30:30 + W].copy()
    b = base[7:7 + H, 26:26 + W].copy()            # content moves +4 px in x, +3 px in y
    fe = vo.ClassicalFrontEnd(vo.default_config())
    pts = fe.detect(a)
    pb, valid = fe.track(a, b, pts)
    assert valid.mean() > 0.7
    shift = pb[valid] - pts[valid]
    assert np.allclose(np.median(shift, axis=0), [4, 3], atol=0.5)


def test_detection_is_bucketed():
    # Left half strong texture, right half weak texture. Without bucketing nearly every
    # corner lands on the left half; with bucketing the weak half still gets its share.
    rng = np.random.default_rng(2)
    strong = texture(rng, w=W, strength=60.0)
    weak = texture(rng, w=W, strength=8.0)
    img = strong.copy()
    img[:, W // 2:] = weak[:, W // 2:]
    pts = vo.ClassicalFrontEnd(vo.default_config()).detect(img)
    assert len(pts) >= 100
    assert (pts[:, 0] >= W // 2).mean() > 0.25
    # and coverage: points in at least 14 of 16 cells of a 4 x 4 grid
    cells = {(int(4 * x / W), int(4 * y / H)) for x, y in pts}
    assert len(cells) >= 14
