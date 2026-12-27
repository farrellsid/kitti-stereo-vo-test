"""svo.vo's relative motion is exactly what svo.io.chain consumes, and NaN depths are dropped.

tests/acceptance/test_geometry.py pins estimate_motion against a single known T_t_{t+1}; this
closes the loop with svo.io: the motions it returns, chained with io.chain, must reproduce a
whole ground-truth trajectory. A sign or inverse error in _rt_to_T would pass the single-step
test only if it also passed here, so the two together pin the convention end to end.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from svo import io as sio
from svo.vo import default_config, estimate_motion, triangulate

FX, CX, CY, B = 718.856, 607.1928, 185.2157, 386.1448 / 718.856
K = np.array([[FX, 0, CX], [0, FX, CY], [0, 0, 1.0]])


def project(X):
    x = (K @ np.asarray(X, dtype=np.float64).T).T
    return x[:, :2] / x[:, 2:3]


def gt_trajectory(n=6):
    """Camera-to-world poses: drive forward along z while yawing."""
    poses = [np.eye(4)]
    for i in range(1, n):
        step = np.eye(4)
        step[:3, :3] = Rotation.from_euler("y", 0.8 + 0.1 * i, degrees=True).as_matrix()
        step[:3, 3] = [0.02 * i, 0.01, 0.9 + 0.05 * i]
        poses.append(poses[-1] @ step)
    return np.array(poses)


def test_estimated_motions_rechain_into_the_trajectory():
    rng = np.random.default_rng(11)
    gt = gt_trajectory()
    rel_true = sio.relative(gt)
    cfg = default_config()

    rel_est = []
    for T_rel in rel_true:
        X = np.column_stack([rng.uniform(-12, 12, 250), rng.uniform(-3, 2, 250),
                             rng.uniform(6, 45, 250)])
        X1 = (np.linalg.inv(T_rel) @ np.column_stack([X, np.ones(len(X))]).T).T[:, :3]
        res = estimate_motion(X, project(X1), K, cfg, width=1241)
        assert res.ok
        rel_est.append(res.T)

    rechained = sio.chain(np.array(rel_est), T0=gt[0])
    assert np.allclose(rechained, gt, atol=1e-6)


def test_non_finite_points_are_dropped_not_fatal():
    rng = np.random.default_rng(12)
    cfg = default_config()
    T_rel = sio.relative(gt_trajectory(2))[0]
    X = np.column_stack([rng.uniform(-12, 12, 120), rng.uniform(-3, 2, 120),
                         rng.uniform(6, 45, 120)])
    X1 = (np.linalg.inv(T_rel) @ np.column_stack([X, np.ones(len(X))]).T).T[:, :3]
    p1 = project(X1)

    # A non-positive disparity triangulates to NaN; those rows must not fail the frame.
    pts_l = project(X)
    pts_r = pts_l - np.column_stack([FX * B / X[:, 2], np.zeros(len(X))])
    pts_r[::10] = pts_l[::10] + 1.0                       # negative disparity -> NaN depth
    Xn = triangulate(pts_l, pts_r, K, B)
    assert np.isnan(Xn[::10, 2]).all()

    res = estimate_motion(Xn, p1, K, cfg, width=1241)
    assert res.ok
    assert len(res.inliers) == len(Xn)
    assert not res.inliers[::10].any()                    # the NaN rows are never inliers
    assert res.n_inliers >= 100
    assert np.allclose(res.T, T_rel, atol=1e-6)
