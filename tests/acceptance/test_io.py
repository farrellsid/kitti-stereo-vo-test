"""Acceptance tests for loaders and pose conventions (svo.io).

Conventions fixed here:
- Poses: (N, 4, 4) float64, camera-to-world T_w_i, from KITTI's 12-floats-per-line files.
- Relative motion: T_i_{i+1} = inv(T_w_i) @ T_w_{i+1}  (pose of camera i+1 seen from camera i).
- Chaining: T_w_{i+1} = T_w_i @ T_i_{i+1}.
- Calibration: from KITTI calib.txt, K is the left gray camera's (P0) 3x3 part; the baseline
  in metres is -P1[0, 3] / P1[0, 0].
"""
import math

import numpy as np
import pytest

sio = pytest.importorskip("svo.io")

CALIB = """P0: 7.188560000000e+02 0.000000000000e+00 6.071928000000e+02 0.000000000000e+00 0.000000000000e+00 7.188560000000e+02 1.852157000000e+02 0.000000000000e+00 0.000000000000e+00 0.000000000000e+00 1.000000000000e+00 0.000000000000e+00
P1: 7.188560000000e+02 0.000000000000e+00 6.071928000000e+02 -3.861448000000e+02 0.000000000000e+00 7.188560000000e+02 1.852157000000e+02 0.000000000000e+00 0.000000000000e+00 0.000000000000e+00 1.000000000000e+00 0.000000000000e+00
P2: 7.188560000000e+02 0.000000000000e+00 6.071928000000e+02 4.538225000000e+01 0.000000000000e+00 7.188560000000e+02 1.852157000000e+02 -1.130887000000e-01 0.000000000000e+00 0.000000000000e+00 1.000000000000e+00 3.779761000000e-03
P3: 7.188560000000e+02 0.000000000000e+00 6.071928000000e+02 -3.372877000000e+02 0.000000000000e+00 7.188560000000e+02 1.852157000000e+02 2.369057000000e+00 0.000000000000e+00 0.000000000000e+00 1.000000000000e+00 4.915215000000e-03
Tr: 4.276802385584e-04 -9.999672484946e-01 -8.084491683471e-03 -1.198459927713e-02 -7.210626507497e-03 8.081198471645e-03 -9.999413164504e-01 -5.403984729748e-02 9.999738645903e-01 4.859485810390e-04 -7.206933692422e-03 -2.921968648686e-01
"""


def rand_pose(rng):
    from scipy.spatial.transform import Rotation
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(rng.normal(0, 0.3, 3)).as_matrix()
    T[:3, 3] = rng.normal(0, 2.0, 3)
    return T


def test_load_poses(tmp_path):
    p = tmp_path / "00.txt"
    p.write_text("1 0 0 0 0 1 0 0 0 0 1 0\n1 0 0 0.5 0 1 0 -0.1 0 0 1 1.2\n")
    T = sio.load_poses(p)
    assert T.shape == (2, 4, 4) and T.dtype == np.float64
    assert np.allclose(T[1, :3, 3], [0.5, -0.1, 1.2])
    assert np.allclose(T[:, 3], [0, 0, 0, 1])


def test_load_calib(tmp_path):
    p = tmp_path / "calib.txt"
    p.write_text(CALIB)
    c = sio.load_calib(p)
    assert c.K.shape == (3, 3)
    assert c.K[0, 0] == pytest.approx(718.856) and c.K[1, 1] == pytest.approx(718.856)
    assert c.K[0, 2] == pytest.approx(607.1928) and c.K[1, 2] == pytest.approx(185.2157)
    assert c.baseline == pytest.approx(386.1448 / 718.856, rel=1e-9)   # ~0.537 m


def test_relative_and_chain_round_trip():
    rng = np.random.default_rng(0)
    poses = np.stack([rand_pose(rng) for _ in range(30)])
    rel = sio.relative(poses)
    assert rel.shape == (29, 4, 4)
    assert np.allclose(rel[0], np.linalg.inv(poses[0]) @ poses[1])
    back = sio.chain(rel, T0=poses[0])
    assert back.shape == (30, 4, 4)
    assert np.allclose(back, poses, atol=1e-9)


def test_chain_starts_at_identity_by_default():
    rel = np.tile(np.eye(4), (3, 1, 1))
    rel[:, 2, 3] = 1.0
    out = sio.chain(rel)
    assert np.allclose(out[0], np.eye(4))
    assert np.allclose(out[:, 2, 3], [0, 1, 2, 3])
