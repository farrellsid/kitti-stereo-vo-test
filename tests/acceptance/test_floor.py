"""Post-hoc analysis A3: the GT noise floor at WINDOW scale and one testability rule (post-hoc,
2026-06-12).

Interface (svo.nees):
- stationary_runs(rel_T, max_step_m, min_len) keeps its signature and semantics: half-open
  (start, stop) stretches of rel_T whose step length is STRICTLY below max_step_m, at least
  min_len steps long, longest first.
- window_floor(rel_gt, runs, window=10) -> (floor_t (3,), floor_r (3,)): per-axis std (ddof=1)
  of the composed `window`-step GT motion over EVERY window lying inside a run, i.e. every start
  s with a <= s and s + window <= b for a run (a, b) (sliding, not only non-overlapping), as
  e = svo.cov.pose_error(identity, nees.compose(rel_gt[s:s+window])) -> floor_r from e[:3],
  floor_t from e[3:]. A run shorter than `window` contributes nothing.
- testable_scaled(floor, predicted_std, k) -> bool array, floor < sqrt(k) * predicted_std
  (strict).
"""
import numpy as np
import pytest

nees = pytest.importorskip("svo.nees")
sio = pytest.importorskip("svo.io")
if not (hasattr(nees, "window_floor") and hasattr(nees, "testable_scaled")):
    pytest.skip("svo.nees.window_floor / testable_scaled not built yet", allow_module_level=True)

from scipy.spatial.transform import Rotation  # noqa: E402


def trans(x=0.0, y=0.0, z=0.0):
    T = np.eye(4)
    T[:3, 3] = (x, y, z)
    return T


def yaw(rad):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec([0.0, rad, 0.0]).as_matrix()
    return T


def test_stationary_runs_on_hand_pose_list():
    # step lengths (m): 0-4 driving 1.0; 5-16 stopped 0.003 (12 steps); 17-19 driving;
    # 20-29 stopped 0.001 but only 10 steps (< 11); 30 exactly 0.005 (NOT < 0.005);
    # 31-41 stopped 0.004 (11 steps, the min_len edge); 42-44 driving.
    steps = ([1.0] * 5 + [0.003] * 12 + [1.0] * 3 + [0.001] * 10 + [0.005] + [0.004] * 11
             + [1.0] * 3)
    poses = [np.eye(4)]
    for s in steps:
        poses.append(poses[-1] @ trans(z=s))
    rel = sio.relative(np.stack(poses))
    assert nees.stationary_runs(rel, max_step_m=0.005, min_len=11) == [(5, 17), (31, 42)]


def test_window_floor_translation_hand_values():
    # Run (5, 17): 12 stationary steps, x = 0.0002 * (i - 5) m, z = 0.002 m, pure translation.
    # Windows of 10 start at 5, 6, 7: summed x = 0.009, 0.011, 0.013 -> std (ddof=1) 0.002;
    # y and z are identical in every window -> std 0. Steps outside the run move 1 m, so any
    # window leaking out of the run would blow the std up. Run (20, 25) is too short.
    rel = np.stack([trans(z=1.0)] * 30)
    for i in range(5, 17):
        rel[i] = trans(x=0.0002 * (i - 5), z=0.002)
    for i in range(20, 25):
        rel[i] = trans(x=0.0001)
    floor_t, floor_r = nees.window_floor(rel, [(5, 17), (20, 25)], window=10)
    np.testing.assert_allclose(floor_t, [0.002, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(floor_r, [0.0, 0.0, 0.0], atol=1e-12)


def test_window_floor_rotation_hand_values():
    # Same layout, pure yaw about y: 1e-4 * (i - 5) rad per step. Rotations about one axis add,
    # so the windows' rotvec y = 4.5e-3, 5.5e-3, 6.5e-3 -> std 1e-3; translation std 0.
    rel = np.stack([trans(z=1.0)] * 30)
    for i in range(5, 17):
        rel[i] = yaw(1e-4 * (i - 5))
    floor_t, floor_r = nees.window_floor(rel, [(5, 17)], window=10)
    np.testing.assert_allclose(floor_r, [0.0, 1e-3, 0.0], atol=1e-12)
    np.testing.assert_allclose(floor_t, [0.0, 0.0, 0.0], atol=1e-12)


def test_testable_scaled_is_strict():
    # sqrt(4) = 2 exactly: 1 < 2 True, 2 < 2 False (the equality edge), 3 < 2 False.
    got = nees.testable_scaled(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 1.0]), 4.0)
    assert [bool(x) for x in np.asarray(got)] == [True, False, False]
    # sqrt(9) = 3: 0.05 < 0.03 False, 0.05 < 0.06 True, 0.05 < 0.18 True.
    got = nees.testable_scaled(np.array([0.05, 0.05, 0.05]), np.array([0.01, 0.02, 0.06]),
                               9.0)
    assert [bool(x) for x in np.asarray(got)] == [False, True, True]
