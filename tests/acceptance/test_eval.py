"""Acceptance tests for the trajectory evaluator (svo.evaluate).

Every expected value is derived by hand from a simple trajectory (see the comments), not
computed by a second implementation of the same algorithm.

Conventions fixed here:
- A trajectory is an (N, 4, 4) float64 array of camera-to-world poses T_w_i (KITTI poses
  files give the same thing as 3x4 rows).
- Segment errors follow the KITTI devkit: segment lengths 100..800 m, first frames every
  `step` (10) frames, the last frame is the FIRST frame whose ground-truth distance is
  STRICTLY greater than dist[first] + length, distances come from ground truth only,
  pose_error = inv(inv(est[f]) @ est[l]) @ (inv(gt[f]) @ gt[l]),
  r_err = rotation angle(pose_error) / length  [rad/m],
  t_err = norm(translation(pose_error)) / length  [m/m].
- t_rel is mean(t_err) * 100 [%]; r_rel is mean(r_err) * (180/pi) * 100 [deg / 100 m].
"""
import math

import numpy as np
import pytest

ev = pytest.importorskip("svo.evaluate")

LENGTHS = (100, 200, 300, 400, 500, 600, 700, 800)


def straight(n, scale=1.0):
    """Camera moves +z, `scale` metres per frame, no rotation."""
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, 2, 3] = scale * np.arange(n)
    return T


def roty(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def yaw_drift(n, omega):
    """Each step: rotate by omega about the camera y axis, then move 1 m along local z."""
    T = np.tile(np.eye(4), (n, 1, 1))
    step = np.eye(4)
    step[:3, :3] = roty(omega)
    step[2, 3] = 1.0
    for i in range(1, n):
        T[i] = T[i - 1] @ step
    return T


def segment_counts(n_frames):
    """Number of KITTI segments per length on a 1 m/frame straight line of n_frames frames.
    dist[i] = i, so the last frame of a segment starting at f is f + L + 1 (strict >), and it
    exists when f + L + 1 <= n_frames - 1. First frames are 0, 10, 20, ..."""
    out = {}
    for L in LENGTHS:
        max_f = n_frames - 1 - (L + 1)
        out[L] = 0 if max_f < 0 else max_f // 10 + 1
    return out


def expected_mean(n_frames, per_segment):
    counts = segment_counts(n_frames)
    total = sum(counts.values())
    return sum(counts[L] * per_segment(L) for L in LENGTHS) / total


def test_distances_are_cumulative_path_length():
    d = ev.trajectory_distances(straight(5, 2.0))
    assert np.allclose(d, [0, 2, 4, 6, 8])


def test_perfect_estimate_has_zero_error():
    gt = straight(1001)
    errs = ev.segment_errors(gt, gt.copy())
    assert len(errs) == sum(segment_counts(1001).values())
    t, r = ev.kitti_metrics(errs)
    assert t == pytest.approx(0.0, abs=1e-12)
    assert r == pytest.approx(0.0, abs=1e-12)


def test_segment_rule_strictly_greater_and_step_10():
    gt = straight(1001)
    errs = ev.segment_errors(gt, gt.copy())
    firsts_100 = sorted(e.first for e in errs if e.length == 100)
    # f + 101 <= 1000  ->  f <= 899, every 10 frames
    assert firsts_100 == list(range(0, 900, 10))
    assert {e.length for e in errs} == set(LENGTHS)


def test_two_percent_scale_error():
    # est travels 1.02 m per true metre. A segment from f covers L + 1 true metres
    # (strict > rule), so its translation error is 0.02 * (L + 1) metres, divided by L.
    gt, est = straight(1001), straight(1001, 1.02)
    errs = ev.segment_errors(gt, est)
    for e in errs:
        assert e.t_err == pytest.approx(0.02 * (e.length + 1) / e.length, rel=1e-9)
        assert e.r_err == pytest.approx(0.0, abs=1e-12)
    t, r = ev.kitti_metrics(errs)
    assert t == pytest.approx(100 * expected_mean(1001, lambda L: 0.02 * (L + 1) / L), rel=1e-9)
    assert r == pytest.approx(0.0, abs=1e-9)


def test_distances_come_from_ground_truth_only():
    # A wildly over-scaled estimate must not change which frames end each segment.
    gt, est = straight(1001), straight(1001, 3.0)
    a = [(e.first, e.length) for e in ev.segment_errors(gt, est)]
    b = [(e.first, e.length) for e in ev.segment_errors(gt, gt.copy())]
    assert a == b


def test_constant_yaw_drift_rotation_error():
    # GT straight; est turns omega rad every frame. Over a segment of L + 1 frames the
    # rotation error angle is omega * (L + 1), divided by L metres.
    omega = 0.001
    gt, est = straight(1001), yaw_drift(1001, omega)
    errs = ev.segment_errors(gt, est)
    for e in errs:
        assert e.r_err == pytest.approx(omega * (e.length + 1) / e.length, rel=1e-6)
    _, r = ev.kitti_metrics(errs)
    exp = expected_mean(1001, lambda L: omega * (L + 1) / L) * (180 / math.pi) * 100
    assert r == pytest.approx(exp, rel=1e-6)


def test_pooled_vs_per_sequence_mean():
    # Sequence A: 1001 frames at 2 % scale error; B: 501 frames at 4 %. Pooled averages
    # all segments together (devkit convention); per_seq_mean averages the two sequence values.
    ea = ev.segment_errors(straight(1001), straight(1001, 1.02))
    eb = ev.segment_errors(straight(501), straight(501, 1.04))
    s = ev.summarize({"A": ea, "B": eb})
    ta = 100 * expected_mean(1001, lambda L: 0.02 * (L + 1) / L)
    tb = 100 * expected_mean(501, lambda L: 0.04 * (L + 1) / L)
    na, nb = sum(segment_counts(1001).values()), sum(segment_counts(501).values())
    assert s["per_seq_mean"][0] == pytest.approx((ta + tb) / 2, rel=1e-9)
    assert s["pooled"][0] == pytest.approx((na * ta + nb * tb) / (na + nb), rel=1e-9)


def test_ate_origin_anchored_removes_a_rigid_offset():
    # est = G @ gt for a rigid G: anchoring est[0] onto gt[0] removes it exactly.
    gt = yaw_drift(200, 0.01)
    G = np.eye(4)
    G[:3, :3] = roty(0.7)
    G[:3, 3] = [5.0, -1.0, 3.0]
    est = np.einsum("ij,njk->nik", G, gt)
    assert ev.ate(gt, est, align="origin") == pytest.approx(0.0, abs=1e-9)


def test_ate_origin_keeps_early_heading_error_se3_hides_it():
    # gt[0] = I, positions (0, 0, i). est keeps frame 0 but every later pose is rotated by
    # theta about y around the origin: positions Ry(theta) (0, 0, i). Origin-anchored error
    # per frame = 2 i sin(theta / 2); SE(3) alignment rotates it back exactly.
    n, theta = 101, 0.05
    gt = straight(n)
    R = np.eye(4)
    R[:3, :3] = roty(theta)
    est = gt.copy()
    est[1:] = np.einsum("ij,njk->nik", R, gt[1:])
    i = np.arange(n)
    exp = 2 * math.sin(theta / 2) * math.sqrt(np.mean(i.astype(float) ** 2))
    assert ev.ate(gt, est, align="origin") == pytest.approx(exp, rel=1e-9)
    assert ev.ate(gt, est, align="se3") == pytest.approx(0.0, abs=1e-6)


def test_ate_sim3_removes_scale_se3_does_not():
    gt = yaw_drift(150, 0.02)
    est = gt.copy()
    est[:, :3, 3] *= 1.5
    assert ev.ate(gt, est, align="sim3") == pytest.approx(0.0, abs=1e-6)
    assert ev.ate(gt, est, align="se3") > 0.1


def test_rpe_translation_on_scale_error():
    # 2 % scale on 1 m steps: every pair delta frames apart is off by 0.02 * delta metres.
    gt, est = straight(300), straight(300, 1.02)
    assert ev.rpe(gt, est, delta=1) == pytest.approx(0.02, rel=1e-9)
    assert ev.rpe(gt, est, delta=10) == pytest.approx(0.2, rel=1e-9)


def test_block_bootstrap_ci():
    lo, hi = ev.block_bootstrap_ci(np.full(1000, 5.0), block=100, B=500, seed=0)
    assert lo == pytest.approx(5.0) and hi == pytest.approx(5.0)
    x = np.random.default_rng(1).normal(0.0, 1.0, 2000)
    a = ev.block_bootstrap_ci(x, block=100, B=1000, seed=3)
    b = ev.block_bootstrap_ci(x, block=100, B=1000, seed=3)
    assert a == b                      # deterministic for a seed
    assert a[0] < x.mean() < a[1]
    assert a[1] - a[0] < 0.3           # sd of a 2000-sample mean is ~0.022
