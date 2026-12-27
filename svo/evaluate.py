"""Trajectory evaluator: KITTI segment metrics (t_rel/r_rel), ATE, RPE, block bootstrap CIs.

Conventions (fixed by tests/acceptance/test_eval.py):
- A trajectory is an (N, 4, 4) float64 array of camera-to-world poses T_w_i.
- KITTI segment rule: lengths 100..800 m, first frames every `step` (10) frames, the last
  frame is the FIRST frame whose ground-truth distance is STRICTLY greater than
  dist[first] + length; distances come from ground truth only.
  pose_error = inv(inv(est[f]) @ est[l]) @ (inv(gt[f]) @ gt[l])
  r_err = rotation angle(pose_error) / length [rad/m]; t_err = norm(translation(pose_error)) /
  length [m/m]. t_rel (%) is mean(t_err)*100; r_rel (deg/100m) is mean(r_err)*(180/pi)*100.
- Headline ATE is origin-anchored (whole-trajectory alignment hides early heading
  error); SE(3)-aligned is secondary; Sim(3) alignment is a diagnostic only (removes scale).
"""
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

LENGTHS = (100, 200, 300, 400, 500, 600, 700, 800)
STEP = 10


@dataclass(frozen=True)
class SegmentError:
    first: int
    last: int
    length: int
    t_err: float
    r_err: float


def trajectory_distances(poses: np.ndarray) -> np.ndarray:
    """Cumulative path length at each frame, starting at 0."""
    poses = np.asarray(poses, dtype=np.float64)
    pos = poses[:, :3, 3]
    d = np.zeros(len(poses), dtype=np.float64)
    if len(poses) > 1:
        step_len = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        d[1:] = np.cumsum(step_len)
    return d


def segment_errors(gt: np.ndarray, est: np.ndarray, lengths: Sequence[int] = LENGTHS,
                    step: int = STEP) -> List[SegmentError]:
    """KITTI-devkit-style segment errors: see module docstring for the exact rule."""
    gt = np.asarray(gt, dtype=np.float64)
    est = np.asarray(est, dtype=np.float64)
    n = len(gt)
    dist = trajectory_distances(gt)
    gt_inv = np.linalg.inv(gt)
    est_inv = np.linalg.inv(est)

    out = []
    for first in range(0, n, step):
        for length in lengths:
            target = dist[first] + length
            after = np.flatnonzero(dist[first:] > target)
            if after.size == 0:
                continue
            last = first + int(after[0])
            rel_gt = gt_inv[first] @ gt[last]
            rel_est = est_inv[first] @ est[last]
            pose_err = np.linalg.inv(rel_est) @ rel_gt
            t_err = float(np.linalg.norm(pose_err[:3, 3]) / length)
            angle = Rotation.from_matrix(pose_err[:3, :3]).magnitude()
            r_err = float(angle / length)
            out.append(SegmentError(first=first, last=last, length=length,
                                     t_err=t_err, r_err=r_err))
    return out


def kitti_metrics(errs: Sequence[SegmentError]) -> Tuple[float, float]:
    """(t_rel %, r_rel deg/100m) pooled over the given segment errors."""
    if not errs:
        return 0.0, 0.0
    t = float(np.mean([e.t_err for e in errs])) * 100.0
    r = float(np.mean([e.r_err for e in errs])) * (180.0 / np.pi) * 100.0
    return t, r


def summarize(by_sequence: Dict[str, Sequence[SegmentError]]) -> dict:
    """Pooled (all segments together) and per-sequence-mean kitti_metrics."""
    all_errs = [e for errs in by_sequence.values() for e in errs]
    pooled = kitti_metrics(all_errs)
    per_seq = [kitti_metrics(errs) for errs in by_sequence.values()]
    per_seq_mean = (float(np.mean([p[0] for p in per_seq])),
                     float(np.mean([p[1] for p in per_seq])))
    return {"pooled": pooled, "per_seq_mean": per_seq_mean}


def _umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool):
    """Least-squares rigid (or similarity, if with_scale) alignment mapping src onto dst.

    Returns (R, t, c) such that c * (R @ src_i) + t ~= dst_i. Handles the reflection case
    (Umeyama 1991): the sign of the smallest singular value's contribution is flipped so
    that det(R) == +1.
    """
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst
    d = src.shape[1]

    H = src_c.T @ dst_c
    U, S, Vt = np.linalg.svd(H)
    sign = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    D = np.eye(d)
    D[-1, -1] = sign
    R = Vt.T @ D @ U.T

    if with_scale:
        var_src = float((src_c ** 2).sum())
        c = float(np.trace(np.diag(S) @ D) / var_src) if var_src > 0 else 1.0
    else:
        c = 1.0

    t = mu_dst - c * (R @ mu_src)
    return R, t, c


def ate(gt: np.ndarray, est: np.ndarray, align: str = "origin") -> float:
    """RMSE of position error after the given alignment.

    align="origin": anchor est[0] onto gt[0] (rigid), the headline metric.
    align="se3": whole-trajectory rigid (rotation+translation) alignment, secondary.
    align="sim3": whole-trajectory similarity (+scale) alignment, diagnostic only.
    """
    gt = np.asarray(gt, dtype=np.float64)
    est = np.asarray(est, dtype=np.float64)
    gt_pos = gt[:, :3, 3]
    est_pos = est[:, :3, 3]

    if align == "origin":
        G = gt[0] @ np.linalg.inv(est[0])
        aligned = (G[:3, :3] @ est_pos.T).T + G[:3, 3]
    elif align in ("se3", "sim3"):
        R, t, c = _umeyama(est_pos, gt_pos, with_scale=(align == "sim3"))
        aligned = c * (R @ est_pos.T).T + t
    else:
        raise ValueError(f"unknown align mode: {align!r}")

    err = np.linalg.norm(aligned - gt_pos, axis=1)
    return float(np.sqrt(np.mean(err ** 2)))


def rpe(gt: np.ndarray, est: np.ndarray, delta: int) -> float:
    """Mean translation error (metres) of relative motions `delta` frames apart."""
    gt = np.asarray(gt, dtype=np.float64)
    est = np.asarray(est, dtype=np.float64)
    n = len(gt)
    errs = []
    for i in range(n - delta):
        rel_gt = np.linalg.inv(gt[i]) @ gt[i + delta]
        rel_est = np.linalg.inv(est[i]) @ est[i + delta]
        pose_err = np.linalg.inv(rel_est) @ rel_gt
        errs.append(np.linalg.norm(pose_err[:3, 3]))
    return float(np.mean(errs))


def block_bootstrap_ci(x: np.ndarray, block: int, B: int, seed: int,
                        alpha: float = 0.05) -> Tuple[float, float]:
    """Moving block bootstrap CI for the mean of `x` (non-overlapping-window friendly)."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    max_start = n - block
    means = np.empty(B, dtype=np.float64)
    offsets = np.arange(block)
    for b in range(B):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        idx = (starts[:, None] + offsets[None, :]).ravel()[:n]
        means[b] = x[idx].mean()
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)
