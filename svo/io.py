"""Loaders and pose conventions for KITTI odometry.

Conventions (fixed by tests/acceptance/test_io.py):
- Poses: (N, 4, 4) float64, camera-to-world T_w_i, parsed from KITTI's 12-floats-per-line
  pose files (each line is the top 3 rows of a 4x4; the bottom row is [0, 0, 0, 1]).
- Relative motion: T_i_{i+1} = inv(T_w_i) @ T_w_{i+1} (pose of camera i+1 seen from camera i).
- Chaining: T_w_{i+1} = T_w_i @ T_i_{i+1}.
- Calibration: K is the left gray camera's (P0) 3x3 part; baseline (metres) is
  -P1[0, 3] / P1[0, 0].
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np

PathLike = Union[str, Path]


@dataclass(frozen=True)
class Calib:
    K: np.ndarray
    baseline: float
    P0: np.ndarray
    P1: np.ndarray
    P2: np.ndarray
    P3: np.ndarray
    Tr: np.ndarray


def load_poses(path: PathLike) -> np.ndarray:
    """Load a KITTI poses file into (N, 4, 4) float64 camera-to-world poses."""
    rows = np.loadtxt(path, dtype=np.float64, ndmin=2)
    n = rows.shape[0]
    T = np.tile(np.eye(4, dtype=np.float64), (n, 1, 1))
    T[:, :3, :4] = rows.reshape(n, 3, 4)
    return T


def load_calib(path: PathLike) -> Calib:
    """Load a KITTI calib.txt (P0..P3, Tr lines) into a Calib."""
    mats = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        label, rest = line.split(":", 1)
        vals = np.array([float(x) for x in rest.split()], dtype=np.float64)
        mats[label.strip()] = vals.reshape(3, 4)
    P0, P1 = mats["P0"], mats["P1"]
    K = P0[:, :3].copy()
    baseline = -P1[0, 3] / P1[0, 0]
    return Calib(K=K, baseline=float(baseline), P0=P0, P1=P1,
                 P2=mats["P2"], P3=mats["P3"], Tr=mats["Tr"])


def relative(poses: np.ndarray) -> np.ndarray:
    """T_i_{i+1} = inv(T_w_i) @ T_w_{i+1} for each consecutive pair. (N,4,4) -> (N-1,4,4)."""
    poses = np.asarray(poses, dtype=np.float64)
    return np.linalg.inv(poses[:-1]) @ poses[1:]


def chain(rel: np.ndarray, T0: np.ndarray = None) -> np.ndarray:
    """Re-chain relative motions into absolute poses: T_w_{i+1} = T_w_i @ T_i_{i+1}.

    (N-1,4,4) relative motions -> (N,4,4) absolute poses, starting from T0 (identity if
    omitted).
    """
    rel = np.asarray(rel, dtype=np.float64)
    T0 = np.eye(4, dtype=np.float64) if T0 is None else np.asarray(T0, dtype=np.float64)
    n = rel.shape[0] + 1
    out = np.empty((n, 4, 4), dtype=np.float64)
    out[0] = T0
    for i in range(1, n):
        out[i] = out[i - 1] @ rel[i - 1]
    return out
