"""Proves svo.io's pose conventions on real data.

Loads 03's ground-truth poses, breaks them into relative motions with io.relative, re-chains
them with io.chain, and checks the result reproduces the original poses. Also saves a top-down
(x-z) plot and logs the max position error to results/experiments.csv.
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from svo import io as sio
from svo.experiments import log_run

POSES_PATH = REPO_ROOT / "data" / "poses" / "03.txt"
FIGURE_PATH = REPO_ROOT / "results" / "figures" / "gt03_replot.png"


def main():
    gt = sio.load_poses(POSES_PATH)
    rel = sio.relative(gt)
    rechained = sio.chain(rel, T0=gt[0])

    max_err = float(np.linalg.norm(rechained[:, :3, 3] - gt[:, :3, 3], axis=1).max())
    print(f"gt03 relative()+chain() round trip: max position error = {max_err:.3e} m")

    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(gt[:, 0, 3], gt[:, 2, 3], label="original", linewidth=2)
    ax.plot(rechained[:, 0, 3], rechained[:, 2, 3], "--", label="re-chained")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    ax.set_title("KITTI 03 ground truth: original vs relative()+chain() (top-down)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend()
    fig.savefig(FIGURE_PATH, dpi=150)
    plt.close(fig)

    run_ids = log_run([{
        "arm": "io-convention-check",
        "metric": "gt_chain_max_err_m",
        "value": max_err,
        "baseline_run_id": "",
        "outcome": "baseline",
        "notes": "relative()+chain() round trip on 03 ground-truth poses; expected ~1e-10",
        "config_hash": "",
        "sequence": "03",
        "frames": f"0:{len(gt)}",
    }])
    print(f"logged {run_ids[0]} -> results/experiments.csv")


if __name__ == "__main__":
    main()
