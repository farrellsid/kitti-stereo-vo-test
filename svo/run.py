"""Run the stereo VO on one KITTI sequence, write the run folder, log every number.

    python -m svo.run --seq 03 [--frames A B] [--config default | path.json]
                      [--out results/runs] [--tag NAME]

What it does, in order:
1. Refuses forbidden sequences. Tuning data is 03, 06, 04 (smoke) and 00 frames [0, 1500);
   report sequences may only run with the frozen config. The check is delegated to
   svo.freeze.check_run once that module exists; until then the same rule is
   applied here, which simply means report sequences are refused outright.
2. cv2.setNumThreads(1) and preloads the frames, so the per-stage timings measure the VO and
   not OpenCV's thread pool or the disk.
3. Runs svo.vo.VisualOdometry frame by frame and writes
   <out>/<seq>_<start>-<stop>_<tag>/{poses_est.txt, stats.csv, config.json, summary.json}.
4. Evaluates against ground truth with svo.evaluate and appends ONE results/experiments.csv
   row per number (t_rel_pct, r_rel_deg100m, ate_origin_m, ate_se3_m, rpe1_m, rpe10_m,
   fallback_frames, ms_per_frame_median, ms_per_frame_p95), each with its own run_id.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from svo import evaluate as ev
from svo import io as sio
from svo.experiments import CSV_PATH, log_run
from svo.vo import STAGES, VisualOdometry, default_config

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = REPO_ROOT / "data"
DEFAULT_OUT = Path("results/runs")
FROZEN_PATH = Path("configs/frozen-v1.json")

# The tuning-only rule, a fallback copy of svo.freeze's for when that module is absent.
TUNING_SEQS = frozenset({"03", "04", "06"})
SEQ00_TUNING_FRAMES = (0, 1500)

# Preload only while the frames comfortably fit in RAM; above this the loop
# reads them one by one. The reported ms/frame is the sum of the VO's own stage timers in
# either case, so it never includes imread.
PRELOAD_BUDGET_MB = 2048.0


class RunRefused(RuntimeError):
    """The requested sequence/frame range may not be run with this config."""


# ---------------------------------------------------------------------------------------
# Config, hash and the freeze gate
# ---------------------------------------------------------------------------------------

def load_config(spec: str) -> dict:
    """"default" -> svo.vo.default_config(); anything else is a path to a JSON config.

    A frozen config file is {"config": {...}, "hash": "..."} (svo.freeze.write_frozen), so that
    wrapper is unwrapped here: `--config configs/frozen-v1.json` is the obvious way to run the
    frozen config and must mean the config inside it, not the two-key envelope.
    """
    if spec in ("default", "", None):
        return default_config()
    blob = json.loads(Path(spec).read_text(encoding="utf-8"))
    if isinstance(blob, dict) and set(blob) == {"config", "hash"}:
        return blob["config"]
    return blob


def config_hash(cfg: dict) -> str:
    """sha256 of the canonical JSON, via svo.freeze when it is importable."""
    try:
        from svo import freeze
    except ImportError:
        return hashlib.sha256(
            json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return freeze.config_hash(cfg)


def check_run(seq: str, cfg: dict, frames=None, frozen_path: Path = FROZEN_PATH) -> None:
    """Raise RunRefused unless this (sequence, frame range, config) is allowed.

    svo.freeze.FrozenConfigError is re-raised as RunRefused so that callers and tests see one
    exception type whether or not svo/freeze.py exists yet.
    """
    try:
        from svo import freeze
    except ImportError:
        freeze = None
    if freeze is not None:
        try:
            freeze.check_run(seq, cfg, frozen_path, frames=frames)
        except freeze.FrozenConfigError as exc:
            raise RunRefused(str(exc)) from exc
        return
    if seq in TUNING_SEQS:
        return
    if seq == "00":
        lo, hi = SEQ00_TUNING_FRAMES
        if frames is not None and frames[0] >= lo and frames[1] <= hi:
            return
        raise RunRefused("sequence 00 may only be run on frames [0, 1500): pass --frames 0 1500")
    raise RunRefused(
        f"sequence {seq} is a report sequence and may only be run with the frozen config; "
        "svo/freeze.py does not exist yet, so nothing may run on it")


# ---------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------

def sequence_frames(data_root: Path, seq: str):
    d = Path(data_root) / "sequences" / seq
    left = sorted((d / "image_0").glob("*.png"))
    right = sorted((d / "image_1").glob("*.png"))
    if not left:
        raise FileNotFoundError(f"no frames under {d / 'image_0'} (run `python -m svo.data fetch`)")
    if len(left) != len(right):
        raise FileNotFoundError(f"{seq}: {len(left)} left frames but {len(right)} right frames")
    return left, right


def read_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"could not read {path}")
    return img


# ---------------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------------

def write_poses(path: Path, poses: np.ndarray) -> None:
    """KITTI pose format: the top 3 rows of each 4x4, 12 floats per line."""
    np.savetxt(path, np.asarray(poses)[:, :3, :4].reshape(len(poses), 12), fmt="%.12e")


def write_stats(path: Path, stats) -> None:
    cols = (["frame", "n_detected", "n_stereo", "n_depth", "n_tracked", "n_inliers", "fallback"]
            + ["ms_" + s for s in STAGES] + ["ms_total"])
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in stats:
            w.writerow({c: row.get(c, "") for c in cols})


def evaluate_run(gt: np.ndarray, est: np.ndarray, stats, fallback_count: int) -> dict:
    """Every number this run reports, as a {metric: value} dict."""
    t_rel, r_rel = ev.kitti_metrics(ev.segment_errors(gt, est))
    per_frame = np.array([r["ms_total"] for r in stats[1:]], dtype=np.float64)
    if per_frame.size == 0:
        per_frame = np.array([0.0])
    return {
        "t_rel_pct": t_rel,
        "r_rel_deg100m": r_rel,
        "ate_origin_m": ev.ate(gt, est, align="origin"),
        "ate_se3_m": ev.ate(gt, est, align="se3"),
        "rpe1_m": ev.rpe(gt, est, 1),
        "rpe10_m": ev.rpe(gt, est, 10),
        "fallback_frames": float(fallback_count),
        "ms_per_frame_median": float(np.median(per_frame)),
        "ms_per_frame_p95": float(np.percentile(per_frame, 95)),
    }


NOTES = {
    "t_rel_pct": "KITTI segment translation error, pooled over 100-800 m segments (devkit rule)",
    "r_rel_deg100m": "KITTI segment rotation error, pooled over 100-800 m segments",
    "ate_origin_m": "absolute trajectory error RMSE, origin-anchored (headline)",
    "ate_se3_m": "absolute trajectory error RMSE after SE(3) alignment (secondary)",
    "rpe1_m": "mean relative pose error over 1 frame",
    "rpe10_m": "mean relative pose error over 10 frames",
    "fallback_frames": "frames where PnP gave < n_min_inliers and constant velocity was used",
    "ms_per_frame_median": "median sum of the per-stage timers (detect+stereo+track+pnp+refine), "
                           "cv2.setNumThreads(1), frames preloaded",
    "ms_per_frame_p95": "95th percentile of the same per-frame stage total",
}


# ---------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m svo.run")
    ap.add_argument("--seq", required=True, help="KITTI sequence, e.g. 03")
    ap.add_argument("--frames", nargs=2, type=int, metavar=("A", "B"),
                    help="half-open frame range [A, B); default is the whole sequence")
    ap.add_argument("--config", default="default", help='"default" or a path to a JSON config')
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="run folder root")
    ap.add_argument("--tag", default="default", help="run name; also the experiments.csv arm")
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--frozen", default=str(FROZEN_PATH))
    ap.add_argument("--outcome", default="baseline", choices=["baseline", "kept", "dead-end"])
    ap.add_argument("--baseline-run", default="", help="run_id these numbers are compared against")
    ap.add_argument("--note", default="", help="appended to every logged row's notes")
    ap.add_argument("--preload", default="auto", choices=["auto", "on", "off"])
    ap.add_argument("--no-log", action="store_true", help="do not append to experiments.csv")
    a = ap.parse_args(argv)

    cv2.setNumThreads(1)
    seq = a.seq
    cfg = load_config(a.config)
    data_root = Path(a.data_root)

    left, right = sequence_frames(data_root, seq)
    start, stop = (0, len(left)) if a.frames is None else (a.frames[0], a.frames[1])
    if not (0 <= start < stop <= len(left)):
        raise SystemExit(f"--frames {start} {stop} outside [0, {len(left)}] for sequence {seq}")
    check_run(seq, cfg, frames=(start, stop), frozen_path=Path(a.frozen))

    calib = sio.load_calib(data_root / "sequences" / seq / "calib.txt")
    n_frames = stop - start
    probe = read_gray(left[start])
    est_mb = 2.0 * n_frames * probe.nbytes / (1024 * 1024)
    preload = a.preload == "on" or (a.preload == "auto" and est_mb <= PRELOAD_BUDGET_MB)
    print(f"sequence {seq} frames [{start}, {stop}) : {probe.shape[1]}x{probe.shape[0]}, "
          f"fx={calib.K[0, 0]:.3f}, baseline={calib.baseline:.4f} m, "
          f"{'preloaded' if preload else 'streamed'} ({est_mb:.0f} MB)")

    pairs = None
    if preload:
        pairs = [(read_gray(left[i]), read_gray(right[i])) for i in range(start, stop)]

    vo = VisualOdometry(calib.K, calib.baseline, cfg)
    poses = np.empty((n_frames, 4, 4), dtype=np.float64)
    for k in range(n_frames):
        img_l, img_r = pairs[k] if preload else (read_gray(left[start + k]),
                                                 read_gray(right[start + k]))
        poses[k] = vo.process(img_l, img_r)
        if (k + 1) % 100 == 0 or k + 1 == n_frames:
            print(f"  frame {k + 1}/{n_frames}  inliers={vo.stats[k]['n_inliers']}  "
                  f"fallbacks={vo.fallback_count}")

    gt = sio.load_poses(data_root / "poses" / f"{seq}.txt")[start:stop]
    metrics = evaluate_run(gt, poses, vo.stats, vo.fallback_count)
    chash = config_hash(cfg)

    run_dir = Path(a.out) / f"{seq}_{start}-{stop}_{a.tag.replace(' ', '-')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    write_poses(run_dir / "poses_est.txt", poses)
    write_stats(run_dir / "stats.csv", vo.stats)
    (run_dir / "config.json").write_text(
        json.dumps({"config": cfg, "hash": chash}, indent=2, sort_keys=True), encoding="utf-8")

    frames_label = f"{start}:{stop}"
    run_ids = []
    if not a.no_log:
        run_ids = log_run([{
            "arm": a.tag,
            "metric": name,
            "value": value,
            "baseline_run_id": a.baseline_run,
            "outcome": a.outcome,
            "notes": NOTES[name] + (f"; {a.note}" if a.note else ""),
            "config_hash": chash,
            "sequence": seq,
            "frames": frames_label,
        } for name, value in metrics.items()], path=REPO_ROOT / CSV_PATH)

    (run_dir / "summary.json").write_text(json.dumps({
        "sequence": seq, "frames": frames_label, "tag": a.tag, "config_hash": chash,
        "preloaded": preload, "metrics": metrics,
        "run_ids": dict(zip(metrics, run_ids)) if run_ids else {},
    }, indent=2, sort_keys=True), encoding="utf-8")

    print(f"\nrun folder: {run_dir}")
    for (name, value), rid in zip(metrics.items(), run_ids or [""] * len(metrics)):
        print(f"  {name:<22} {value:>12.4f}  {rid}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
