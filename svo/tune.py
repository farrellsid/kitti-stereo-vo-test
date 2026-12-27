"""Tuning grid, ablation ladder, and the B1 sanity baseline. Tuning data ONLY:
sequences 03, 06, and 00 frames [0, 1500) (the tuning split). Writes configs/tuned.json.

    python -m svo.tune --grid configs/grid.json --out configs/tuned.json
                       [--data-root data] [--frozen configs/frozen-v1.json]
                       [--baseline-run rNNN] [--note TEXT]

What it does, in order:
1. Expands configs/grid.json into a small grid of candidate configs (a cartesian product of
   the axes in the file). Every candidate is run, SEPARATELY, on
   each of the three tuning runs; the objective is the mean t_rel over those three runs, ties
   broken by fewer total fallback frames. svo.freeze.check_run (via
   svo.run.check_run) is called before every run, so a config that somehow named a report
   sequence would be refused, not silently skipped.
2. Logs every candidate to results/experiments.csv: the winner's full per-sequence metrics as
   outcome="kept", every loser's objective-relevant numbers as outcome="dead-end" compared
   against the winner, and one row for the tuning effort (number of configs tried).
3. Writes configs/tuned.json: the winning config, unchanged except that sigma_px, sigma_d and
   k_t_fit stay the placeholders default_config() already has (the freeze step fits them).
4. Runs the ablation ladder on the winner (no bucketing -> bucketing -> + LM refine) and the
   B1 constant-velocity sanity baseline (first frame pair measured, then repeated), tagging
   rows "ladder-1".."ladder-3" and "B1".

This module performs no network or filesystem access on import; actually invoking main() runs
real VO over real tuning sequences.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from svo import evaluate as ev
from svo import io as sio
from svo.experiments import CSV_PATH, log_run
from svo.run import (DEFAULT_DATA_ROOT, NOTES, check_run, config_hash, evaluate_run,
                     load_config, read_gray, sequence_frames)
from svo.vo import VisualOdometry

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FROZEN = Path("configs/frozen-v1.json")

# Tuning data only: each run separately; the objective is their mean t_rel.
TUNING_RUNS = (("03", None), ("06", None), ("00", (0, 1500)))

LADDER_DESC = {
    1: "ablation rung 1/3: no bucketing (single bucket, same total feature budget as the "
       "winner) and no LM refine -- the bare RANSAC pose",
    2: "ablation rung 2/3: bucketing restored (the winner's bucket_grid), still no LM refine",
    3: "ablation rung 3/3: bucketing + LM refine -- the full tuned system (= the grid winner)",
}


# ---------------------------------------------------------------------------------------
# Grid expansion
# ---------------------------------------------------------------------------------------

def _apply_axis(cfg: dict, name: str, value) -> dict:
    """One grid axis's value applied onto a copy of cfg.

    `depth_gate_m` is a paired [min, max] axis (not two independently-crossed parameters: a
    bare cartesian product over min/max separately could generate min >= max combinations).
    """
    cfg = dict(cfg)
    if name == "depth_gate_m":
        cfg["min_depth_m"], cfg["max_depth_m"] = float(value[0]), float(value[1])
    else:
        cfg[name] = value
    return cfg


def build_grid(grid_spec: dict) -> list:
    """grid_spec (configs/grid.json, parsed) -> list of candidate config dicts.

    The cartesian product of every axis, applied over `base_config` ("default" or a path).
    Axis order is sorted by name so the candidate order is deterministic and reproducible.
    """
    base = load_config(grid_spec.get("base_config", "default"))
    axes = grid_spec["axes"]
    names = sorted(axes)
    configs = []
    for combo in itertools.product(*(axes[n] for n in names)):
        cfg = base
        for name, value in zip(names, combo):
            cfg = _apply_axis(cfg, name, value)
        configs.append(cfg)
    return configs


# ---------------------------------------------------------------------------------------
# Running one config on the tuning sequences
# ---------------------------------------------------------------------------------------

def _frames_label(seq: str, frames, data_root: Path) -> str:
    if frames is not None:
        return f"{frames[0]}:{frames[1]}"
    left, _ = sequence_frames(data_root, seq)
    return f"0:{len(left)}"


def _run_once(cfg: dict, data_root: Path, seq: str, frames) -> tuple:
    """Run the VO once on (seq, frames) with cfg. -> (poses (N,4,4), vo, gt (N,4,4))."""
    left, right = sequence_frames(data_root, seq)
    start, stop = (0, len(left)) if frames is None else frames
    calib = sio.load_calib(data_root / "sequences" / seq / "calib.txt")
    vo = VisualOdometry(calib.K, calib.baseline, cfg)
    poses = np.empty((stop - start, 4, 4), dtype=np.float64)
    for k in range(start, stop):
        poses[k - start] = vo.process(read_gray(left[k]), read_gray(right[k]))
    gt = sio.load_poses(data_root / "poses" / f"{seq}.txt")[start:stop]
    return poses, vo, gt


def run_tuning_metrics(cfg: dict, data_root: Path, frozen_path: Path = DEFAULT_FROZEN) -> dict:
    """Run `cfg` on every tuning run separately. -> {seq: metrics_dict (svo.run.evaluate_run)}."""
    out = {}
    for seq, frames in TUNING_RUNS:
        check_run(seq, cfg, frames=frames, frozen_path=frozen_path)
        poses, vo, gt = _run_once(cfg, data_root, seq, frames)
        out[seq] = evaluate_run(gt, poses, vo.stats, vo.fallback_count)
    return out


def objective(metrics_by_seq: dict) -> tuple:
    """-> (mean_t_rel_pct, total_fallback_frames): the grid objective and its tie-break."""
    t_rels = [m["t_rel_pct"] for m in metrics_by_seq.values()]
    fallbacks = sum(m["fallback_frames"] for m in metrics_by_seq.values())
    return float(np.mean(t_rels)), float(fallbacks)


# ---------------------------------------------------------------------------------------
# Ablation ladder
# ---------------------------------------------------------------------------------------

def build_ladder_configs(winner_cfg: dict) -> list:
    """[rung1, rung2, rung3] configs for the winner: no bucketing -> bucketing -> + LM refine.

    Rung 1 keeps the winner's total feature budget (rows * cols * max_per_bucket) but detects
    it as a single global bucket, so the ablation isolates bucketing's spatial effect rather
    than also starving the frame of points.
    """
    rows, cols = (int(v) for v in winner_cfg["bucket_grid"])
    cap = int(winner_cfg["max_per_bucket"])

    rung1 = dict(winner_cfg)
    rung1["bucket_grid"] = [1, 1]
    rung1["max_per_bucket"] = rows * cols * cap
    rung1["refine_lm"] = False

    rung2 = dict(winner_cfg)
    rung2["refine_lm"] = False

    rung3 = dict(winner_cfg)
    rung3["refine_lm"] = True

    return [rung1, rung2, rung3]


def run_ladder(winner_cfg: dict, data_root: Path, frozen_path: Path = DEFAULT_FROZEN,
              note: str = "") -> None:
    """Run and log the 3-rung ablation ladder on the tuning sequences (tags ladder-1..3)."""
    prev_ids = {}
    for rung_i, cfg in enumerate(build_ladder_configs(winner_cfg), start=1):
        metrics_by_seq = run_tuning_metrics(cfg, data_root, frozen_path=frozen_path)
        chash = config_hash(cfg)
        rows = []
        for seq, m in metrics_by_seq.items():
            frames_label = _frames_label(seq, dict(TUNING_RUNS)[seq], data_root)
            for name, value in m.items():
                rows.append({
                    "arm": f"ladder-{rung_i}", "metric": name, "value": value,
                    "baseline_run_id": prev_ids.get((seq, name), ""),
                    "outcome": "baseline" if rung_i == 1 else "kept",
                    "notes": LADDER_DESC[rung_i] + (f"; {note}" if note else ""),
                    "config_hash": chash, "sequence": seq, "frames": frames_label,
                })
        ids = log_run(rows, path=REPO_ROOT / CSV_PATH)
        prev_ids = {(r["sequence"], r["metric"]): rid for r, rid in zip(rows, ids)}


# ---------------------------------------------------------------------------------------
# B1: constant-velocity sanity line
# ---------------------------------------------------------------------------------------

def run_b1(cfg: dict, data_root: Path, seq: str, frames) -> dict:
    """Measure only the first frame pair's motion, then repeat it for every later frame.

    -> trajectory metrics only (t_rel, r_rel, ATE, RPE); no per-stage timing is reported since
    the pipeline is not actually run past the first transition, so a runtime number would be
    meaningless rather than merely optimistic.
    """
    left, right = sequence_frames(data_root, seq)
    start, stop = (0, len(left)) if frames is None else frames
    calib = sio.load_calib(data_root / "sequences" / seq / "calib.txt")
    vo = VisualOdometry(calib.K, calib.baseline, cfg)
    vo.process(read_gray(left[start]), read_gray(right[start]))
    vo.process(read_gray(left[start + 1]), read_gray(right[start + 1]))
    T01 = vo.last_motion if vo.last_motion is not None else np.eye(4)

    n = stop - start
    poses = np.empty((n, 4, 4), dtype=np.float64)
    poses[0] = np.eye(4)
    for k in range(1, n):
        poses[k] = poses[k - 1] @ T01

    gt = sio.load_poses(data_root / "poses" / f"{seq}.txt")[start:stop]
    t_rel, r_rel = ev.kitti_metrics(ev.segment_errors(gt, poses))
    return {
        "t_rel_pct": t_rel,
        "r_rel_deg100m": r_rel,
        "ate_origin_m": ev.ate(gt, poses, align="origin"),
        "ate_se3_m": ev.ate(gt, poses, align="se3"),
        "rpe1_m": ev.rpe(gt, poses, 1),
        "rpe10_m": ev.rpe(gt, poses, 10),
        "fallback_frames": 0.0,
    }


def run_b1_all(cfg: dict, data_root: Path, frozen_path: Path = DEFAULT_FROZEN,
               note: str = "") -> None:
    """Run and log B1 on every tuning run (tag "B1")."""
    for seq, frames in TUNING_RUNS:
        check_run(seq, cfg, frames=frames, frozen_path=frozen_path)
        m = run_b1(cfg, data_root, seq, frames)
        frames_label = _frames_label(seq, frames, data_root)
        rows = [{
            "arm": "B1", "metric": name, "value": value,
            "baseline_run_id": "", "outcome": "baseline",
            "notes": "constant-velocity sanity line: only the first frame pair is measured; "
                     "that motion is repeated for every later frame, showing how much "
                     "per-frame measurement adds" + (f"; {note}" if note else ""),
            "config_hash": config_hash(cfg), "sequence": seq, "frames": frames_label,
        } for name, value in m.items()]
        log_run(rows, path=REPO_ROOT / CSV_PATH)


# ---------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m svo.tune")
    ap.add_argument("--grid", required=True, help="path to the grid spec (configs/grid.json)")
    ap.add_argument("--out", required=True, help="where to write the winning config")
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--frozen", default=str(DEFAULT_FROZEN))
    ap.add_argument("--baseline-run", default="",
                    help="run_id the grid winner's numbers are compared against (e.g. the "
                         "untuned 03 baseline)")
    ap.add_argument("--note", default="", help="appended to every logged row's notes")
    a = ap.parse_args(argv)

    cv2.setNumThreads(1)
    data_root = Path(a.data_root)
    frozen_path = Path(a.frozen)
    grid_spec = json.loads(Path(a.grid).read_text(encoding="utf-8"))
    configs = build_grid(grid_spec)
    print(f"tuning grid: {len(configs)} configs from {a.grid}")

    results = []
    for i, cfg in enumerate(configs):
        metrics_by_seq = run_tuning_metrics(cfg, data_root, frozen_path=frozen_path)
        mean_t_rel, fallbacks = objective(metrics_by_seq)
        results.append({"cfg": cfg, "metrics": metrics_by_seq, "mean_t_rel": mean_t_rel,
                        "fallbacks": fallbacks})
        print(f"  [{i + 1}/{len(configs)}] mean_t_rel={mean_t_rel:.4f}%  "
              f"fallback_frames={fallbacks:.0f}")

    winner_idx = min(range(len(results)),
                     key=lambda i: (results[i]["mean_t_rel"], results[i]["fallbacks"]))
    winner = results[winner_idx]
    winner_hash = config_hash(winner["cfg"])

    log_run([{
        "arm": "grid search", "metric": "tuning_effort_n_configs", "value": float(len(configs)),
        "baseline_run_id": "", "outcome": "baseline",
        "notes": "number of configs tried in the tuning grid (configs/grid.json)"
                 + (f"; {a.note}" if a.note else ""),
        "config_hash": "", "sequence": "03+06+00", "frames": "tuning",
    }], path=REPO_ROOT / CSV_PATH)

    winner_rows = []
    for seq, m in winner["metrics"].items():
        frames_label = _frames_label(seq, dict(TUNING_RUNS)[seq], data_root)
        for name, value in m.items():
            winner_rows.append({
                "arm": f"grid winner cand{winner_idx:02d}", "metric": name, "value": value,
                "baseline_run_id": a.baseline_run, "outcome": "kept",
                "notes": f"winning config of the tuning grid ({len(configs)} tried); "
                         + NOTES.get(name, name) + (f"; {a.note}" if a.note else ""),
                "config_hash": winner_hash, "sequence": seq, "frames": frames_label,
            })
    winner_rows.append({
        "arm": f"grid winner cand{winner_idx:02d}", "metric": "mean_t_rel_pct",
        "value": winner["mean_t_rel"], "baseline_run_id": a.baseline_run, "outcome": "kept",
        "notes": "grid objective: mean t_rel over 03, 06 and 00[0:1500), run separately"
                 + (f"; {a.note}" if a.note else ""),
        "config_hash": winner_hash, "sequence": "03+06+00", "frames": "tuning",
    })
    winner_ids = log_run(winner_rows, path=REPO_ROOT / CSV_PATH)
    winner_ref = winner_ids[0] if winner_ids else ""

    for i, r in enumerate(results):
        if i == winner_idx:
            continue
        chash = config_hash(r["cfg"])
        rows = []
        for seq, m in r["metrics"].items():
            frames_label = _frames_label(seq, dict(TUNING_RUNS)[seq], data_root)
            rows.append({
                "arm": f"grid cand{i:02d}", "metric": "t_rel_pct", "value": m["t_rel_pct"],
                "baseline_run_id": winner_ref, "outcome": "dead-end",
                "notes": f"lost to cand{winner_idx:02d} (mean t_rel {r['mean_t_rel']:.4f}% "
                         f"vs winner's {winner['mean_t_rel']:.4f}%)"
                         + (f"; {a.note}" if a.note else ""),
                "config_hash": chash, "sequence": seq, "frames": frames_label,
            })
        rows.append({
            "arm": f"grid cand{i:02d}", "metric": "mean_t_rel_pct", "value": r["mean_t_rel"],
            "baseline_run_id": winner_ref, "outcome": "dead-end",
            "notes": "grid objective: mean t_rel over 03, 06 and 00[0:1500), run separately"
                     + (f"; {a.note}" if a.note else ""),
            "config_hash": chash, "sequence": "03+06+00", "frames": "tuning",
        })
        log_run(rows, path=REPO_ROOT / CSV_PATH)

    tuned = dict(winner["cfg"])
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(tuned, indent=2, sort_keys=True), encoding="utf-8")
    print(f"winner: cand{winner_idx:02d}  mean_t_rel={winner['mean_t_rel']:.4f}%  -> {a.out}")

    run_ladder(winner["cfg"], data_root, frozen_path=frozen_path, note=a.note)
    run_b1_all(winner["cfg"], data_root, frozen_path=frozen_path, note=a.note)
    return 0


if __name__ == "__main__":
    sys.exit(main())
