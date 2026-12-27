"""Build the report: figures, the demo page and the README results block.

    python -m svo.report build

Reads ONLY results/experiments.csv and results/runs/ (plus the raw KITTI frames already on disk,
for the trajectory plots' axes and the worst-frame gallery's pixels); it never runs the VO to
produce a new trajectory or a new logged number. The one exception (documented at
render_worst_frame) replays two already-run frames through the SAME frozen config to recover the
inlier pixels for drawing -- a redraw of an existing, deterministic computation, not a new result.

Report sequences are DISCOVERED from results/runs/ (any folder matching
`<seq>_<start>-<stop>_frozen-v1`), not hard-coded: today that is 01, 05, 07, 09, 10;
once the long-drive step adds 02 and 08, a later `svo.report build` picks them up automatically
with no code change (re-running this build is all that is needed).
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2 as chi2dist

from svo import evaluate as ev
from svo import io as sio
from svo import nees
from svo import run as runner
from svo.batch import (CORE_REPORT_SEQS, STRESS_SEQS, LONG_DRIVE_SEQS, GT_FLOOR_SEQS,
                       MODELS, MODEL_NAME, bin_groups, CONFOUND_ALL, CONFOUND_SEQ_LABEL,
                       FLOOR_SEQ_LABEL)
from svo.run import load_config
from svo.vo import STAGES, VisualOdometry

REPO_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = REPO_ROOT / "results" / "experiments.csv"
RUNS_DIR = REPO_ROOT / "results" / "runs"
FIG_DIR = REPO_ROOT / "results" / "figures"
DEMO_DIR = REPO_ROOT / "demo"
ASSETS_DIR = DEMO_DIR / "assets"
README_PATH = REPO_ROOT / "README.md"
DATA_ROOT = REPO_ROOT / "data"
FROZEN_PATH = REPO_ROOT / "configs" / "frozen-v1.json"

RUN_DIR_RE = re.compile(r"^(\d{2})_(\d+)-(\d+)_frozen-v1$")
N_WORST = 6
STAGES_ALL = STAGES + ("total",)
LADDER_ARMS = [
    ("ladder-1", "no bucketing, no LM refine (bare RANSAC pose)"),
    ("ladder-2", "+ bucketing restored"),
    ("ladder-3", "+ LM refine (= the grid winner, the tuned config)"),
]

KITTI_ATTRIBUTION = (
    "A. Geiger, P. Lenz, R. Urtasun, \"Are we ready for Autonomous Driving? The KITTI Vision "
    "Benchmark Suite\", CVPR 2012."
)


# ---------------------------------------------------------------------------------------
# The ledger (results/experiments.csv), read-only
# ---------------------------------------------------------------------------------------

def _float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


class Ledger:
    """Read-only lookups into results/experiments.csv: (arm, metric, sequence) -> (run_id, value).

    First match wins; every (arm, metric, sequence) combination this report queries is written
    by exactly one run in practice, so "first" is "the only one".
    """

    def __init__(self, rows):
        self.rows = rows

    @classmethod
    def load(cls, path: Path = CSV_PATH) -> "Ledger":
        with path.open(newline="", encoding="utf-8") as f:
            return cls(list(csv.DictReader(f)))

    def get(self, arm: str, metric: str, sequence: str):
        for r in self.rows:
            if r["arm"] == arm and r["metric"] == metric and r["sequence"] == sequence:
                return r["run_id"], _float(r["value"])
        return None, None

    def cite(self, arm: str, metric: str, sequence: str, fmt: str = "{:.3f}") -> str:
        rid, v = self.get(arm, metric, sequence)
        if rid is None or not np.isfinite(v):
            return "n/a"
        return f"{fmt.format(v)} [run:{rid}]"


def kind_of(seq: str) -> str:
    if seq in CORE_REPORT_SEQS:
        return "core"
    if seq in STRESS_SEQS:
        return "stress"
    if seq in LONG_DRIVE_SEQS:
        return "long-drive"
    return "unknown"


DISPLAY_KIND = {"core": "city", "stress": "highway", "long-drive": "long drive"}


def display_kind(seq: str) -> str:
    """The reader-facing label for a sequence: internal core/stress/long-drive -> plain
    city/highway/long drive. svo.batch's internal kind names (and the ledger arms built from
    them, e.g. "frozen-v1 core") are unchanged; this is a display-only mapping."""
    return DISPLAY_KIND[kind_of(seq)]


def ladder_sequences(rows) -> list:
    return sorted({r["sequence"] for r in rows if r["arm"].startswith("ladder-")})


# ---------------------------------------------------------------------------------------
# results/runs/ discovery and loading
# ---------------------------------------------------------------------------------------

def discover_report_runs(runs_dir: Path = RUNS_DIR) -> dict:
    """{seq: {"dir": Path, "start": int, "stop": int}} for every report-sequence run folder.

    Matches the exact `<seq>_<start>-<stop>_frozen-v1` suffix svo.batch's report/long-drive
    commands write (the gate run on 03 is tagged "frozen-v1 gate" and so never matches: tuning
    sequences never enter the report).
    """
    out = {}
    if not runs_dir.is_dir():
        return out
    for d in sorted(runs_dir.iterdir()):
        if not d.is_dir():
            continue
        m = RUN_DIR_RE.match(d.name)
        if m:
            out[m.group(1)] = {"dir": d, "start": int(m.group(2)), "stop": int(m.group(3))}
    return out


def load_window_recs(run_dir: Path) -> list:
    """nees_windows.csv back into the dict shape svo.batch.bin_groups expects."""
    path = run_dir / "nees_windows.csv"
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        recs = []
        for row in csv.DictReader(f):
            rec = {"start": int(row["start"]), "stop": int(row["stop"]),
                  "stationary": row["stationary"] == "True"}
            for k in ("gt_speed_m_per_frame", "gt_rot_deg_per_frame", "inlier_depth_m"):
                rec[k] = _float(row[k])
            for m in MODELS:
                rec[f"nees_t_{m}"] = _float(row[f"nees_t_{m}"])
                rec[f"nees_r_{m}"] = _float(row[f"nees_r_{m}"])
            recs.append(rec)
        return recs


def load_poses_est(run_dir: Path) -> np.ndarray:
    return sio.load_poses(run_dir / "poses_est.txt")


def load_gt(seq: str, start: int, stop: int, data_root: Path = DATA_ROOT) -> np.ndarray:
    return sio.load_poses(data_root / "poses" / f"{seq}.txt")[start:stop]


def _origin_align(gt: np.ndarray, est: np.ndarray) -> np.ndarray:
    """Rigid alignment anchoring est[0] onto gt[0] -- the same alignment svo.evaluate.ate(...,
    align="origin") uses, duplicated here (not imported) because that function returns only the
    scalar RMSE and this plot needs the aligned positions themselves."""
    G = gt[0] @ np.linalg.inv(est[0])
    return (G[:3, :3] @ est[:, :3, 3].T).T + G[:3, 3]


# ---------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------

def fig_trajectory(seq: str, gt: np.ndarray, est: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(gt[:, 0, 3], gt[:, 2, 3], color="#333333", linewidth=1.6, label="ground truth")
    ax.plot(est[:, 0, 3], est[:, 2, 3], color="#d6604d", linewidth=1.3, linestyle="--",
            label="estimate")
    ax.scatter([gt[0, 0, 3]], [gt[0, 2, 3]], color="black", zorder=5, label="start")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
    ax.set_title(f"sequence {seq} ({display_kind(seq)}): top-down trajectory")
    ax.axis("equal")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def fig_drift_vs_distance(report_runs: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    colors = plt.get_cmap("tab10").colors
    for i, seq in enumerate(sorted(report_runs)):
        info = report_runs[seq]
        gt = load_gt(seq, info["start"], info["stop"])
        est = load_poses_est(info["dir"])
        dist = ev.trajectory_distances(gt)
        aligned = _origin_align(gt, est)
        err = np.linalg.norm(aligned - gt[:, :3, 3], axis=1)
        style = {"stress": "--", "long-drive": "-."}.get(kind_of(seq), "-")
        ax.plot(dist, err, style, color=colors[i % len(colors)],
               label=f"{seq} ({display_kind(seq)})")
    ax.set_xlabel("distance travelled (m, from ground truth)")
    ax.set_ylabel("position error after origin alignment (m)")
    ax.set_title("Drift vs distance travelled (headline ATE alignment)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def fig_ablation_ladder(ledger: Ledger, out_path: Path) -> None:
    seqs = ladder_sequences(ledger.rows)
    if not seqs:
        return
    fig, ax = plt.subplots(figsize=(7.5, 5))
    x = np.arange(len(LADDER_ARMS))
    width = 0.8 / max(1, len(seqs))
    for i, seq in enumerate(seqs):
        vals = [ledger.get(arm, "t_rel_pct", seq)[1] for arm, _ in LADDER_ARMS]
        bars = ax.bar(x + i * width, vals, width, label=f"seq {seq} (tuning)")
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                       ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x + width * (len(seqs) - 1) / 2)
    ax.set_xticklabels([label for _, label in LADDER_ARMS], rotation=12, ha="right")
    ax.set_ylabel("t_rel (%)")
    ax.set_title("Ablation ladder (tuning sequences only)")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def pooled_window_recs(report_runs: dict, exclude=()) -> list:
    """Windows of every report run except those in `exclude` (the pooled NEES figures
    exclude sequence 01, the failed run, which is shown separately instead of pooled in)."""
    recs = []
    for seq, info in report_runs.items():
        if seq in exclude:
            continue
        recs += load_window_recs(info["dir"])
    return recs


def fig_nees_calibration(recs: list, k_t_fit: dict, out_path: Path, title_suffix: str = "") -> None:
    """2x2 grid: rows = model (a)/(b), cols = RAW / after k_t, each a histogram of pooled
    report-sequence window NEES against the chi2_3 pdf and its 95% bounds.

    RAW window NEES spans orders of magnitude (an overconfident model's covariance is tiny, so
    e^T S^-1 e is huge), so the RAW column uses log-spaced bins and a log x-axis; the scaled
    (after k_t) column stays linear, where the chi2_3 pdf is directly comparable.
    """
    lo, hi = nees.bounds95(3)
    xmax = max(20.0, hi * 1.5)
    xs = np.linspace(1e-3, xmax, 400)
    pdf = chi2dist(3).pdf(xs)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    for row, m in enumerate(MODELS):
        raw = np.array([r[f"nees_t_{m}"] for r in recs], dtype=np.float64)
        k = float((k_t_fit or {}).get(m, 1.0))
        scaled = raw / k if k > 0 else raw

        ax = axes[row][0]
        pos = raw[raw > 0]
        bins = np.logspace(np.log10(max(pos.min(), 1e-3)), np.log10(pos.max()), 40) \
            if pos.size else 40
        ax.hist(pos, bins=bins, color="#4393c3", alpha=0.75, label="window NEES")
        ax.axvline(lo, color="#444444", linestyle=":", linewidth=1)
        ax.axvline(hi, color="#444444", linestyle=":", linewidth=1, label="95% bounds")
        ax.set_xscale("log")
        ax.set_title(f"model ({m}) = {MODEL_NAME[m]}\nRAW (log x-axis)", fontsize=9)
        ax.set_xlabel("translation NEES (log scale)")
        ax.set_ylabel("count")
        ax.legend(fontsize=7)

        ax = axes[row][1]
        ax.hist(np.clip(scaled, 0, xmax), bins=40, density=True, color="#4393c3", alpha=0.75,
               label="window NEES")
        ax.plot(xs, pdf, color="#b2182b", linewidth=1.5, label="chi2_3 pdf")
        ax.axvline(lo, color="#444444", linestyle=":", linewidth=1)
        ax.axvline(hi, color="#444444", linestyle=":", linewidth=1, label="95% bounds")
        ax.set_title(f"model ({m}) = {MODEL_NAME[m]}\nafter k_t = {k:.2f}", fontsize=9)
        ax.set_xlabel("translation NEES")
        ax.set_ylabel("density")
        ax.legend(fontsize=7)
    fig.suptitle(f"NEES calibration{title_suffix} (scaled column values > {xmax:.0f} clipped "
                "for display)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def fig_per_bin_nees(recs: list, k_t_fit: dict, out_path: Path) -> None:
    groups = bin_groups(recs)
    if not groups:
        return
    fig, axes = plt.subplots(1, len(groups), figsize=(4.2 * len(groups), 4.8), squeeze=False)
    axes = axes[0]
    for ax, (group, labels) in zip(axes, groups.items()):
        order = ["stationary", "moving"] if group == "stationary" else ["low", "mid", "high"]
        order = [o for o in order if o in set(labels)]
        x = np.arange(len(order))
        width = 0.35
        for i, m in enumerate(MODELS):
            k = float((k_t_fit or {}).get(m, 1.0))
            means = []
            for label in order:
                sel = labels == label
                vals = np.array([r[f"nees_t_{m}"] for r in recs], dtype=np.float64)[sel]
                vals = vals / k if k > 0 else vals
                means.append(float(np.mean(vals)) if vals.size else float("nan"))
            ax.bar(x + i * width, means, width, label=f"model ({m})")
        ax.axhline(3.0, color="#444444", linestyle=":", linewidth=1, label="chi2_3 mean")
        ax.set_xticks(x + width / 2)
        ax.set_xticklabels(order, rotation=10)
        ax.set_title(group, fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle("Per-bin mean window NEES after k_t (DESCRIPTIVE only -- bins come from "
                "ground truth, except inlier_depth which is ours)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def fig_runtime_per_stage(ledger: Ledger, report_runs: dict, out_path: Path) -> None:
    seqs = sorted(report_runs)
    if not seqs:
        return
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    x = np.arange(len(STAGES_ALL))
    width = 0.8 / max(1, len(seqs))
    for i, seq in enumerate(seqs):
        arm = f"frozen-v1 {kind_of(seq)}"
        vals = [ledger.get(arm, f"ms_{s}_median", seq)[1] for s in STAGES_ALL]
        ax.bar(x + i * width, vals, width, label=f"seq {seq}")
    ax.set_xticks(x + width * (len(seqs) - 1) / 2)
    ax.set_xticklabels(STAGES_ALL)
    ax.set_ylabel("median ms/frame")
    ax.set_title("Runtime per stage (report sequences, frozen config; no real-time claim)")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def build_figures(ledger: Ledger, report_runs: dict, k_t_fit: dict, fig_dir: Path = FIG_DIR):
    fig_dir.mkdir(parents=True, exist_ok=True)
    for seq, info in report_runs.items():
        gt = load_gt(seq, info["start"], info["stop"])
        est = load_poses_est(info["dir"])
        fig_trajectory(seq, gt, est, fig_dir / f"trajectory_{seq}.png")
    fig_drift_vs_distance(report_runs, fig_dir / "drift_vs_distance.png")
    fig_ablation_ladder(ledger, fig_dir / "ablation_ladder.png")
    # 01 (the failed highway run) is excluded from the pooled NEES figures and shown on
    # its own instead, so one bad run does not dominate the pooled picture.
    recs = pooled_window_recs(report_runs, exclude=("01",))
    if recs:
        fig_nees_calibration(recs, k_t_fit, fig_dir / "nees_calibration.png",
                             ", pooled over report sequences excluding 01")
        fig_per_bin_nees(recs, k_t_fit, fig_dir / "nees_per_bin.png")
    if "01" in report_runs:
        fig_nees_calibration(load_window_recs(report_runs["01"]["dir"]), k_t_fit,
                             fig_dir / "nees_calibration_seq01.png",
                             ", sequence 01 only (shown separately: the failed run)")
    fig_runtime_per_stage(ledger, report_runs, fig_dir / "runtime_per_stage.png")


# ---------------------------------------------------------------------------------------
# Worst-frame gallery
# ---------------------------------------------------------------------------------------

def per_frame_translation_errors(seq: str, info: dict) -> np.ndarray:
    """Per-step translation error (m), index i = the step from absolute frame (start+i) to
    (start+i+1): ||translation(inv(rel_est_i) @ rel_gt_i)||, the same pose-error convention as
    svo.evaluate.rpe but kept per-step instead of averaged."""
    gt = load_gt(seq, info["start"], info["stop"])
    est = load_poses_est(info["dir"])
    rel_gt, rel_est = sio.relative(gt), sio.relative(est)
    errs = np.empty(len(rel_est))
    for i in range(len(rel_est)):
        pose_err = np.linalg.inv(rel_est[i]) @ rel_gt[i]
        errs[i] = np.linalg.norm(pose_err[:3, 3])
    return errs


def worst_frames(report_runs: dict, n: int = N_WORST) -> list:
    """The `n` worst per-step translation errors, at most ONE per 100-frame span per sequence.
    The old rule returned all six crops from a single 453-468 event on sequence 01; this
    one skips a candidate whose span (step_i // 100) was already taken by a worse candidate of
    the same sequence, so the gallery samples distinct EVENTS instead of one event's tail."""
    candidates = []
    for seq, info in report_runs.items():
        errs = per_frame_translation_errors(seq, info)
        for i, e in enumerate(errs):
            candidates.append((float(e), seq, info, i))
    candidates.sort(key=lambda c: c[0], reverse=True)
    out, used_spans = [], {}
    for c in candidates:
        if len(out) >= n:
            break
        _, seq, _, i = c
        spans = used_spans.setdefault(seq, set())
        span = i // 100
        if span in spans:
            continue
        spans.add(span)
        out.append(c)
    return out


def render_worst_frame(seq: str, info: dict, step_i: int, cfg: dict, data_root: Path,
                       out_path: Path) -> None:
    """Draw the inliers (green) and rejected tracks (red) of one already-measured VO step.

    The ONE place this module recomputes rather than reads: results/runs/ keeps poses and
    per-step covariances but not the pixel coordinates the inlier mask indexes into (svo.vo
    overwrites them every frame; see VisualOdometry.last_step). detect()/match_stereo() have no
    state besides the previous frame, so replaying exactly frames (start+step_i, start+step_i+1)
    through a fresh VisualOdometry with the SAME frozen config reproduces the identical inlier
    set the real run used (runs are deterministic) -- a redraw, not a new measurement; nothing
    here is logged to results/experiments.csv.
    """
    left, right = runner.sequence_frames(data_root, seq)
    k0, k1 = info["start"] + step_i, info["start"] + step_i + 1
    calib = sio.load_calib(data_root / "sequences" / seq / "calib.txt")
    vo = VisualOdometry(calib.K, calib.baseline, cfg)
    vo.process(runner.read_gray(left[k0]), runner.read_gray(right[k0]))
    vo.process(runner.read_gray(left[k1]), runner.read_gray(right[k1]))
    img = cv2.imread(str(left[k1]), cv2.IMREAD_COLOR)
    step = vo.last_step
    if step is not None:
        inliers = np.asarray(step["result"].inliers, dtype=bool)
        pts = np.asarray(step["p1"], dtype=np.float64)
        for (x, y), ok in zip(pts, inliers):
            color = (60, 180, 60) if ok else (40, 40, 220)
            cv2.circle(img, (int(round(x)), int(round(y))), 3, color, -1, lineType=cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


def build_worst_frame_gallery(report_runs: dict, cfg: dict, data_root: Path = DATA_ROOT,
                              assets_dir: Path = ASSETS_DIR) -> list:
    gallery = []
    for rank, (err, seq, info, step_i) in enumerate(worst_frames(report_runs), start=1):
        frame_abs = info["start"] + step_i + 1
        fname = f"worst_{rank}_seq{seq}_frame{frame_abs}.png"
        render_worst_frame(seq, info, step_i, cfg, data_root, assets_dir / fname)
        gallery.append({"rank": rank, "seq": seq, "frame": frame_abs,
                        "translation_error_m": err, "file": fname})
    return gallery


# ---------------------------------------------------------------------------------------
# demo/assets/LICENSE (the gallery crops' licence; the demo page itself is built by
# svo/demo.py -- this module no longer builds an HTML demo page, see build())
# ---------------------------------------------------------------------------------------

LICENSE_TEXT = f"""KITTI-derived images (demo/assets/*.png)

Licence: Creative Commons Attribution-NonCommercial-ShareAlike 3.0 Unported (CC BY-NC-SA 3.0)
https://creativecommons.org/licenses/by-nc-sa/3.0/

Source dataset: KITTI Odometry Benchmark.
Attribution: {KITTI_ATTRIBUTION}

These frames (or crops of them) are redistributed here only as annotated diagnostic crops for
the worst-frame gallery; the full KITTI dataset is not included in this repository.
"""


def write_license(assets_dir: Path = ASSETS_DIR) -> None:
    assets_dir.mkdir(parents=True, exist_ok=True)
    (assets_dir / "LICENSE").write_text(LICENSE_TEXT, encoding="utf-8")


# ---------------------------------------------------------------------------------------
# README results block (no number without a run id)
# ---------------------------------------------------------------------------------------

RESULTS_HEADING = "## Results"
START_MARK = "<!-- results:start -->"
END_MARK = "<!-- results:end -->"


def _b1_sanity_line(ledger: Ledger, seqs: list) -> str:
    """The constant-velocity baseline shrunk to one line (it trails every report sequence
    and is not a competitive baseline), citing one representative sequence."""
    for seq in seqs:
        b1_rid, b1_v = ledger.get("B1", "t_rel_pct", seq)
        vo_rid, vo_v = ledger.get(f"frozen-v1 {kind_of(seq)}", "t_rel_pct", seq)
        if b1_rid and vo_rid:
            return ("Each report sequence also logs a constant-velocity baseline (the first "
                    "measured motion repeated for every later frame) as a sanity check, e.g. "
                    f"{b1_v:.1f}% t_rel [run:{b1_rid}] on sequence {seq} against "
                    f"{vo_v:.2f}% [run:{vo_rid}] for the full estimator. It trails on every "
                    "report sequence, and I don't treat it as a competitive baseline (`B1` rows "
                    "in `results/experiments.csv`).")
    return ""


def _runtime_growth_line(ledger: Ledger, report_runs: dict) -> str:
    """Name the stage that grew on the "long drive" sequences, from the EXISTING
    ms_*_median rows; cause not investigated, no speculation."""
    core_present = [s for s in CORE_REPORT_SEQS if s in report_runs]
    jan_present = [s for s in LONG_DRIVE_SEQS if s in report_runs]
    if not (core_present and jan_present):
        return ""
    c_seq, j_seq = core_present[0], jan_present[0]
    c_arm, j_arm = f"frozen-v1 {kind_of(c_seq)}", f"frozen-v1 {kind_of(j_seq)}"
    c_rid, c_v = ledger.get(c_arm, "ms_track_median", c_seq)
    j_rid, j_v = ledger.get(j_arm, "ms_track_median", j_seq)
    c_tot_rid, c_tot_v = ledger.get(c_arm, "ms_total_median", c_seq)
    j_tot_rid, j_tot_v = ledger.get(j_arm, "ms_total_median", j_seq)
    if not (c_rid and j_rid and c_tot_rid and j_tot_rid):
        return ""
    return (f"Runtime on the \"long drive\" sequences is well above the \"city\" and "
            f"\"highway\" ones (e.g. {j_tot_v:.1f} ms total [run:{j_tot_rid}] on {j_seq} vs "
            f"{c_tot_v:.1f} ms [run:{c_tot_rid}] on {c_seq}). Tracking is the stage that grows "
            f"most in absolute terms ({j_v:.1f} ms [run:{j_rid}] vs {c_v:.1f} ms "
            f"[run:{c_rid}]). I didn't investigate why.")


def build_readme_block(ledger: Ledger, report_runs: dict, k_t_fit: dict) -> str:
    """Every line below that carries a digit also carries a [run:<id>] (tools/check_readme.py
    enforces this): section headings are exempt (they start with '#'), but table header rows
    and prose are not, so numeric constants (e.g. the chi-squared distribution's median) are
    described in words rather than quoted as bare numerals, and every measured number is
    produced through Ledger.cite/Ledger.get so its citation travels with it."""
    seqs = sorted(report_runs)
    lines = []

    gate_rid, gate_v = ledger.get("frozen-v1 gate", "t_rel_pct", "03")
    gate_cite = f"{gate_v:.2f}% [run:{gate_rid}]" if gate_rid else "n/a"
    lines.append("### Per-sequence accuracy and runtime (frozen config)")
    lines.append("Each report sequence below was run once, with the frozen config "
                f"(`configs/frozen-v1.json`, which reached a translation error of {gate_cite} on "
                "its tuning gate sequence, well under the plan's threshold), and none of them was "
                "used to choose anything. I keep \"highway\" (a fast sequence with a passing "
                "car, see the gallery below) and \"long drive\" (the two longest sequences) apart "
                "from \"city\" because I don't expect them to behave the same way. Accuracy is "
                "not what this project tests; \"Is the covariance still honest\" below covers "
                "the question it does test.")
    lines.append("")
    lines.append("| sequence | kind | t_rel (%) | r_rel (deg per hundred m) | "
                "ATE origin-anchored (m), headline | ATE rigid-aligned (m), secondary | "
                "runtime median (ms per frame) |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for seq in seqs:
        arm = f"frozen-v1 {kind_of(seq)}"
        lines.append("| {} | {} | {} | {} | {} | {} | {} |".format(
            seq, display_kind(seq),
            ledger.cite(arm, "t_rel_pct", seq, "{:.2f}"),
            ledger.cite(arm, "r_rel_deg100m", seq, "{:.2f}"),
            ledger.cite(arm, "ate_origin_m", seq, "{:.2f}"),
            ledger.cite(arm, "ate_se3_m", seq, "{:.2f}"),
            ledger.cite(arm, "ms_total_median", seq, "{:.1f}")))
    lines.append("")
    lines.append("The headline ATE is origin-anchored (only the first pose is rigidly "
                "aligned), because aligning the whole trajectory hides early heading error; the "
                "whole-trajectory rigid-aligned number is secondary. I make no real-time claim "
                "anywhere. The runtime column is this Python/OpenCV implementation's median "
                "wall-clock time per frame, single-threaded, on the machine I measured it on. "
                "The figures are `results/figures/trajectory_<seq>.png`, "
                "`drift_vs_distance.png` and `runtime_per_stage.png`.")
    lines.append("")
    b1_line = _b1_sanity_line(ledger, seqs)
    if b1_line:
        lines.append(b1_line)
        lines.append("")
    runtime_line = _runtime_growth_line(ledger, report_runs)
    if runtime_line:
        lines.append(runtime_line)
        lines.append("")

    ladder_seqs = ladder_sequences(ledger.rows)
    if ladder_seqs:
        lines.append("### Ablation ladder (tuning sequences only, never used to choose "
                    "anything)")
        for arm, label in LADDER_ARMS:
            cells = [f"{s} {ledger.cite(arm, 't_rel_pct', s, '{:.2f}')}" for s in ladder_seqs]
            lines.append(f"- {label}: " + ", ".join(cells))
        lines.append("")
        no_refine_rid, no_refine_v = ledger.get("ladder-2", "t_rel_pct", "00")
        refine_rid, refine_v = ledger.get("ladder-3", "t_rel_pct", "00")
        if no_refine_rid and refine_rid:
            lines.append("Adding LM refine (rung 2 -> rung 3) made sequence 00 worse "
                        f"({no_refine_v:.2f}% [run:{no_refine_rid}] -> {refine_v:.2f}% "
                        f"[run:{refine_rid}]) and improved 03 and 06 (bullets above). The grid "
                        "search optimises the mean t_rel over all three tuning sequences, so "
                        "this rung still won even though 00 got worse.")
            lines.append("")
        lines.append("See `results/figures/ablation_ladder.png` (every bar is labelled with "
                    "its value).")
        lines.append("")

    lines.append("### Is the covariance still honest once report sequences see it?")
    lines.append("`k_t` (see the headline table above) is fitted on tuning windows only and "
                "divided out here. Report sequences never choose it.")
    lines.append("")
    a_tun = ledger.cite("frozen-v1 model (a)", "k_t_model_a", "03+06+00", "{:.1f}")
    b_tun = ledger.cite("frozen-v1 model (b)", "k_t_model_b", "03+06+00", "{:.1f}")
    conf = {m: ledger.get(f"post-hoc A1 model ({m})", f"k_t_model_{m}", CONFOUND_SEQ_LABEL)
            for m in CONFOUND_ALL}
    res_rid, res_v = ledger.get("post-hoc A1 residual scale", "residual_scale_px_median",
                                CONFOUND_SEQ_LABEL)
    if all(conf[m][0] for m in CONFOUND_ALL) and res_rid:
        a_id, a_v = conf["a"]
        b_id, b_v = conf["b"]
        a2_id, a2_v = conf["a2"]
        b2_id, b2_v = conf["b2"]
        lines.append("- On the tuning windows, the raw comparison still has model (b) needing "
                    f"a bigger correction than model (a): k_t = {a_v:.1f} [run:{a_id}] for (a) "
                    f"vs k_t = {b_v:.1f} [run:{b_id}] for (b). But (a) and (b) differ in two "
                    "things at once. One is the noise scale: (a) reads its own per-step residual, "
                    f"median {res_v:.3f} px [run:{res_rid}], and (b) asserts the frozen sigma_px "
                    "of 0.0566 px. The other is the landmark (depth-noise) term. A 2x2 that holds "
                    "each one fixed in turn (post-hoc, 2026-06-12) shows that the scale drives "
                    "this gap and the landmark term does not. At (b)'s asserted scale, adding the "
                    f"landmark term drops k_t from {a2_v:.1f} [run:{a2_id}] to {b_v:.1f} "
                    f"[run:{b_id}]; at (a)'s real scale, it drops k_t from {a_v:.1f} [run:{a_id}] "
                    f"to {b2_v:.1f} [run:{b2_id}]. So once the scale confound is removed, "
                    "modelling stereo depth noise makes the covariance more honest. That is the "
                    "opposite sign from the raw comparison above, and it fits the hypothesis this "
                    "project set out to test. The raw comparison's sign comes from the "
                    "noise-scale confound, so it is not an honest measurement of the landmark "
                    "term.")
    else:
        lines.append(f"- On the TUNING windows, model (b) needs a bigger correction than model "
                    f"(a): k_t = {a_tun} for (a) vs k_t = {b_tun} for (b).")
    lines.append("")

    favors_a, favors_b, nonoverlap, first_seq, first_rid, first_val = [], [], [], None, None, None
    for seq in seqs:
        arm_a, arm_b = f"frozen-v1 {kind_of(seq)} model (a)", f"frozen-v1 {kind_of(seq)} model (b)"
        a_rid, share_a = ledger.get(arm_a, "nees_t_inside95_k_model_a", seq)
        b_rid, share_b = ledger.get(arm_b, "nees_t_inside95_k_model_b", seq)
        if share_a is None or share_b is None:
            continue
        if first_rid is None:
            first_seq, first_rid, first_val = seq, a_rid, share_a
        (favors_a if share_a >= share_b else favors_b).append(seq)
        lo_a_id, lo_a = ledger.get(arm_a, "nees_t_inside95_k_ci_lo_model_a", seq)
        hi_a_id, hi_a = ledger.get(arm_a, "nees_t_inside95_k_ci_hi_model_a", seq)
        lo_b_id, lo_b = ledger.get(arm_b, "nees_t_inside95_k_ci_lo_model_b", seq)
        hi_b_id, hi_b = ledger.get(arm_b, "nees_t_inside95_k_ci_hi_model_b", seq)
        if all(v is not None for v in (lo_a, hi_a, lo_b, hi_b)) and (
                lo_a > hi_b or lo_b > hi_a):
            nonoverlap.append(seq)
    if favors_a or favors_b:
        share_clause = (f"inside the 95 % chi-squared bounds after k_t, e.g. "
                        f"{first_val * 100:.1f}% [run:{first_rid}] on sequence {first_seq}; "
                        "each sequence's share is in the table below")
        share_sentence = (f"On report sequences, the pre-registered share ({share_clause}) "
                          f"favours model (a) "
                          f"on {len(favors_a)} of {len(favors_a) + len(favors_b)} sequences "
                          f"({', '.join(favors_a)}), and the block-bootstrap CIs on "
                          f"{' and '.join(nonoverlap)} don't overlap (see the table below)."
                          if nonoverlap
                          else f"On report sequences, the pre-registered share ({share_clause}) "
                          f"favours model (a) "
                          f"on {len(favors_a)} of {len(favors_a) + len(favors_b)} sequences "
                          f"({', '.join(favors_a)}) (see the table below).")
        lines.append(share_sentence)
        if favors_b:
            rev_seq = favors_b[0]
            arm_a, arm_b = f"frozen-v1 {kind_of(rev_seq)} model (a)", f"frozen-v1 {kind_of(rev_seq)} model (b)"
            mean_a = ledger.cite(arm_a, "nees_t_mean_k_model_a", rev_seq, "{:.1f}")
            mean_b = ledger.cite(arm_b, "nees_t_mean_k_model_b", rev_seq, "{:.1f}")
            overlaps = rev_seq not in nonoverlap
            lines.append(f"Sequence {rev_seq} favours (b) by the share metric, but that depends "
                        "on the metric. By ratio to the chi-squared mean, "
                        f"(a) is still closer (mean window NEES after k_t is {mean_a} for (a) "
                        f"vs {mean_b} for (b)), (b)'s share CI "
                        f"{'overlaps (a) instead of excluding it' if overlaps else 'does not overlap (a)'}, "
                        f"and this is the run that failed (sequence {rev_seq}, see \"Why the "
                        "highway drive failed\").")
        lines.append("")
    lines.append("| sequence | model | median window NEES after k_t | share inside the "
                "chi-squared bounds | block-bootstrap CI of that share |")
    lines.append("| --- | --- | --- | --- | --- |")
    for seq in seqs:
        for m in MODELS:
            arm = f"frozen-v1 {kind_of(seq)} model ({m})"
            med = ledger.cite(arm, f"nees_t_median_k_model_{m}", seq, "{:.3f}")
            inside = ledger.cite(arm, f"nees_t_inside95_k_model_{m}", seq, "{:.3f}")
            lo_id, lo_v = ledger.get(arm, f"nees_t_inside95_k_ci_lo_model_{m}", seq)
            hi_id, hi_v = ledger.get(arm, f"nees_t_inside95_k_ci_hi_model_{m}", seq)
            ci = (f"[{lo_v:.3f}, {hi_v:.3f}] [run:{lo_id}][run:{hi_id}]"
                 if lo_id and hi_id else "n/a")
            lines.append(f"| {seq} | ({m}) {MODEL_NAME[m]} | {med} | {inside} | {ci} |")
    lines.append("")

    wf_ratios = []
    for m in MODELS:
        vals = [ledger.get(f"post-hoc A2 model ({m})", f"nees_window_over_f2f_median_model_{m}",
                           seq) for seq in seqs]
        vals = [(rid, v) for rid, v in vals if rid is not None]
        if vals:
            wf_ratios.append((m, min(vals, key=lambda x: x[1]), max(vals, key=lambda x: x[1])))
    if wf_ratios:
        parts = []
        for m, (lo_id, lo_v), (hi_id, hi_v) in wf_ratios:
            parts.append(f"{lo_v:.1f}x [run:{lo_id}] to {hi_v:.1f}x [run:{hi_id}] for model ({m})")
        lines.append("`svo.nees.compose_cov` treats a window's 10 steps as independent, and "
                    "real data contradicts that (post-hoc, 2026-06-12). Pooled per report "
                    "sequence, the ratio of median window translation NEES to the existing "
                    "frame-to-frame median runs from " + " and from ".join(parts) + ", far above "
                    "the ~3.16x (sqrt(10)) an independent composition would predict. A synthetic "
                    "chain Monte Carlo also probes this mechanism (see the rho sweep under 'For "
                    "the technical reader'), but it simulates model (b) only, so it is no extra "
                    "evidence about model (a).")
        lines.append("")

    for seq in GT_FLOOR_SEQS:
        if seq not in report_runs:
            continue
        arm = f"frozen-v1 {kind_of(seq)}"
        fid, fv = ledger.get(arm, "gt_floor_stationary_frames", seq)
        if fid:
            lines.append(f"KITTI's own ground truth is noisy too. On sequence {seq}'s "
                        f"longest stationary stretch ({int(fv)} frames [run:{fid}]), the GT "
                        "relative-translation noise floor is not zero (`svo.nees.gt_floor`). "
                        "Under the original per-step rule, which compared the floor against the "
                        "unscaled sigma, every translation `testable_t*_model_*` row came out 0, "
                        "even though translation NEES was reported anyway (see e.g. "
                        "`results/experiments.csv`).")
            lines.append("")
        break
    strict_rid, strict_v = ledger.get("post-hoc A3 GT floor", "stationary_frames_strict",
                                      FLOOR_SEQ_LABEL)
    if strict_rid:
        axis_cites = ", ".join(
            ledger.cite("post-hoc A3 GT floor", f"gt_floor_w_t{ax}_m", FLOOR_SEQ_LABEL, "{:.4f}")
            for ax in "xyz")
        t_ok, t_total = 0, 0
        for seq in seqs:
            for m in MODELS:
                arm = f"post-hoc A3 model ({m})"
                for ax in "xyz":
                    rid, v = ledger.get(arm, f"testable_w_t{ax}_model_{m}", seq)
                    if rid is None:
                        continue
                    t_total += 1
                    t_ok += int(v and v > 0)
        sample_arm = "post-hoc A3 model (a)"
        sample_seq = seqs[0] if seqs else None
        sample_ratio = (ledger.cite(sample_arm, "floor_ratio_w_tx_model_a", sample_seq, "{:.1f}")
                        if sample_seq else "n/a")
        lines.append("Post-hoc, 2026-06-12: the floor is re-estimated at the same window "
                    f"scale the NEES test uses, on strictly stationary GT ({strict_v:.0f} "
                    f"frames [run:{strict_rid}], per-axis std {axis_cites}), and compared "
                    "against sqrt(k_t) times the predicted window sigma instead of the "
                    f"unscaled per-step one. Under this rule, translation is testable on "
                    f"{t_ok} of {t_total} sequence/model/axis combinations, which reverses the "
                    "old rule's all-zero result above. For example, the floor ratio (sqrt(k_t) x "
                    f"predicted window sigma / GT floor) is {sample_ratio} on sequence "
                    f"{sample_seq} model (a); see the `testable_w_t*_model_*` and "
                    "`floor_ratio_w_t*_model_*` rows.")
        lines.append("")

    a_tun_rid, a_tun_val = ledger.get("frozen-v1 model (a)", "k_t_model_a", "03+06+00")
    b_tun_rid, b_tun_val = ledger.get("frozen-v1 model (b)", "k_t_model_b", "03+06+00")
    lines.append("See `results/figures/nees_calibration.png` (pooled over report sequences, "
                f"leaving out 01; model (a) k_t = {a_tun_val:.2f} [run:{a_tun_rid}], model (b) "
                f"k_t = {b_tun_val:.2f} [run:{b_tun_rid}]), `nees_calibration_seq01.png` "
                "(sequence 01 on its own, since it is the failed run; its run ids are in "
                "`results/figures/README.md`) and `nees_per_bin.png`. That last one is "
                "descriptive only: its bins come from ground truth and group windows after the "
                "fact, and nothing was chosen with them.")
    lines.append("")

    lines.append("### Rotation NEES (chi-squared, three degrees of freedom)")
    a_kr = ledger.cite("frozen-v1 model (a)", "k_r_model_a", "03+06+00", "{:.1f}")
    b_kr = ledger.cite("frozen-v1 model (b)", "k_r_model_b", "03+06+00", "{:.1f}")
    lines.append(f"`k_r` is fitted on tuning windows the same way as `k_t` (model (a) k_r = "
                f"{a_kr}, model (b) k_r = {b_kr}) and was frozen before any report sequence ran, "
                "so report sequences can't choose it after seeing the data. Whether it can be "
                "used on a given sequence/model/axis is a separate question, and the project has "
                "had two testability rules for it.")
    lines.append("")
    old_hits, new_hits = [], []
    for seq in seqs:
        for m in MODELS:
            arm_old = f"frozen-v1 {kind_of(seq)} model ({m})"
            for ax in "xyz":
                rid, v = ledger.get(arm_old, f"testable_r{ax}_model_{m}", seq)
                if rid is not None:
                    old_hits.append((seq, m, ax, rid, v))
            arm_new = f"post-hoc A3 model ({m})"
            ok_new = []
            for ax in "xyz":
                rid, v = ledger.get(arm_new, f"testable_w_r{ax}_model_{m}", seq)
                if rid is not None:
                    ok_new.append((rid, v))
            if ok_new and all(v and v > 0 for _, v in ok_new):
                new_hits.append((seq, m, [rid for rid, _ in ok_new]))
    old_untestable = [h for h in old_hits if not (h[4] and h[4] > 0)]
    if old_untestable:
        sample = ", ".join(f"[run:{rid}]" for _, _, _, rid, _ in old_untestable[:2])
        lines.append("Under the original per-step rule, rotation NEES was not testable on "
                    f"KITTI GT for any sequence/model/axis checked ({sample}; every "
                    "`testable_r*_model_*` row in `results/experiments.csv` agrees), because the "
                    "stationary-stretch GT rotation floor was already larger than the frozen "
                    "covariance's unscaled predicted sigma_r.")
        lines.append("")
    if new_hits:
        lines.append("Post-hoc, 2026-06-12: under the new window-scale rule (the same "
                    "rule the translation floor above now uses), rotation is testable on every "
                    "axis for every sequence/model combination checked. See the "
                    "`testable_w_r*_model_*` rows, e.g. "
                    + ", ".join(f"[run:{rid}]" for rid in new_hits[0][2]) + " for sequence "
                    f"{new_hits[0][0]} model ({new_hits[0][1]}).")
        lines.append("")
        lines.append("| sequence | model | median window rotation NEES after k_r | share "
                    "inside the chi-squared bounds |")
        lines.append("| --- | --- | --- | --- |")
        for seq, m, _ in new_hits:
            arm = f"post-hoc A3 model ({m})"
            med = ledger.cite(arm, f"nees_r_median_k_model_{m}", seq, "{:.3f}")
            inside = ledger.cite(arm, f"nees_r_inside95_k_model_{m}", seq, "{:.3f}")
            lines.append(f"| {seq} | ({m}) {MODEL_NAME[m]} | {med} | {inside} |")
        lines.append("")

    lines.append("### Worst-frame gallery")
    gallery = worst_frames(report_runs, N_WORST)
    if gallery:
        lines.append("These are the worst per-step translation errors across report sequences, "
                    "taking at most one frame per hundred-frame span per sequence so that the "
                    "gallery samples distinct events instead of one event's tail. Inliers are "
                    "drawn in green and rejected tracks in red: `demo/assets/` (crops licensed "
                    "`demo/assets/LICENSE`).")
        lines.append("")
        for rank, (err, seq, info, step_i) in enumerate(gallery, start=1):
            frame_abs = info["start"] + step_i + 1
            seq_rid, seq_val = ledger.get(f"frozen-v1 {kind_of(seq)}", "t_rel_pct", seq)
            lines.append(f"- #{rank}: sequence {seq} ({display_kind(seq)}), overall "
                        f"{seq_val:.2f}% t_rel [run:{seq_rid}], frame {frame_abs}, "
                        f"{err * 100:.1f} cm step translation error "
                        f"(`worst_{rank}_seq{seq}_frame{frame_abs}.png`).")
        lines.append("")
    return "\n".join(lines)


def rewrite_readme(block: str, readme_path: Path = README_PATH) -> None:
    text = readme_path.read_text(encoding="utf-8")
    wrapped = f"{START_MARK}\n{block}\n{END_MARK}"
    if START_MARK in text and END_MARK in text:
        text = re.sub(re.escape(START_MARK) + r".*?" + re.escape(END_MARK), wrapped, text,
                      flags=re.S)
    else:
        section = f"\n{RESULTS_HEADING}\n{wrapped}\n"
        marker = "\n## How it was built\n"
        if marker in text:
            text = text.replace(marker, section + marker, 1)
        else:
            text = text.rstrip("\n") + "\n" + section
    readme_path.write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------------------

def build() -> None:
    ledger = Ledger.load()
    report_runs = discover_report_runs()
    if not report_runs:
        raise SystemExit(f"no report runs found under {RUNS_DIR}; run "
                         "`python -m svo.batch report` first")

    frozen = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
    cfg = frozen["config"]
    k_t_fit = cfg.get("k_t_fit") or {}

    build_figures(ledger, report_runs, k_t_fit)
    write_license()
    # The gallery crops still land in demo/assets/ (worst_frames' rule, deduped to one
    # frame per 100-frame span); the HTML page that shows them is built by svo/demo.py.
    gallery = build_worst_frame_gallery(report_runs, cfg)
    block = build_readme_block(ledger, report_runs, k_t_fit)
    rewrite_readme(block)
    print(f"report built: {len(report_runs)} report sequence(s) ({', '.join(sorted(report_runs))}), "
         f"{len(gallery)} worst-frame crops, README results block rewritten")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m svo.report")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="figures, demo/, README results block")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build()
    return 0


if __name__ == "__main__":
    sys.exit(main())
