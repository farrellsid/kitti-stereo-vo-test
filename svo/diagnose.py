"""Post-hoc analyses (2026-06-12): A2 (bias decomposition + tuning scale correction), A5
(bootstrap CI on t_rel), A7 (NEES shape vs chi2_3), the A8 disparity-residual disclosure and
A4 (seq 01 failure diagnosis). Tests for the pure functions: tests/acceptance/test_diagnose.py
(A2/A5/A7) and tests/acceptance/test_seq01.py (A4).

Pure functions (used by the subcommands below, and directly testable on synthetic data):
    step_length_ratio(rel_est, rel_gt, min_gt_step_m=0.05) -> float
    step_error_decomposition(rel_est, rel_gt) -> (mean (3,), resid_std (3,))
    ks_chi2(values, dof=3) -> (stat, p)
    scale_corrected(rel, c) -> (N,4,4), translations only, divided by c
    bootstrap_t_rel_ci(gt, est, block=20, B=2000, seed=20261224) -> (lo, hi) in percent
    ego_inconsistent_share(X_t, p1, T_gt, K, thresh_px) -> float
    bucket_occupancy(pts, w, h, grid=(6, 16)) -> int

Subcommands reading saved run folders -- results/runs/<seq>_<start>-<stop>_<tag> -- plus ground
truth only (none of these runs the VO):

    python -m svo.diagnose bias     # A2: pooled tuning step-length ratio, per-step error
                                    # decomposition, window/f2f NEES ratio, k_t refit after
                                    # scale correction (tuning-fitted, applied to report only)
    python -m svo.diagnose shape    # A7: KS stat/p vs chi2_3 after the frozen k_t, + QQ figure
    python -m svo.diagnose ci       # A5: moving-block bootstrap CI on t_rel (block 20 + 40)
    python -m svo.diagnose sigmad   # A8: disparity-residual median/q90 disclosure, SKIPPED if
                                    # the ledger already holds it (svo.noise's own freeze rows)
    python -m svo.diagnose all      # bias, shape, ci, sigmad, in that order

The scale correction `c` (A2) is fitted on the tuning run folders ONLY and then applied to
report sequences; never the reverse (the project's tuning-data-only rule). A8 is disclose-only
(a refit would change the frozen config): this module never measures sigma_d itself, it only checks whether
the measurement already has a ledger row.

A separate subcommand DOES run the VO, because the one thing report run folders never kept is
the pixel coordinates a step's inliers indexed into (svo.vo overwrites them every frame):

    python -m svo.diagnose seq01    # A4: replays 01 frames [438, 478) -- the
                                    # worst_1_seq01_frame461.png window -- through a fresh
                                    # VisualOdometry with the FROZEN config (deterministic, the
                                    # same technique svo.report.render_worst_frame uses for one
                                    # step); diagnosis only, no mitigation (01 is a report
                                    # sequence)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import chi2, kstest

from svo import cov
from svo import evaluate as ev
from svo import io as sio
from svo import nees as nees_mod
from svo import run as runner
from svo.batch import (CONFOUND_FRAMES_LABEL, CONFOUND_SEQ_LABEL, MODELS,
                       discover_report_run_dirs, load_nees_windows_csv, load_step_cov)
from svo.experiments import CSV_PATH, log_run
from svo.freeze import config_hash
from svo.tune import TUNING_RUNS
from svo.vo import VisualOdometry

REPO_ROOT = Path(__file__).resolve().parents[1]
FROZEN_PATH = Path("configs/frozen-v1.json")
REPORT_OUT = Path("results/runs")
REPORT_TAG = "frozen-v1"
TUNING_TAG = "posthoc-tuning"

CI_BLOCK = 20
CI_BLOCK_SENSITIVITY = 40
CI_B = 2000
CI_SEED = 20261224

# --- A4 (seq01), see module docstring addendum below ---------------------------------------
SEQ01_SEQ = "01"
SEQ01_START, SEQ01_STOP = 438, 478
SEQ01_THRESH_FRAC = 0.0025         # x image width, about 3 px
SEQ01_BUCKET_GRID = (6, 16)        # matches the frozen detector's bucket_grid
SEQ01_SCRATCH = Path("data/seq01_diagnosis")   # inside the gitignored data/ cache
SEQ01_JSON = Path("results/seq01_diagnosis.json")
SEQ01_FIG = Path("results/figures/seq01_diagnosis.png")


# ---------------------------------------------------------------------------------------
# Pure functions
# ---------------------------------------------------------------------------------------

def _pose_error_batch(T_ref, T) -> np.ndarray:
    """Vectorised svo.cov.pose_error over a batch. -> (N, 6) [rotvec, translation]."""
    T_ref = np.asarray(T_ref, dtype=np.float64).reshape(-1, 4, 4)
    T = np.asarray(T, dtype=np.float64).reshape(-1, 4, 4)
    D = np.linalg.inv(T_ref) @ T
    rotvec = Rotation.from_matrix(D[:, :3, :3]).as_rotvec()
    return np.concatenate([rotvec, D[:, :3, 3]], axis=1)


def step_length_ratio(rel_est, rel_gt, min_gt_step_m: float = 0.05) -> float:
    """Pooled estimated/GT step-length ratio over moving steps (GT step >= min_gt_step_m).

    Pooled as sum(len_est) / sum(len_gt), not a mean of per-step ratios: this is the single
    multiplicative scale `c` that scale_corrected would need to undo, weighting each step by
    its own length rather than treating a 0.06 m step and a 1.5 m step equally.
    """
    rel_est = np.asarray(rel_est, dtype=np.float64).reshape(-1, 4, 4)
    rel_gt = np.asarray(rel_gt, dtype=np.float64).reshape(-1, 4, 4)
    len_gt = np.linalg.norm(rel_gt[:, :3, 3], axis=1)
    len_est = np.linalg.norm(rel_est[:, :3, 3], axis=1)
    moving = len_gt >= float(min_gt_step_m)
    if not moving.any():
        return float("nan")
    return float(len_est[moving].sum() / len_gt[moving].sum())


def step_error_decomposition(rel_est, rel_gt):
    """Per-step translation error e_i = pose_error(rel_est[i], rel_gt[i])[3:] (camera frame of
    the estimate, the NEES convention), split into its mean (the systematic/bias part) and the
    std of the residual around that mean. -> (mean (3,), resid_std (3,)).
    """
    rel_est = np.asarray(rel_est, dtype=np.float64).reshape(-1, 4, 4)
    rel_gt = np.asarray(rel_gt, dtype=np.float64).reshape(-1, 4, 4)
    e = _pose_error_batch(rel_est, rel_gt)[:, 3:]
    mean = e.mean(axis=0)
    if len(e) < 2:
        return mean, np.zeros(3)
    return mean, np.std(e - mean, axis=0, ddof=1)


def ks_chi2(values, dof: int = 3):
    """Kolmogorov-Smirnov stat/p of `values` against chi2(dof).cdf. == scipy.stats.kstest."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    res = kstest(v, chi2(dof).cdf)
    return float(res.statistic), float(res.pvalue)


def scale_corrected(rel, c) -> np.ndarray:
    """A COPY of `rel` with translations divided by c; rotations and the bottom row untouched."""
    rel = np.asarray(rel, dtype=np.float64).reshape(-1, 4, 4)
    out = rel.copy()
    out[:, :3, 3] = out[:, :3, 3] / float(c)
    return out


def _per_start_mean_pct(gt, est) -> np.ndarray:
    """Per-start-frame mean t_err (%), ordered by start frame: the bootstrap's input array."""
    by = {}
    for e in ev.segment_errors(gt, est):
        by.setdefault(e.first, []).append(e.t_err)
    return np.array([np.mean(by[s]) for s in sorted(by)], dtype=np.float64) * 100.0


def bootstrap_t_rel_ci(gt, est, block: int = 20, B: int = 2000, seed: int = 20261224):
    """Moving-block bootstrap CI (95 %) on t_rel (%), resampling svo.evaluate.segment_errors'
    per-start-frame MEAN error (not individual segments, which overlap heavily and would
    double-count the same frames); block = `block` START FRAMES. -> (lo, hi) in %.
    """
    x = _per_start_mean_pct(gt, est)
    if x.size == 0:
        return float("nan"), float("nan")
    return ev.block_bootstrap_ci(x, block=int(block), B=int(B), seed=int(seed))


def _ego_inconsistent_mask(X_t, p1, T_gt, K, thresh_px) -> np.ndarray:
    """Per-point boolean: reprojection error of X_t under the GT relative motion T_gt exceeds
    thresh_px. Shared by ego_inconsistent_share (inliers only) and the seq01 frame renderer
    (every tracked point, inlier or not)."""
    X_t = np.asarray(X_t, dtype=np.float64).reshape(-1, 3)
    p1 = np.asarray(p1, dtype=np.float64).reshape(-1, 2)
    if len(X_t) == 0:
        return np.zeros(0, dtype=bool)
    pred = cov.project(cov.to_next_frame(T_gt, X_t), K)
    return np.linalg.norm(pred - p1, axis=1) > float(thresh_px)


def ego_inconsistent_share(X_t, p1, T_gt, K, thresh_px) -> float:
    """Share of the given points (normally a step's PnP inliers) whose reprojection error under
    the GT relative motion T_gt exceeds thresh_px -- a label-free proxy for "this point sits on
    something other than the static scene" (A4): the GT motion is the car's own ego-motion, so a
    point that is consistent with it is consistent with a static world, and a point that is not
    (e.g. riding on another car) stands out without any hand labelling.
    """
    mask = _ego_inconsistent_mask(X_t, p1, T_gt, K, thresh_px)
    if mask.size == 0:
        return float("nan")
    return float(np.mean(mask))


def bucket_occupancy(pts, w, h, grid=(6, 16)) -> int:
    """Number of occupied cells when a w x h image is split into grid = (rows, cols) cells --
    the same layout svo.vo's detector uses (bucket_grid is (rows, cols); cell edges at
    linspace(0, w, cols + 1) and linspace(0, h, rows + 1)). A4 uses this on a step's inlier
    pixels: a low occupancy means the inliers that survived RANSAC are clumped rather than
    spread across the scene.
    """
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return 0
    rows, cols = int(grid[0]), int(grid[1])
    xs = np.linspace(0, float(w), cols + 1)
    ys = np.linspace(0, float(h), rows + 1)
    col = np.clip(np.searchsorted(xs, pts[:, 0], side="right") - 1, 0, cols - 1)
    row = np.clip(np.searchsorted(ys, pts[:, 1], side="right") - 1, 0, rows - 1)
    return int(len(set(zip(row.tolist(), col.tolist()))))


# ---------------------------------------------------------------------------------------
# Shared helpers for the subcommands
# ---------------------------------------------------------------------------------------

def _row(arm, metric, value, notes, chash, seq, frames, outcome="kept", baseline=""):
    return {"arm": arm, "metric": metric, "value": float(value), "baseline_run_id": baseline,
            "outcome": outcome, "notes": notes, "config_hash": chash, "sequence": seq,
            "frames": frames}


def _log(rows, label: str = ""):
    if not rows:
        return []
    ids = log_run(rows, path=REPO_ROOT / CSV_PATH)
    print(f"    logged {len(ids)} rows ({ids[0]}..{ids[-1]}){' ' + label if label else ''}")
    return ids


def _load_frozen(frozen_path):
    """The frozen config + its hash, or a hard stop. Every subcommand reads this, never writes."""
    p = Path(frozen_path)
    if not p.is_file():
        raise SystemExit(f"no frozen config at {p}; run `python -m svo.batch freeze` first")
    blob = json.loads(p.read_text(encoding="utf-8"))
    cfg = blob["config"]
    chash = config_hash(cfg)
    if chash != blob.get("hash"):
        raise SystemExit(f"{p} is internally inconsistent: stored hash {blob.get('hash')} "
                         f"but config hashes to {chash}")
    return cfg, chash


def _k_value(cfg, key, model) -> float:
    v = cfg.get(key)
    if isinstance(v, dict) and model in v:
        return float(v[model])
    return float("nan")


def _run_dir(out_root, seq, start, stop, tag) -> Path:
    return Path(out_root) / f"{seq}_{start}-{stop}_{tag.replace(' ', '-')}"


def _load_relative(out_root, seq, start, stop, tag, data_root):
    """(rel_est, rel_gt) for one saved run folder, from its poses_est.txt + ground truth."""
    poses_est = sio.load_poses(_run_dir(out_root, seq, start, stop, tag) / "poses_est.txt")
    poses_gt = sio.load_poses(Path(data_root) / "poses" / f"{seq}.txt")[start:stop]
    return sio.relative(poses_est), sio.relative(poses_gt)


def _ledger_lookup(sequence, metric, path=None):
    """(run_id, value) of the LAST ledger row matching (sequence, metric), or None. Read-only."""
    p = Path(path) if path is not None else REPO_ROOT / CSV_PATH
    if not p.is_file():
        return None
    best = None
    with p.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("sequence") == sequence and row.get("metric") == metric:
                try:
                    best = (row["run_id"], float(row["value"]))
                except (TypeError, ValueError):
                    continue
    return best


def _window_nees_t_raw(rel_est, rel_gt, step_ok, S, window: int = 10) -> np.ndarray:
    """Raw per-window translation NEES (chi2_3) for one model, over FULL fallback-free windows."""
    out = []
    for a, b in nees_mod.windows(len(rel_est), window):
        if not bool(np.all(step_ok[a:b])):
            continue
        T_est, S_w = nees_mod.compose_cov(rel_est[a:b], S[a:b])
        T_gt = nees_mod.compose(rel_gt[a:b])
        e = cov.pose_error(T_est, T_gt)
        out.append(nees_mod.nees(e[3:], S_w[3:, 3:]))
    return np.array(out, dtype=np.float64)


def _f2f_nees_t_raw(rel_est, rel_gt, step_ok, S) -> np.ndarray:
    """Raw per-step (frame-to-frame) translation NEES for one model, on steps with a covariance."""
    out = [nees_mod.nees(cov.pose_error(rel_est[i], rel_gt[i])[3:], S[i][3:, 3:])
           for i in np.flatnonzero(step_ok)]
    return np.array(out, dtype=np.float64)


# ---------------------------------------------------------------------------------------
# bias (A2)
# ---------------------------------------------------------------------------------------

BIAS_WHY = (
    "[post-hoc] A2: why both covariance models are overconfident on real data (window NEES "
    "orders of magnitude above chi2_3); a descriptive translation-error decomposition and a "
    "tuning-fitted scale correction, both from saved run folders -- 'consistent with', not proven"
)


def cmd_bias(a) -> int:
    cfg, chash = _load_frozen(a.frozen)
    data_root = Path(a.data_root)
    out_root = Path(a.out)
    window = int(cfg.get("nees_window", 10))
    note = BIAS_WHY + (f"; {a.note}" if a.note else "")

    # --- 1. Tuning: pooled step-length ratio (the posthoc-tuning folders only) ---------------
    tuning_dirs = discover_report_run_dirs(out_root, TUNING_TAG)
    missing = [seq for seq, _ in TUNING_RUNS if seq not in tuning_dirs]
    if missing:
        raise SystemExit(f"no `<seq>_<start>-<stop>_{TUNING_TAG}` run folder for {missing}; "
                         "run `python -m svo.batch confound` first")

    tuning_cached = {}
    rel_est_all, rel_gt_all = [], []
    for seq, (start, stop) in sorted(tuning_dirs.items()):
        cached = load_step_cov(out_root, seq, start, stop, TUNING_TAG)
        if cached is None or not {"a", "b"} <= set(cached["S"]):
            raise SystemExit(f"{seq}: {TUNING_TAG} run folder has no S_a/S_b covariances")
        rel_est, rel_gt = _load_relative(out_root, seq, start, stop, TUNING_TAG, data_root)
        tuning_cached[seq] = (rel_est, rel_gt, cached)
        rel_est_all.append(rel_est)
        rel_gt_all.append(rel_gt)
    c = step_length_ratio(np.concatenate(rel_est_all), np.concatenate(rel_gt_all))
    print(f"    tuning scale fit: estimated/GT step-length ratio c = {c:.6f} "
          f"(pooled over {', '.join(sorted(tuning_dirs))})")
    ids = _log([_row("post-hoc A2 scale fit", "scale_fit_tuning", c,
                     f"{note}: pooled estimated/GT step-length ratio over moving steps "
                     "(GT step >= 0.05 m), the tuning run folders only",
                     chash, CONFOUND_SEQ_LABEL, CONFOUND_FRAMES_LABEL)],
               "(A2 scale fit)")
    scale_fit_id = ids[0] if ids else ""

    # --- 2. k_t refit on tuning windows, after applying the correction -----------------------
    k_scalecorr, k_ids = {}, {}
    for m in MODELS:
        raw_parts = [_window_nees_t_raw(scale_corrected(rel_est, c), rel_gt, cached["step_ok"],
                                        cached["S"][m], window)
                    for rel_est, rel_gt, cached in tuning_cached.values()]
        raw = np.concatenate(raw_parts) if raw_parts else np.zeros(0)
        k_scalecorr[m] = nees_mod.fit_k(raw, dof=3)
        print(f"    model ({m}): k_t_scalecorr = {k_scalecorr[m]:.4f}  "
              f"(from {raw.size} tuning windows, after c = {c:.4f})")
        orig = _ledger_lookup("03+06+00", f"k_t_model_{m}")
        ids = _log([_row(f"post-hoc A2 scale fit model ({m})", f"k_t_scalecorr_model_{m}",
                         k_scalecorr[m],
                         f"{note}: k_t refit on tuning windows AFTER scale_corrected(rel_est, "
                         f"c = {c:.6f}); compared with the UNCORRECTED tuning k_t",
                         chash, CONFOUND_SEQ_LABEL, CONFOUND_FRAMES_LABEL,
                         baseline=(orig[0] if orig else ""))],
                   f"(A2 k_t_scalecorr model {m})")
        k_ids[m] = ids[0] if ids else ""

    # --- 3. Per report sequence ---------------------------------------------------------------
    report_dirs = discover_report_run_dirs(out_root, REPORT_TAG)
    for seq in sorted(report_dirs):
        start, stop = report_dirs[seq]
        cached = load_step_cov(out_root, seq, start, stop, REPORT_TAG)
        if cached is None or not {"a", "b"} <= set(cached["S"]):
            print(f"    {seq}: no step_cov.npz with S_a/S_b under {out_root}; skipped")
            continue
        rel_est, rel_gt = _load_relative(out_root, seq, start, stop, REPORT_TAG, data_root)
        frames_label = f"{start}:{stop}"

        seq_ratio = step_length_ratio(rel_est, rel_gt)
        mean_t, resid_t = step_error_decomposition(rel_est, rel_gt)
        rows = [_row("post-hoc A2", "step_length_ratio", seq_ratio,
                     f"{note}: estimated/GT step-length ratio, this report sequence only "
                     "(descriptive; the scale correction always comes from tuning)",
                     chash, seq, frames_label, baseline=scale_fit_id)]
        for ax, name in enumerate("xyz"):
            rows.append(_row("post-hoc A2", f"step_err_mean_t{name}_m", mean_t[ax],
                             f"{note}: mean per-step translation error along {name} (camera "
                             "frame, svo.cov.pose_error convention) -- the systematic/bias part",
                             chash, seq, frames_label))
            rows.append(_row("post-hoc A2", f"step_err_resid_std_t{name}_m", resid_t[ax],
                             f"{note}: std of the per-step translation error along {name} "
                             "AROUND its mean -- the residual (non-bias) part",
                             chash, seq, frames_label))
        _log(rows, f"({seq} A2 error decomposition)")

        corr_rows = []
        for m in MODELS:
            S = cached["S"][m]
            raw = _window_nees_t_raw(rel_est, rel_gt, cached["step_ok"], S, window)
            raw_c = _window_nees_t_raw(scale_corrected(rel_est, c), rel_gt, cached["step_ok"],
                                       S, window)
            k = k_scalecorr[m]
            scaled_c = raw_c / k if np.isfinite(k) and k > 0 else raw_c
            s_c = nees_mod.summary(scaled_c, dof=3)
            f2f = _ledger_lookup(seq, f"nees_t_f2f_median_model_{m}")
            med_w = float(np.median(raw)) if raw.size else float("nan")
            ratio = (med_w / f2f[1]) if f2f and f2f[1] else float("nan")
            corr_rows.append(_row(f"post-hoc A2 model ({m})",
                                  f"nees_window_over_f2f_median_model_{m}", ratio,
                                  f"{note}: median window translation NEES (RAW, no k) / the "
                                  "existing frame-to-frame median row -- how much window "
                                  "composition alone (independence assumed) inflates NEES",
                                  chash, seq, frames_label,
                                  baseline=(f2f[0] if f2f else "")))
            corr_rows.append(_row(f"post-hoc A2 model ({m})", f"nees_t_median_kc_model_{m}",
                                  s_c["median"],
                                  f"{note}: window translation NEES median, after "
                                  f"scale_corrected(rel_est, c = {c:.6f}) and dividing by "
                                  f"k_t_scalecorr = {k:.4f}", chash, seq, frames_label,
                                  baseline=k_ids.get(m, "")))
            corr_rows.append(_row(f"post-hoc A2 model ({m})", f"nees_t_inside95_kc_model_{m}",
                                  s_c["inside95"],
                                  f"{note}: share inside the 95 % chi2_3 bounds, same correction",
                                  chash, seq, frames_label, baseline=k_ids.get(m, "")))
        _log(corr_rows, f"({seq} A2 scale-corrected NEES)")
    return 0


# ---------------------------------------------------------------------------------------
# shape (A7)
# ---------------------------------------------------------------------------------------

SHAPE_WHY = (
    "[post-hoc] A7: per-sequence KS statistic of the window translation NEES (after the frozen "
    "k_t) against chi2_3; the pre-registered MEAN rows already exist and are cited in the text, "
    "not recomputed here"
)


def _write_qq_figure(panels: dict, path: Path) -> None:
    """QQ plot (sample quantiles vs chi2_3) of every {seq: {model: scaled NEES array}}, with
    sequence 01 (the stress/failed run, orders of magnitude larger) in its own panel."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    core_seqs = [s for s in sorted(panels) if s != "01"]
    has_01 = "01" in panels
    ncols = 2 if has_01 else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 5))
    axes = np.atleast_1d(axes)

    def _qq(ax, seqs, title):
        for seq in seqs:
            for m, values in panels[seq].items():
                if values.size == 0:
                    continue
                v = np.sort(values)
                probs = (np.arange(1, len(v) + 1) - 0.5) / len(v)
                theo = chi2(3).ppf(probs)
                ax.plot(theo, v, ".", markersize=3, alpha=0.5, label=f"{seq} ({m})")
        hi = max(ax.get_xlim()[1], ax.get_ylim()[1], 1.0)
        ax.plot([0, hi], [0, hi], "k--", linewidth=1, label="y = x (honest)")
        ax.set_xlabel("chi2_3 quantile")
        ax.set_ylabel("window translation NEES / k_t")
        ax.set_title(title)
        ax.legend(fontsize=7)

    _qq(axes[0], core_seqs, "city + long drive")
    if has_01:
        _qq(axes[1], ["01"], "01 (stress; own panel, much larger scale)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def cmd_shape(a) -> int:
    cfg, chash = _load_frozen(a.frozen)
    out_root = Path(a.out)
    note = SHAPE_WHY + (f"; {a.note}" if a.note else "")
    report_dirs = discover_report_run_dirs(out_root, REPORT_TAG)
    if not report_dirs:
        raise SystemExit(f"no `<seq>_<start>-<stop>_{REPORT_TAG}` run folders under {out_root}")

    panels = {}
    for seq in sorted(report_dirs):
        start, stop = report_dirs[seq]
        csv_recs = load_nees_windows_csv(_run_dir(out_root, seq, start, stop, REPORT_TAG))
        if not csv_recs:
            print(f"    {seq}: no nees_windows.csv under {out_root}; skipped")
            continue
        frames_label = f"{start}:{stop}"
        rows = []
        for m in MODELS:
            k_t = _k_value(cfg, "k_t_fit", m)
            raw = np.array([r[f"nees_t_{m}"] for r in csv_recs], dtype=np.float64)
            scaled = raw / k_t if np.isfinite(k_t) and k_t > 0 else raw
            stat, p = ks_chi2(scaled, dof=3)
            panels.setdefault(seq, {})[m] = scaled
            rows.append(_row(f"post-hoc A7 model ({m})", f"nees_t_ks_stat_k_model_{m}", stat,
                             f"{note}: Kolmogorov-Smirnov statistic of the window translation "
                             f"NEES (after dividing by k_t = {k_t:.4f}) against chi2_3",
                             chash, seq, frames_label))
            rows.append(_row(f"post-hoc A7 model ({m})", f"nees_t_ks_p_k_model_{m}", p,
                             f"{note}: the KS test's p-value, same comparison",
                             chash, seq, frames_label))
        _log(rows, f"({seq} A7 KS)")

    _write_qq_figure(panels, REPO_ROOT / "results" / "figures" / "nees_qq.png")
    return 0


# ---------------------------------------------------------------------------------------
# ci (A5)
# ---------------------------------------------------------------------------------------

CI_WHY = (
    "[post-hoc] A5: moving-block bootstrap CI (95 %) on t_rel over per-start-frame mean segment "
    "errors, block = 20 start frames (B = 2000, seed = 20261224), with block = 40 logged as a "
    "sensitivity row; no external baseline (devkit/peer) is quoted in this pass"
)


def cmd_ci(a) -> int:
    cfg, chash = _load_frozen(a.frozen)
    data_root = Path(a.data_root)
    out_root = Path(a.out)
    note = CI_WHY + (f"; {a.note}" if a.note else "")
    report_dirs = discover_report_run_dirs(out_root, REPORT_TAG)
    if not report_dirs:
        raise SystemExit(f"no `<seq>_<start>-<stop>_{REPORT_TAG}` run folders under {out_root}")

    for seq in sorted(report_dirs):
        start, stop = report_dirs[seq]
        d = _run_dir(out_root, seq, start, stop, REPORT_TAG)
        poses_est = sio.load_poses(d / "poses_est.txt")
        gt = sio.load_poses(Path(data_root) / "poses" / f"{seq}.txt")[start:stop]
        frames_label = f"{start}:{stop}"
        t_ref = _ledger_lookup(seq, "t_rel_pct")
        rows = []
        for block, suffix in ((CI_BLOCK, ""), (CI_BLOCK_SENSITIVITY, "_b40")):
            lo, hi = bootstrap_t_rel_ci(gt, poses_est, block=block, B=CI_B, seed=CI_SEED)
            tag = " (SENSITIVITY: block 40, not the pre-registered block)" if suffix else ""
            rows.append(_row("post-hoc A5", f"t_rel_ci_lo_pct{suffix}", lo,
                             f"{note}: 95 % moving-block bootstrap CI lower bound on t_rel "
                             f"(block = {block} start frames, B = {CI_B}, seed = {CI_SEED}){tag}",
                             chash, seq, frames_label, baseline=(t_ref[0] if t_ref else "")))
            rows.append(_row("post-hoc A5", f"t_rel_ci_hi_pct{suffix}", hi,
                             f"{note}: same CI, upper bound{tag}",
                             chash, seq, frames_label, baseline=(t_ref[0] if t_ref else "")))
        _log(rows, f"({seq} A5 bootstrap CI)")
    return 0


# ---------------------------------------------------------------------------------------
# sigmad (A8 disclosure)
# ---------------------------------------------------------------------------------------

# svo.noise.fit_noise already measures and logs these (the frozen-v1 noise fit): this
# subcommand only checks the ledger. A refit is out of scope here (it would change the frozen
# config), and measuring them from scratch needs raw tuning FRAMES, not saved run folders,
# which is outside every other subcommand's "saved run folders + GT only" scope.
SIGMAD_SEQ = "03+06+00"
SIGMAD_METRICS = ("noise_disp_median_abs_px", "noise_disp_q90_abs_px")


def cmd_sigmad(a) -> int:
    existing = {m: _ledger_lookup(SIGMAD_SEQ, m) for m in SIGMAD_METRICS}
    if all(existing.values()):
        print("    A8 disclosure (median/q90 |disparity-consistency residual|) is already in "
              "the ledger; nothing to log:")
        for metric, (rid, value) in existing.items():
            print(f"      {metric} = {value!r}  ({rid})")
        return 0
    missing = [m for m, v in existing.items() if v is None]
    raise SystemExit(
        f"A8 disclosure rows are missing from the ledger: {missing} (found: "
        f"{ {m: v for m, v in existing.items() if v} }). This subcommand reads saved run "
        "folders and the ledger only; it does not refit sigma_d (A8 verdict: disclose, refit "
        "rejected for this pass). The measurement is svo.noise.fit_noise's own (run via "
        "`python -m svo.batch freeze`)")


# ---------------------------------------------------------------------------------------
# seq01 (A4)
# ---------------------------------------------------------------------------------------

SEQ01_WHY = (
    "[post-hoc] A4: seq 01 (the highway/stress sequence) failure diagnosis, frames "
    f"{SEQ01_START}:{SEQ01_STOP} (the worst_1_seq01_frame461.png window), replayed through a "
    "fresh VisualOdometry with the FROZEN config (the same technique "
    "svo.report.render_worst_frame uses, extended over the whole window; deterministic, "
    "nothing here is a new measurement of anything tuned); diagnosis only -- no mitigation "
    "(01 is a report sequence)"
)


def _render_annotated_frame(img_path, p1, inlier_mask, ego_inconsistent_mask, out_path) -> None:
    """Full-resolution overlay, the same colouring as svo.report.render_worst_frame (green =
    inlier, red = rejected by RANSAC), plus a third colour for an inlier whose reprojection
    error under the GT relative motion exceeds the ego-inconsistency threshold -- the label-free
    "this inlier is on a moving object" flag. Written to scratch (data/seq01_diagnosis/), not
    kept under results/: only one illustrative frame is embedded (downscaled) in the figure.
    """
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    for (x, y), ok, incon in zip(p1, inlier_mask, ego_inconsistent_mask):
        if not ok:
            color = (40, 40, 220)      # red: rejected by RANSAC
        elif incon:
            color = (0, 165, 255)      # orange: inlier, but inconsistent with GT ego-motion
        else:
            color = (60, 180, 60)      # green: inlier, consistent with GT ego-motion
        cv2.circle(img, (int(round(x)), int(round(y))), 3, color, -1, lineType=cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


def _replay_seq01_window(cfg, data_root: Path, scratch_dir: Path):
    """Replay SEQ01_SEQ[SEQ01_START:SEQ01_STOP) through one fresh VisualOdometry. -> list of
    per-frame dicts, the image width, and the scratch path of the frame with the highest
    ego-inconsistent inlier share (the figure's illustrative panel), or None if the window
    produced no step with a covariance-bearing result.
    """
    left, right = runner.sequence_frames(Path(data_root), SEQ01_SEQ)
    calib = sio.load_calib(Path(data_root) / "sequences" / SEQ01_SEQ / "calib.txt")
    rel_gt_all = sio.relative(sio.load_poses(Path(data_root) / "poses" / f"{SEQ01_SEQ}.txt"))
    K = calib.K
    scratch_dir.mkdir(parents=True, exist_ok=True)

    vo = VisualOdometry(K, calib.baseline, cfg)
    records = []
    width = None
    best = None  # (share, png_path)
    for k in range(SEQ01_START, SEQ01_STOP):
        img_l = runner.read_gray(left[k])
        img_r = runner.read_gray(right[k])
        h, w = img_l.shape[:2]
        width = w
        vo.process(img_l, img_r)
        step = vo.last_step
        if step is None:
            continue   # first frame of the window: no transition yet
        res = step["result"]
        inliers = np.asarray(res.inliers, dtype=bool)
        X_all, p1_all = step["X"], step["p1"]
        thresh_px = SEQ01_THRESH_FRAC * w
        incon_all = _ego_inconsistent_mask(X_all, p1_all, rel_gt_all[k - 1], K, thresh_px)
        X_in, p1_in, incon_in = X_all[inliers], p1_all[inliers], incon_all[inliers]
        share = float(np.mean(incon_in)) if incon_in.size else float("nan")

        png_path = scratch_dir / f"frame_{k}.png"
        _render_annotated_frame(left[k], p1_all, inliers, incon_all, png_path)
        if np.isfinite(share) and (best is None or share > best[0]):
            best = (share, png_path)

        records.append({
            "frame": k, "n_inliers": int(res.n_inliers), "fallback": (not bool(res.ok)),
            "inlier_depth_m": X_in[:, 2].tolist(),
            "bucket_occupancy": bucket_occupancy(p1_in, w, h, grid=SEQ01_BUCKET_GRID),
            "ego_inconsistent_share": share, "annotated_frame": _repo_rel(png_path),
        })
    return records, width, (best[1] if best else None)


def _repo_rel(path: Path) -> str:
    """`path` relative to the repo root (posix), or as given if it lies outside the repo."""
    try:
        return Path(path).relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def _cross_check_stats_csv(records: list, out_root: Path) -> None:
    """Add n_inliers_stats_csv / n_inliers_matches_stats_csv to each record, read from the saved
    results/runs/01_*_frozen-v1/stats.csv (if that report run exists); None where it doesn't."""
    report_dirs = discover_report_run_dirs(out_root, REPORT_TAG)
    saved = {}
    if SEQ01_SEQ in report_dirs:
        start_full, stop_full = report_dirs[SEQ01_SEQ]
        stats_path = _run_dir(out_root, SEQ01_SEQ, start_full, stop_full, REPORT_TAG) / "stats.csv"
        if stats_path.is_file():
            with stats_path.open(newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    saved[int(row["frame"]) + start_full] = int(row["n_inliers"])
    for rec in records:
        s = saved.get(rec["frame"])
        rec["n_inliers_stats_csv"] = s
        rec["n_inliers_matches_stats_csv"] = (s == rec["n_inliers"]) if s is not None else None


def _write_seq01_figure(records: list, illustrative_path, min_depth_m, max_depth_m,
                        path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = [r["frame"] for r in records]
    n_inliers = [r["n_inliers"] for r in records]
    shares = [r["ego_inconsistent_share"] for r in records]
    occ = [r["bucket_occupancy"] for r in records]
    depths = (np.concatenate([np.asarray(r["inlier_depth_m"]) for r in records])
             if records else np.zeros(0))

    fig = plt.figure(figsize=(13, 8))
    ax_img = fig.add_subplot(2, 3, 1)
    if illustrative_path is not None and Path(illustrative_path).is_file():
        img = cv2.imread(str(illustrative_path), cv2.IMREAD_COLOR)
        ax_img.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax_img.set_title("worst ego-inconsistency frame\n(green=consistent inlier, orange="
                         "inconsistent, red=rejected)", fontsize=8)
    ax_img.axis("off")

    ax_n = fig.add_subplot(2, 3, 2)
    ax_n.plot(frames, n_inliers, marker=".")
    ax_n.set_title("inliers per frame"); ax_n.set_xlabel("frame")

    ax_s = fig.add_subplot(2, 3, 3)
    ax_s.plot(frames, shares, marker=".", color="tab:orange")
    ax_s.set_title("ego-inconsistent inlier share"); ax_s.set_xlabel("frame")

    ax_o = fig.add_subplot(2, 3, 4)
    ax_o.plot(frames, occ, marker=".", color="tab:green")
    ax_o.set_title(f"bucket occupancy (of {SEQ01_BUCKET_GRID[0] * SEQ01_BUCKET_GRID[1]} cells)")
    ax_o.set_xlabel("frame")

    ax_d = fig.add_subplot(2, 3, 5)
    if depths.size:
        ax_d.hist(depths, bins=30, color="tab:blue", alpha=0.8)
    ax_d.axvline(min_depth_m, color="k", linestyle="--", label="depth gate")
    ax_d.axvline(max_depth_m, color="k", linestyle="--")
    ax_d.set_title("inlier depth vs the depth gate"); ax_d.set_xlabel("depth (m)")
    ax_d.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def cmd_seq01(a) -> int:
    cfg, chash = _load_frozen(a.frozen)
    data_root = Path(a.data_root)
    out_root = Path(a.out)
    note = SEQ01_WHY + (f"; {a.note}" if a.note else "")
    frames_label = f"{SEQ01_START}:{SEQ01_STOP}"

    records, width, illustrative = _replay_seq01_window(
        cfg, data_root, REPO_ROOT / SEQ01_SCRATCH)
    _cross_check_stats_csv(records, out_root)
    mismatches = [r["frame"] for r in records if r["n_inliers_matches_stats_csv"] is False]
    if mismatches:
        print(f"    WARNING: n_inliers differs from the saved {REPORT_TAG} stats.csv on "
              f"frames {mismatches} -- the replay is supposed to be deterministic")

    n_inliers = np.array([r["n_inliers"] for r in records], dtype=np.float64)
    shares = np.array([r["ego_inconsistent_share"] for r in records], dtype=np.float64)
    occ = np.array([r["bucket_occupancy"] for r in records], dtype=np.float64)
    depths = (np.concatenate([np.asarray(r["inlier_depth_m"]) for r in records])
             if records else np.zeros(0))
    fallback_frames = int(sum(1 for r in records if r["fallback"]))

    summary = {
        "seq01_inliers_median": float(np.median(n_inliers)) if n_inliers.size else float("nan"),
        "seq01_ego_inconsistent_share_median": (
            float(np.nanmedian(shares)) if shares.size else float("nan")),
        "seq01_inlier_depth_median_m": float(np.median(depths)) if depths.size else float("nan"),
        "seq01_bucket_occupancy_median": float(np.median(occ)) if occ.size else float("nan"),
        "seq01_fallback_frames": float(fallback_frames),
    }

    fallback_baseline = _ledger_lookup(SEQ01_SEQ, "fallback_frames")
    rows = [
        _row("post-hoc A4", "seq01_inliers_median", summary["seq01_inliers_median"],
             f"{note}: median PnP-RANSAC inlier count over the window's transitions",
             chash, SEQ01_SEQ, frames_label),
        _row("post-hoc A4", "seq01_ego_inconsistent_share_median",
             summary["seq01_ego_inconsistent_share_median"],
             f"{note}: median share of inliers whose reprojection error under the GT relative "
             f"motion exceeds {SEQ01_THRESH_FRAC} x image width (a label-free proxy for "
             "'inlier on a moving object')", chash, SEQ01_SEQ, frames_label),
        _row("post-hoc A4", "seq01_inlier_depth_median_m", summary["seq01_inlier_depth_median_m"],
             f"{note}: median triangulated depth of inlier points, pooled over the window "
             f"(gate: [{cfg.get('min_depth_m')}, {cfg.get('max_depth_m')}] m)",
             chash, SEQ01_SEQ, frames_label),
        _row("post-hoc A4", "seq01_bucket_occupancy_median",
             summary["seq01_bucket_occupancy_median"],
             f"{note}: median number of occupied {SEQ01_BUCKET_GRID[0]}x{SEQ01_BUCKET_GRID[1]} "
             "detection-grid cells among the inliers", chash, SEQ01_SEQ, frames_label),
        _row("post-hoc A4", "seq01_fallback_frames", summary["seq01_fallback_frames"],
             f"{note}: count of frames in the window where PnP gave < n_min_inliers and "
             "constant velocity was used; compare with the full-sequence fallback_frames row",
             chash, SEQ01_SEQ, frames_label,
             baseline=(fallback_baseline[0] if fallback_baseline else "")),
    ]
    _log(rows, "(A4 seq01 window medians)")

    out_json = REPO_ROOT / SEQ01_JSON
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({
        "sequence": SEQ01_SEQ, "frames": frames_label, "config_hash": chash,
        "depth_gate_m": [cfg.get("min_depth_m"), cfg.get("max_depth_m")],
        "bucket_grid": list(SEQ01_BUCKET_GRID), "ego_thresh_frac": SEQ01_THRESH_FRAC,
        "image_width": width, "summary": summary, "frames_detail": records,
    }, indent=2), encoding="utf-8")

    _write_seq01_figure(records, illustrative, cfg.get("min_depth_m"), cfg.get("max_depth_m"),
                        REPO_ROOT / SEQ01_FIG)
    return 0


# ---------------------------------------------------------------------------------------
# all
# ---------------------------------------------------------------------------------------

def cmd_all(a) -> int:
    for cmd in (cmd_bias, cmd_shape, cmd_ci, cmd_sigmad):
        rc = cmd(a)
        if rc:
            return rc
    return 0


# ---------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m svo.diagnose")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--data-root", default="data")
        p.add_argument("--frozen", default=str(FROZEN_PATH))
        p.add_argument("--out", default=str(REPORT_OUT))
        p.add_argument("--note", default="", help="appended to every logged row's notes")
        return p

    common(sub.add_parser("bias", help="A2: step-length ratio, error decomposition, window/f2f "
                                       "NEES ratio, tuning scale correction + k_t refit"))
    common(sub.add_parser("shape", help="A7: KS stat/p of window NEES vs chi2_3 (after k_t), "
                                        "+ the QQ figure"))
    common(sub.add_parser("ci", help="A5: moving-block bootstrap CI on t_rel (block 20 + 40)"))
    common(sub.add_parser("sigmad", help="A8: disparity-residual disclosure (skips if already "
                                         "in the ledger)"))
    common(sub.add_parser("seq01", help="A4: replay 01 frames [438, 478) through the frozen "
                                        "VO; inliers, depth, bucket occupancy, ego-inconsistent "
                                        "share, fallback flag -- diagnosis only"))
    common(sub.add_parser("all", help="bias, shape, ci, sigmad, in that order"))
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    return {"bias": cmd_bias, "shape": cmd_shape, "ci": cmd_ci, "sigmad": cmd_sigmad,
           "seq01": cmd_seq01, "all": cmd_all}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
