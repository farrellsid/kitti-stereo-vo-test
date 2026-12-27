"""The project-level runs: freeze, report, long-drive, confound, floor.

    python -m svo.batch freeze     # fit the noise, fit k_t/k_r on tuning windows, write
                                   # configs/frozen-v1.json, run 03 as the gate run
    python -m svo.batch report     # 05, 07, 09, 10 (core) + 01 (stress), frozen config only
    python -m svo.batch long-drive # fetch 02 + 08, run them frozen, rotation NEES + k_r
    python -m svo.batch confound   # rerun the tuning sequences with all four corners of the
                                   # (a)-vs-(b) 2x2 (analysis A1); reads the frozen config,
                                   # never writes it
    python -m svo.batch floor      # the GT noise floor and one testability rule at window
                                   # scale (analysis A3); reads saved report run folders and
                                   # ground truth only, no VO pass

Each subcommand is one compute run. Nothing here chooses a parameter on report data: `freeze`
and `confound` see tuning sequences only, `report`/`long-drive` see the frozen config only and
svo.freeze.check_run refuses them otherwise.

What a run measures, per frame-to-frame step, on the inliers the final LM actually used:

    Sigma_a = svo.cov.cov_reprojection       (model (a): stereo depth noise ignored)
    Sigma_b = svo.cov.cov_landmark_aware     (model (b): stereo depth noise modelled)

`freeze` additionally carries a third, diagnostic covariance (MAD_MODEL): model (b)'s formula
with the pre-registered MAD sigma lower bound instead of the q90 sigmas it freezes, so model
(b)'s k is reported under BOTH noise estimators (svo.noise's dated deviation, see
docs/DESIGN.md). It is never frozen and `report`/`long-drive` never compute it.

Those per-step covariances are composed over non-overlapping 10-frame windows
(svo.nees.compose_cov) and tested against the ground-truth window motion as a chi2_3
translation NEES. A window containing a fallback frame is EXCLUDED and counted: a
constant-velocity guess has no covariance, and pretending it has one would be the easiest way
to accidentally manufacture the result.

Every number is appended to results/experiments.csv, one row per number, each with its own
run_id (standing rule). Per-window values, per-step covariances and the run folder are written
under results/runs/ so later steps (figures, the long-drive rotation NEES) do not have to re-run.
"""
import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from svo import cov
from svo import evaluate as ev
from svo import freeze as fz
from svo import io as sio
from svo import nees
from svo import noise as noisefit
from svo import run as runner
from svo.experiments import CSV_PATH, log_run
from svo.tune import TUNING_RUNS, run_b1
from svo.vo import STAGES, VisualOdometry

REPO_ROOT = Path(__file__).resolve().parents[1]
FROZEN_PATH = Path("configs/frozen-v1.json")
TUNED_PATH = Path("configs/tuned.json")

MODELS = ("a", "b")
# A third, DIAGNOSTIC covariance: model (b) computed with the MAD-based sigma lower bound
# instead of the frozen q90 ones (svo.noise's dated deviation). It exists so the freeze can
# report model (b)'s k under BOTH noise estimators and a reader can see what that choice did;
# it is never the frozen model and `report`/`long-drive` never compute it.
MAD_MODEL = "b_mad"
# The two missing corners of the (a)-vs-(b) 2x2 (see step_covariances' `confound`). They exist
# only in the `confound` rerun: report/long-drive never compute them.
CONFOUND_MODELS = ("a2", "b2")
CONFOUND_ALL = ("a", "a2", "b", "b2")
MODEL_NAME = {"a": "reprojection-only (stereo depth noise ignored)",
              "b": "landmark-aware (stereo depth noise modelled)",
              "a2": "reprojection-only at the ASSERTED sigma_px, i.e. model (b)'s code with "
                    "zero point covariances (the (a) corner of the 2x2 at (b)'s noise scale)",
              "b2": "landmark-aware at the step's OWN residual scale s (the (b) corner of the "
                    "2x2 at (a)'s noise scale)",
              MAD_MODEL: "landmark-aware with the MAD-based sigma LOWER BOUND "
                         "(diagnostic, not the frozen model)"}

CORE_REPORT_SEQS = ("05", "07", "09", "10")
STRESS_SEQS = ("01",)
LONG_DRIVE_SEQS = ("02", "08")
# The plan's two sequences with a known stationary stretch (05: 63 frames, 07: 60): the only
# place KITTI's own GT noise can be measured, since there the true motion is zero.
GT_FLOOR_SEQS = ("05", "07")

# A GT step below this is "stationary": 0.05 m at 10 Hz is 1.8 km/h, below any real driving
# speed and above the GT's own jitter. The stretches are FOUND with it, not hard-coded.
STATIONARY_STEP_M = 0.05
STATIONARY_MIN_LEN = 20

# A3 (post-hoc, 2026-06-12): the GT floor is re-estimated on
# STRICTLY stationary stretches (a tighter speed cut than STATIONARY_STEP_M above), at the same
# 10-frame WINDOW scale the NEES test itself uses, rather than per step. min_len=11 is the
# smallest run that still fits one 10-frame window.
STRICT_STATIONARY_STEP_M = 0.005
STRICT_STATIONARY_MIN_LEN = 11
FLOOR_SEQ_LABEL = "+".join(GT_FLOOR_SEQS)
FLOOR_WHY = (
    "[post-hoc] A3 (2026-06-12): one testability rule at WINDOW scale, "
    "floor < sqrt(k) * predicted window sigma, replacing the old per-step rule that compared "
    "the floor against the UNSCALED sigma (all 24 translation testable_t* rows were 0 even "
    "though translation NEES was reported anyway); the old rows "
    "stay in the ledger and are cited"
)

# Confirmatory-test CI: the bootstrap unit is one window ("NEES uses window blocks").
# Windows are non-overlapping, so a window shares no frame with its neighbours and is already
# the natural independent block.
CI_BLOCK_WINDOWS = 1
CI_RESAMPLES = 2000
CI_SEED = 20261222


# ---------------------------------------------------------------------------------------
# One sequence, run once, with both covariance models
# ---------------------------------------------------------------------------------------

@dataclass
class SeqRun:
    """Everything one pass over a sequence produces. Steps are indexed 0..N-2 (frame k -> k+1)."""
    seq: str
    start: int
    stop: int
    cfg: dict
    poses: np.ndarray                 # (N, 4, 4) estimated camera-to-world
    gt: np.ndarray                    # (N, 4, 4) ground truth, same frames
    stats: list                       # svo.vo per-frame counters and stage timings
    fallback_count: int
    step_ok: np.ndarray               # (N-1,) bool: a real measured motion WITH a covariance
    S: dict = field(default_factory=dict)        # model -> (N-1, 6, 6), NaN where not ok
    inlier_depth: np.ndarray = None   # (N-1,) median depth of the inliers used
    n_inliers: np.ndarray = None      # (N-1,)
    # (N-1,) per-step residual scale s = sqrt(r.r / (2N-6)), NaN where no covariance. Only the
    # `confound` rerun carries it; everything else leaves it None.
    s_px: np.ndarray = None

    @property
    def frames_label(self) -> str:
        return f"{self.start}:{self.stop}"

    @property
    def rel_est(self) -> np.ndarray:
        return sio.relative(self.poses)

    @property
    def rel_gt(self) -> np.ndarray:
        return sio.relative(self.gt)


def step_covariances(step: dict, K, baseline, sigma_px, sigma_d, sigma_mad=None,
                     confound=False):
    """Both models' Sigma for one step, on the inliers the final LM used. -> dict or None.

    Returns None when the step cannot support a covariance (too few inliers, or a singular
    normal matrix from a degenerate point configuration); the caller excludes and counts it.

    `sigma_mad = (sigma_px, sigma_d)` adds the diagnostic MAD_MODEL covariance: the same model
    (b) formula on the same inliers, with the MAD-based sigma lower bound.

    `confound=True` adds the two missing corners of the (a)-vs-(b) 2x2 and the per-step
    residual scale s that makes them necessary. Model (a) READS its noise scale off its own
    residuals (s), while model (b) ASSERTS sigma_px, so comparing (a) with (b) changes the
    noise scale and the landmark term at the same time. The two extra corners hold one of
    those fixed each, on the same inliers and the same Jacobians:

        S["a2"] = model (b)'s code with zero point covariances, at sigma_px  (= S_a (sigma_px/s)^2)
        S["b2"] = model (b)'s formula with the step's own s in place of sigma_px
        out["s_px"] = s = sqrt(r.r / (2N - 6))

    so (a2 vs b) and (a vs b2) each differ in the landmark term alone. `confound=False` is the
    default and its output is exactly what report/long-drive have always written.
    """
    res = step["result"]
    m = np.asarray(res.inliers, dtype=bool)
    X = np.asarray(step["X"], dtype=np.float64)[m]
    uv = np.asarray(step["uv"], dtype=np.float64)[m]
    p1 = np.asarray(step["p1"], dtype=np.float64)[m]
    if len(X) < 7:                       # model (a) needs 2N - 6 > 0
        return None
    T = np.asarray(res.T, dtype=np.float64)
    s_px = None
    try:
        J = cov.reprojection_jacobian(X, T, K)
        r = cov.reprojection_residuals(X, p1, T, K)
        Sa = cov.cov_reprojection(J, r)
        d = cov.disparity_from_depth(X[:, 2], K, baseline)
        Sp = cov.stereo_point_covs(uv, d, K, baseline, sigma_px, sigma_d)
        Sb = cov.cov_landmark_aware(X, T, K, Sp, sigma_px)
        S = {"a": Sa, "b": Sb}
        if confound:
            # The same scale model (a) used: cov_reprojection's own s^2 = r.r / (2N - 6).
            s_px = float(np.sqrt(float(r @ r) / (r.size - 6)))
            S["a2"] = cov.cov_landmark_aware(X, T, K, np.zeros((len(X), 3, 3)), sigma_px)
            Sp_s = cov.stereo_point_covs(uv, d, K, baseline, s_px, sigma_d)
            S["b2"] = cov.cov_landmark_aware(X, T, K, Sp_s, s_px)
        if sigma_mad is not None:
            px_mad, d_mad = (float(sigma_mad[0]), float(sigma_mad[1]))
            Sp_mad = cov.stereo_point_covs(uv, d, K, baseline, px_mad, d_mad)
            S[MAD_MODEL] = cov.cov_landmark_aware(X, T, K, Sp_mad, px_mad)
    except (np.linalg.LinAlgError, ValueError):
        return None
    if not all(np.isfinite(v).all() for v in S.values()):
        return None
    out = {"S": S, "depth": float(np.median(X[:, 2])), "n": int(len(X))}
    if confound:
        out["s_px"] = s_px
    return out


def run_sequence(cfg: dict, data_root: Path, seq: str, frames=None,
                 frozen_path: Path = FROZEN_PATH, preload: str = "auto",
                 verbose: bool = True, sigma_mad=None, confound: bool = False) -> SeqRun:
    """Run the VO over one sequence and build both covariance models for every step.

    `sigma_mad = (sigma_px, sigma_d)` additionally carries the diagnostic MAD_MODEL (see its
    comment); `freeze` passes it so k can be reported under both noise estimators from a single
    pass, and nothing else does.

    `confound=True` additionally carries CONFOUND_MODELS and the per-step residual scale s
    (step_covariances' `confound`); only the `confound` rerun passes it.
    """
    sigma_px, sigma_d = cfg.get("sigma_px"), cfg.get("sigma_d")
    if sigma_px is None or sigma_d is None:
        raise ValueError("cfg has no fitted sigma_px/sigma_d; run `python -m svo.batch freeze`")
    models = (MODELS + (CONFOUND_MODELS if confound else ())
              + ((MAD_MODEL,) if sigma_mad is not None else ()))

    left, right = runner.sequence_frames(data_root, seq)
    start, stop = (0, len(left)) if frames is None else (int(frames[0]), int(frames[1]))
    if not (0 <= start < stop <= len(left)):
        raise SystemExit(f"frames {start} {stop} outside [0, {len(left)}] for sequence {seq}")
    runner.check_run(seq, cfg, frames=(start, stop), frozen_path=Path(frozen_path))

    calib = sio.load_calib(data_root / "sequences" / seq / "calib.txt")
    n = stop - start
    probe = runner.read_gray(left[start])
    est_mb = 2.0 * n * probe.nbytes / (1024 * 1024)
    do_preload = preload == "on" or (preload == "auto" and est_mb <= runner.PRELOAD_BUDGET_MB)
    if verbose:
        print(f"[{seq}] frames [{start}, {stop}) {probe.shape[1]}x{probe.shape[0]}, "
              f"{'preloaded' if do_preload else 'streamed'} ({est_mb:.0f} MB), "
              f"sigma_px={sigma_px}, sigma_d={sigma_d}")
    pairs = ([(runner.read_gray(left[i]), runner.read_gray(right[i])) for i in range(start, stop)]
             if do_preload else None)

    vo = VisualOdometry(calib.K, calib.baseline, cfg)
    poses = np.empty((n, 4, 4), dtype=np.float64)
    S = {m: np.full((n - 1, 6, 6), np.nan) for m in models}
    step_ok = np.zeros(n - 1, dtype=bool)
    depth = np.full(n - 1, np.nan)
    n_in = np.zeros(n - 1, dtype=int)
    s_px = np.full(n - 1, np.nan) if confound else None

    for k in range(n):
        img_l, img_r = pairs[k] if do_preload else (runner.read_gray(left[start + k]),
                                                    runner.read_gray(right[start + k]))
        poses[k] = vo.process(img_l, img_r)
        if k > 0 and vo.last_step is not None and vo.last_step["result"].ok:
            got = step_covariances(vo.last_step, calib.K, calib.baseline, sigma_px, sigma_d,
                                   sigma_mad=sigma_mad, confound=confound)
            if got is not None:
                for m in models:
                    S[m][k - 1] = got["S"][m]
                step_ok[k - 1] = True
                depth[k - 1] = got["depth"]
                n_in[k - 1] = got["n"]
                if confound:
                    s_px[k - 1] = got["s_px"]
        if verbose and ((k + 1) % 250 == 0 or k + 1 == n):
            print(f"    frame {k + 1}/{n}  fallbacks={vo.fallback_count}  "
                  f"steps with covariance={int(step_ok.sum())}")

    gt = sio.load_poses(data_root / "poses" / f"{seq}.txt")[start:stop]
    return SeqRun(seq=seq, start=start, stop=stop, cfg=cfg, poses=poses, gt=gt, stats=vo.stats,
                  fallback_count=vo.fallback_count, step_ok=step_ok, S=S,
                  inlier_depth=depth, n_inliers=n_in, s_px=s_px)


# ---------------------------------------------------------------------------------------
# NEES over windows and over single frames
# ---------------------------------------------------------------------------------------

def window_records(run: SeqRun, size: int = 10) -> list:
    """Per-window NEES for both models plus the GT-derived bin features. -> list of dicts.

    A window is used only if EVERY step in it has a covariance (no fallback, no degenerate
    solve). The error is pose_error(window estimate, window ground truth), i.e. expressed in
    the same right-perturbation chart compose_cov linearises in, so the covariance and the
    error are coordinates of the same thing.
    """
    rel_est, rel_gt = run.rel_est, run.rel_gt
    speeds = nees.step_speeds(rel_gt)
    rates = nees.step_rotation_rates(rel_gt)
    out = []
    for a, b in nees.windows(len(rel_est), size):
        if not run.step_ok[a:b].all():
            continue
        rec = {"start": a, "stop": b,
               "gt_speed_m_per_frame": float(np.mean(speeds[a:b])),
               "gt_rot_deg_per_frame": float(np.mean(rates[a:b])),
               "inlier_depth_m": float(np.nanmedian(run.inlier_depth[a:b])),
               "stationary": bool(np.mean(speeds[a:b]) < STATIONARY_STEP_M)}
        T_gt = nees.compose(rel_gt[a:b])
        for m in run.S:                   # (a), (b) and, in `freeze` only, the MAD diagnostic
            T_est, S_w = nees.compose_cov(rel_est[a:b], run.S[m][a:b])
            e = cov.pose_error(T_est, T_gt)
            rec[f"nees_t_{m}"] = nees.nees(e[3:], S_w[3:, 3:])
            rec[f"nees_r_{m}"] = nees.nees(e[:3], S_w[:3, :3])
            rec[f"pred_std_t_{m}"] = np.sqrt(np.diag(S_w)[3:]).tolist()
            rec[f"pred_std_r_{m}"] = np.sqrt(np.diag(S_w)[:3]).tolist()
        out.append(rec)
    return out


def frame_records(run: SeqRun) -> dict:
    """Frame-to-frame NEES per model. Reported alongside the windows and LABELLED as more
    exposed to GT noise: a single 10 Hz step is ~1 m, which is where KITTI's own
    pose noise is the largest fraction of the signal."""
    rel_est, rel_gt = run.rel_est, run.rel_gt
    idx = np.flatnonzero(run.step_ok)
    out = {m: {"t": [], "r": []} for m in run.S}
    for i in idx:
        e = cov.pose_error(rel_est[i], rel_gt[i])
        for m in run.S:
            out[m]["t"].append(nees.nees(e[3:], run.S[m][i][3:, 3:]))
            out[m]["r"].append(nees.nees(e[:3], run.S[m][i][:3, :3]))
    return out


def predicted_step_std(run: SeqRun, model: str, block: str = "t") -> np.ndarray:
    """Median per-axis predicted std over the sequence's steps (the GT-floor comparand)."""
    sl = slice(3, 6) if block == "t" else slice(0, 3)
    S = run.S[model][run.step_ok]
    if len(S) == 0:
        return np.full(3, np.nan)
    return np.median(np.sqrt(np.diagonal(S[:, sl, sl], axis1=1, axis2=2)), axis=0)


def gt_floor_for(run: SeqRun, block: str = "t"):
    """The GT noise floor from this sequence's longest stationary stretch.

    -> (floor (3,), n_frames) or (None, 0) if the sequence has no stationary stretch.
    """
    runs = nees.stationary_runs(run.rel_gt, STATIONARY_STEP_M, STATIONARY_MIN_LEN)
    if not runs:
        return None, 0
    a, b = runs[0]
    if block == "t":
        return nees.gt_floor(run.rel_gt[a:b, :3, 3]), b - a
    from scipy.spatial.transform import Rotation
    return nees.gt_floor(Rotation.from_matrix(run.rel_gt[a:b, :3, :3]).as_rotvec()), b - a


def terciles(values) -> np.ndarray:
    """"low"/"mid"/"high" per value, split at the sample's own 1/3 and 2/3 quantiles."""
    v = np.asarray(values, dtype=np.float64)
    out = np.full(len(v), "mid", dtype=object)
    if len(v) == 0 or not np.isfinite(v).any():
        return out
    q1, q2 = np.nanquantile(v, 1.0 / 3.0), np.nanquantile(v, 2.0 / 3.0)
    out[v <= q1] = "low"
    out[v > q2] = "high"
    return out


def bin_groups(recs: list) -> dict:
    """{group: array of bin labels per window}. Bins come from GT and are used for GROUPING
    only (per-bin results are descriptive, never confirmatory). The inlier-depth bin
    is the one exception to "from GT": depth is a property of our own reconstruction, and it is
    labelled as such wherever it is reported."""
    if not recs:
        return {}
    speed = np.array([r["gt_speed_m_per_frame"] for r in recs])
    return {
        "rotation_rate": terciles([r["gt_rot_deg_per_frame"] for r in recs]),
        "speed": terciles(speed),
        "inlier_depth": terciles([r["inlier_depth_m"] for r in recs]),
        "stationary": np.array(["stationary" if r["stationary"] else "moving" for r in recs],
                               dtype=object),
    }


# ---------------------------------------------------------------------------------------
# Logging helpers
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


def runtime_rows(run: SeqRun, arm: str, chash: str, note: str) -> list:
    """Per-stage ms/frame, median and p95. Frame 0 has no motion stage, so
    it is excluded from every stage's statistics."""
    rows = []
    for stage in STAGES + ("total",):
        v = np.array([r.get("ms_" + stage, 0.0) for r in run.stats[1:]], dtype=np.float64)
        if v.size == 0:
            continue
        for stat, val in (("median", float(np.median(v))), ("p95", float(np.percentile(v, 95)))):
            rows.append(_row(arm, f"ms_{stage}_{stat}", val,
                             f"per-frame {stage} stage time, {stat}; cv2.setNumThreads(1)"
                             + (f"; {note}" if note else ""),
                             chash, run.seq, run.frames_label))
    return rows


# ---------------------------------------------------------------------------------------
# Run folder artifacts
# ---------------------------------------------------------------------------------------

WINDOW_COLS = ["start", "stop", "gt_speed_m_per_frame", "gt_rot_deg_per_frame",
               "inlier_depth_m", "stationary", "nees_t_a", "nees_t_b", "nees_r_a", "nees_r_b"]


def write_run_folder(run: SeqRun, recs: list, out_root: Path, tag: str, metrics: dict,
                     chash: str, run_ids=None) -> Path:
    """The same four files svo.run writes, plus the per-window NEES and the per-step Sigmas.

    step_cov.npz exists so `long-drive` can compute rotation NEES for a sequence `report` already
    ran without paying for the whole VO pass again (runs are deterministic, so the two agree).
    """
    d = Path(out_root) / f"{run.seq}_{run.start}-{run.stop}_{tag.replace(' ', '-')}"
    d.mkdir(parents=True, exist_ok=True)
    runner.write_poses(d / "poses_est.txt", run.poses)
    runner.write_stats(d / "stats.csv", run.stats)
    (d / "config.json").write_text(json.dumps({"config": run.cfg, "hash": chash},
                                              indent=2, sort_keys=True), encoding="utf-8")
    with (d / "nees_windows.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=WINDOW_COLS)
        w.writeheader()
        for r in recs:
            w.writerow({c: r.get(c, "") for c in WINDOW_COLS})
    extra = {} if run.s_px is None else {"s_px": np.asarray(run.s_px, dtype=np.float64)}
    np.savez_compressed(d / "step_cov.npz", step_ok=run.step_ok, inlier_depth=run.inlier_depth,
                        n_inliers=run.n_inliers, poses=run.poses,
                        **{f"S_{m}": S_m for m, S_m in run.S.items()}, **extra)
    (d / "summary.json").write_text(json.dumps({
        "sequence": run.seq, "frames": run.frames_label, "tag": tag, "config_hash": chash,
        "metrics": metrics, "n_windows": len(recs),
        "fallback_frames": int(run.fallback_count),
        "steps_with_covariance": int(run.step_ok.sum()),
        "run_ids": run_ids or {},
    }, indent=2, sort_keys=True), encoding="utf-8")
    return d


def discover_report_run_dirs(out_root: Path, tag: str = "frozen-v1") -> dict:
    """{seq: (start, stop)} for every saved `<seq>_<start>-<stop>_<tag>` report run folder.

    `floor` (A3) never runs the VO: every number it logs comes from these folders' step_cov.npz
    and nees_windows.csv plus the ground truth, discovered the same way svo.report does, so a
    later `report`/`long-drive` run is picked up with no code change.
    """
    out = {}
    out_root = Path(out_root)
    if not out_root.is_dir():
        return out
    pattern = re.compile(r"^(\d{2})_(\d+)-(\d+)_" + re.escape(tag.replace(" ", "-")) + "$")
    for d in sorted(out_root.iterdir()):
        if not d.is_dir():
            continue
        m = pattern.match(d.name)
        if m:
            out[m.group(1)] = (int(m.group(2)), int(m.group(3)))
    return out


def load_nees_windows_csv(run_dir: Path) -> list:
    """Reload a report run's per-window translation/rotation NEES from its saved
    nees_windows.csv -> list of dicts, or [] if the file is absent."""
    path = Path(run_dir) / "nees_windows.csv"
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        out = []
        for row in csv.DictReader(f):
            rec = {"start": int(row["start"]), "stop": int(row["stop"]),
                  "stationary": row["stationary"] == "True"}
            for m in MODELS:
                rec[f"nees_t_{m}"] = float(row[f"nees_t_{m}"])
                rec[f"nees_r_{m}"] = float(row[f"nees_r_{m}"])
            out.append(rec)
        return out


def load_step_cov(out_root: Path, seq: str, start: int, stop: int, tag: str):
    """Reload a previous run's per-step covariances, or None if it was never written.

    Every S_<model> the folder holds comes back (a `confound` folder has four, a report folder
    two), plus s_px where the writer saved it, so a reader never silently drops a model.
    """
    p = (Path(out_root) / f"{seq}_{start}-{stop}_{tag.replace(' ', '-')}" / "step_cov.npz")
    if not p.is_file():
        return None
    with np.load(p) as z:
        return {"step_ok": z["step_ok"], "poses": z["poses"], "inlier_depth": z["inlier_depth"],
                "n_inliers": z["n_inliers"],
                "s_px": z["s_px"] if "s_px" in z.files else None,
                "S": {f[2:]: z[f] for f in z.files if f.startswith("S_")}}


# ---------------------------------------------------------------------------------------
# freeze
# ---------------------------------------------------------------------------------------

def _k_value(cfg: dict, key: str, model: str) -> float:
    v = cfg.get(key)
    if isinstance(v, dict) and model in v:
        return float(v[model])
    return float("nan")


def cmd_freeze(a) -> int:
    data_root, frozen_path = Path(a.data_root), Path(a.frozen)
    if frozen_path.is_file() and not a.force:
        raise SystemExit(f"{frozen_path} already exists and is never edited once written; "
                         "pass --force only if you really mean to replace it")
    cfg = json.loads(Path(a.tuned).read_text(encoding="utf-8"))
    print(f"freeze: starting from {a.tuned} (hash of the tuned config: {fz.config_hash(cfg)[:8]})")

    # 1. The noise parameters, from image measurements on tuning frames only.
    print(f"fitting sigma_px and sigma_d on tuning frames (estimator: {a.noise_estimator})")
    nf = noisefit.fit_noise(cfg, data_root, frames_per_run=a.noise_frames,
                            estimator=a.noise_estimator)
    cfg = dict(cfg)
    # Rounded to 1e-4 px: the fit's own precision is nowhere near that, and a short literal
    # keeps the frozen config (and therefore its hash) reproducible from the printed number.
    cfg["sigma_px"] = round(nf["sigma_px"], 4)
    cfg["sigma_d"] = round(nf["sigma_d"], 4)
    # The estimator and the MAD lower bound are recorded IN the config (and so under its hash)
    # because the choice of estimator is a dated post-hoc deviation from the pre-registration
    # (svo.noise's docstring): the frozen config has to say which one it used. The VO reads
    # neither key; 1e-6 because the MAD values are of order 0.01 px.
    cfg["noise_estimator"] = nf["estimator"]
    cfg["sigma_px_mad"] = round(nf["sigma_px_mad"], 6)
    cfg["sigma_d_mad"] = round(nf["sigma_d_mad"], 6)

    # 2. Both covariance models on the tuning sequences, so k can be fitted on tuning windows.
    #    Model (b) is carried a SECOND time with the MAD sigmas (MAD_MODEL), so the same single
    #    pass reports model (b)'s k under both estimators: the headline needs to show what the
    #    estimator choice does, and this is where that number is made.
    sigma_mad = (cfg["sigma_px_mad"], cfg["sigma_d_mad"])
    if a.noise_estimator == "mad":
        sigma_mad = None                       # the MAD pair IS the frozen one; no diagnostic
    elif min(sigma_mad) <= 0.0:
        print(f"    MAD sigmas {sigma_mad} are not positive; skipping the {MAD_MODEL} "
              "diagnostic (its covariance would be singular)")
        sigma_mad = None
    window = int(cfg.get("nees_window", 10))
    models = MODELS + ((MAD_MODEL,) if sigma_mad is not None else ())
    pooled = {m: {"t": [], "r": []} for m in models}
    per_seq = {}
    for seq, frames in TUNING_RUNS:
        run = run_sequence(cfg, data_root, seq, frames, frozen_path=frozen_path,
                           preload=a.preload, sigma_mad=sigma_mad)
        recs = window_records(run, window)
        per_seq[seq] = {"n_windows": len(recs), "fallback_frames": run.fallback_count}
        for m in models:
            pooled[m]["t"] += [r[f"nees_t_{m}"] for r in recs]
            pooled[m]["r"] += [r[f"nees_r_{m}"] for r in recs]
        print(f"    {seq}: {len(recs)} usable windows, {run.fallback_count} fallback frames")

    k_t = {m: nees.fit_k(pooled[m]["t"], dof=3) for m in models}
    k_r = {m: nees.fit_k(pooled[m]["r"], dof=3) for m in models}
    cfg["k_t_fit"] = {m: round(k_t[m], 6) for m in models}
    # k_r is frozen alongside k_t even though rotation NEES is used only later: fitting it
    # later would mean choosing a parameter after the report data had been seen, which the
    # freeze exists to make impossible. The VO ignores both keys; only the hash notices them.
    cfg["k_r_fit"] = {m: round(k_r[m], 6) for m in models}
    for m in models:
        print(f"    model ({m}): k_t = {k_t[m]:.4f}, k_r = {k_r[m]:.4f}  "
              f"(from {len(pooled[m]['t'])} tuning windows)")
    if MAD_MODEL in k_t:
        print(f"    estimator headline: model (b) k_t = {k_t['b']:.4f} with the q90 sigmas "
              f"(sigma_px={cfg['sigma_px']}, sigma_d={cfg['sigma_d']}) vs {k_t[MAD_MODEL]:.4f} "
              f"with the MAD lower bound (sigma_px={cfg['sigma_px_mad']}, "
              f"sigma_d={cfg['sigma_d_mad']}); model (a) k_t = {k_t['a']:.4f}")

    # 3. Write the freeze. From here the hash is what report/long-drive are checked against.
    fz.write_frozen(cfg, frozen_path)
    chash = fz.config_hash(cfg)
    print(f"wrote {frozen_path}  hash {chash}")

    # 4. Log every number the fit produced.
    est = nf["estimator"]
    scale = ("q90(|residual - median|) / 1.6449" if est == "q90"
             else "1.4826 * median(|residual - median|)")
    deviation = ("; ESTIMATOR IS A DATED POST-HOC DEVIATION from the pre-registered MAD "
                 "(2026-06-12, see docs/DESIGN.md): the MAD measures the width of LK's "
                 "convergence spike (the backward pass starts at the forward answer), 0.016 px "
                 "against the 0.29 px "
                 "robust std of the LM reprojection residual on the same inliers; the MAD value "
                 "is logged beside this one as an explicit lower bound" if est == "q90" else "")
    rows = [
        _row("frozen-v1 noise fit", "sigma_px", cfg["sigma_px"],
             f"pixel noise: {scale} of the LK forward-backward residual / sqrt(2), on PnP "
             f"inlier tracks over {nf['n_frames']} tuning frames "
             f"({nf['n_track_samples']} tracks); fitted from image measurements, never from NEES"
             f"{deviation}", chash, "03+06+00", "tuning", outcome="baseline"),
        _row("frozen-v1 noise fit", "sigma_d", cfg["sigma_d"],
             f"disparity noise: {scale} of the left-right-left disparity difference / "
             f"sqrt(2) over {nf['n_frames']} tuning frames ({nf['n_disparity_samples']} stereo "
             f"matches); fitted from image measurements, never from NEES{deviation}",
             chash, "03+06+00", "tuning", outcome="baseline"),
        _row("frozen-v1 noise fit", "noise_fit_track_samples", nf["n_track_samples"],
             "number of inlier tracks the sigma_px fit used", chash, "03+06+00", "tuning",
             outcome="baseline"),
        _row("frozen-v1 noise fit", "noise_fit_disparity_samples", nf["n_disparity_samples"],
             "number of stereo matches the sigma_d fit used", chash, "03+06+00", "tuning",
             outcome="baseline"),
    ]
    # The pre-registered estimator's numbers and the bimodality evidence against it. Logged as
    # dead ends (standing rule: dead ends are logged too), each pointing at the value that
    # replaced it once that row has an id.
    bound_rows = [
        ("sigma_px_mad_lower_bound", nf["sigma_px_mad"], "sigma_px",
         "the PRE-REGISTERED MAD-based sigma_px / sqrt(2), kept as an explicit LOWER BOUND on "
         "the pixel noise: the forward-backward residual is bimodal, so the MAD reads LK's "
         "convergence spike rather than the error population"),
        ("sigma_d_mad_lower_bound", nf["sigma_d_mad"], "sigma_d",
         "the PRE-REGISTERED MAD-based sigma_d / sqrt(2), kept as an explicit LOWER BOUND on "
         "the disparity noise, for the same reason as sigma_px"),
        ("noise_fb_median_abs_px", nf["fb_median_abs_px"], "sigma_px",
         "EVIDENCE for the estimator deviation: median |forward-backward residual|; a unimodal "
         "residual would put this at about 0.67 of its q90"),
        ("noise_fb_q90_abs_px", nf["fb_q90_abs_px"], "sigma_px",
         "EVIDENCE: 90th percentile of |forward-backward residual| (the q90 estimator's input)"),
        ("noise_fb_gate_reject_share", nf["fb_gate_reject_share"], "sigma_px",
         "EVIDENCE: share of tracks the forward-backward gate REJECTED; the other mode of the "
         "residual distribution, invisible to any statistic computed on the survivors"),
        ("noise_disp_median_abs_px", nf["disp_median_abs_px"], "sigma_d",
         "EVIDENCE: median |left-right-left disparity difference|"),
        ("noise_disp_q90_abs_px", nf["disp_q90_abs_px"], "sigma_d",
         "EVIDENCE: 90th percentile of |left-right-left disparity difference|"),
    ]
    diag_rows = []
    for m in models:
        s_t = nees.summary(pooled[m]["t"], dof=3)
        s_r = nees.summary(pooled[m]["r"], dof=3)
        arm = f"frozen-v1 model ({m})"
        pre = f"tuning windows ({window}-frame, non-overlapping), model ({m}) = {MODEL_NAME[m]}"
        if m == MAD_MODEL:
            pre += (" -- DIAGNOSTIC: the same windows and the same inliers, model (b)'s formula "
                    "with the pre-registered MAD sigma lower bound instead of the frozen q90 "
                    "ones, so the headline can show what the estimator choice did")
        bucket = diag_rows if m == MAD_MODEL else rows
        bucket += [
            _row(arm, f"k_t_model_{m}", k_t[m],
                 f"{pre}: scale that puts the median translation NEES on the chi2_3 median; "
                 "1.0 would mean the covariance is already honest; fitted on tuning data only",
                 chash, "03+06+00", "tuning", outcome="baseline"),
            _row(arm, f"k_r_model_{m}", k_r[m],
                 f"{pre}: the same scale for ROTATION NEES, frozen now so the later rotation "
                 "check cannot choose it after seeing report data", chash, "03+06+00", "tuning",
                 outcome="baseline"),
            _row(arm, f"tuning_nees_t_mean_raw_model_{m}", s_t["mean"],
                 f"{pre}: mean raw translation NEES (chi2_3 expects 3.0)", chash,
                 "03+06+00", "tuning", outcome="baseline"),
            _row(arm, f"tuning_nees_t_median_raw_model_{m}", s_t["median"],
                 f"{pre}: median raw translation NEES (chi2_3 expects 2.366)", chash,
                 "03+06+00", "tuning", outcome="baseline"),
            _row(arm, f"tuning_nees_t_inside95_raw_model_{m}", s_t["inside95"],
                 f"{pre}: share of raw translation NEES inside the 95 % chi2_3 bounds "
                 f"[{s_t['lo']:.3f}, {s_t['hi']:.3f}]", chash, "03+06+00", "tuning",
                 outcome="baseline"),
            _row(arm, f"tuning_nees_r_median_raw_model_{m}", s_r["median"],
                 f"{pre}: median raw rotation NEES", chash, "03+06+00", "tuning",
                 outcome="baseline"),
            _row(arm, f"tuning_windows_model_{m}", s_t["n"],
                 f"{pre}: number of usable tuning windows (fallback-free)", chash,
                 "03+06+00", "tuning", outcome="baseline"),
        ]
    ids = _log(rows, "(noise fit + k)")
    by_metric = {r["metric"]: i for r, i in zip(rows, ids)}

    # The rejected estimator's rows go in second, so each can cite the row that replaced it as
    # its baseline (a dead end with no comparand is not evidence of anything).
    extra = [_row("frozen-v1 noise fit", metric, value, notes, chash, "03+06+00", "tuning",
                  outcome="dead-end", baseline=by_metric.get(against, ""))
             for metric, value, against, notes in bound_rows if np.isfinite(value)]
    for r in diag_rows:
        r["outcome"] = "dead-end"
        r["baseline_run_id"] = by_metric.get(
            r["metric"].replace(f"_model_{MAD_MODEL}", "_model_b"), "")
    _log(extra + diag_rows, "(MAD lower bound + bimodality evidence)")

    # 5. The gate run: 03 with the frozen config, through the normal runner.
    print("\ngate run: 03 with the frozen config")
    rc = runner.main(["--seq", "03", "--config", str(frozen_path), "--tag", "frozen-v1 gate",
                      "--outcome", "kept", "--data-root", str(data_root),
                      "--frozen", str(frozen_path), "--preload", a.preload,
                      "--baseline-run", a.baseline_run,
                      "--note", "gate run of the frozen config (plan: t_rel < 5 % on 03)"]
                     + (["--no-log"] if a.no_log else []))
    (REPO_ROOT / "results" / "noise_fit.json").write_text(
        json.dumps({"fit": nf, "k_t": k_t, "k_r": k_r, "config_hash": chash,
                    "noise_estimator": est, "tuning_windows": per_seq, "run_ids": by_metric},
                   indent=2, sort_keys=True), encoding="utf-8")
    return int(rc)


# ---------------------------------------------------------------------------------------
# report / long-drive: one sequence's full treatment
# ---------------------------------------------------------------------------------------

def report_sequence(cfg: dict, chash: str, data_root: Path, seq: str, a, arm: str,
                    frames=None) -> SeqRun:
    """Run one report sequence frozen and log everything the plan asks for it."""
    window = int(cfg.get("nees_window", 10))
    run = run_sequence(cfg, data_root, seq, frames, frozen_path=Path(a.frozen),
                       preload=a.preload)
    metrics = runner.evaluate_run(run.gt, run.poses, run.stats, run.fallback_count)
    recs = window_records(run, window)
    frames_label = run.frames_label
    note = a.note

    # --- trajectory metrics + per-stage runtime ------------------------------------------
    rows = [_row(arm, name, value, runner.NOTES[name] + (f"; {note}" if note else ""),
                 chash, seq, frames_label) for name, value in metrics.items()]
    rows += runtime_rows(run, arm, chash, note)
    rows.append(_row(arm, "windows_used", len(recs),
                     f"usable {window}-frame non-overlapping windows (every step measured and "
                     "with a covariance)" + (f"; {note}" if note else ""),
                     chash, seq, frames_label))
    rows.append(_row(arm, "windows_excluded_fallback",
                     len(nees.windows(len(run.rel_est), window)) - len(recs),
                     "windows dropped because they contained a fallback or otherwise "
                     "covariance-less step (excluded and counted)"
                     + (f"; {note}" if note else ""), chash, seq, frames_label))
    main_ids = _log(rows, f"({seq} trajectory + runtime)")
    run_ids = {r["metric"]: i for r, i in zip(rows, main_ids)}

    # --- B1 constant-velocity sanity line --------------------------------------------------
    runner.check_run(seq, cfg, frames=(run.start, run.stop), frozen_path=Path(a.frozen))
    b1 = run_b1(cfg, data_root, seq, (run.start, run.stop))
    _log([_row("B1", name, value,
               "constant-velocity sanity line: only the first frame pair is measured and that "
               "motion is repeated; shows how much per-frame measurement adds"
               + (f"; {note}" if note else ""), chash, seq, frames_label, outcome="baseline")
          for name, value in b1.items()], f"({seq} B1)")

    # --- NEES, both models ------------------------------------------------------------------
    rows = []
    fr = frame_records(run)
    for m in MODELS:
        arm_m = f"{arm} model ({m})"
        k_t = _k_value(cfg, "k_t_fit", m)
        raw = np.array([r[f"nees_t_{m}"] for r in recs], dtype=np.float64)
        scaled = raw / k_t if np.isfinite(k_t) and k_t > 0 else raw
        s_raw, s_cal = nees.summary(raw, 3), nees.summary(scaled, 3)
        pre = (f"{window}-frame non-overlapping window translation NEES (chi2_3), model ({m}) = "
               f"{MODEL_NAME[m]}")
        for stat in ("mean", "median", "inside95"):
            rows.append(_row(arm_m, f"nees_t_{stat}_raw_model_{m}", s_raw[stat],
                             f"{pre}, RAW (no k applied)" + (f"; {note}" if note else ""),
                             chash, seq, frames_label))
            rows.append(_row(arm_m, f"nees_t_{stat}_k_model_{m}", s_cal[stat],
                             f"{pre}, after dividing by the tuning-fitted k_t = {k_t:.4f}"
                             + (f"; {note}" if note else ""), chash, seq, frames_label))
        # The confirmatory test: share inside the 95 % bounds after k_t, with a
        # block-bootstrap CI over windows.
        if raw.size >= 2:
            flags = nees.inside95_flags(scaled, 3)
            lo, hi = ev.block_bootstrap_ci(flags, CI_BLOCK_WINDOWS, CI_RESAMPLES, CI_SEED)
            for bound, val in (("lo", lo), ("hi", hi)):
                rows.append(_row(arm_m, f"nees_t_inside95_k_ci_{bound}_model_{m}", val,
                                 f"{pre}: {bound} end of the 95 % block-bootstrap CI "
                                 f"({CI_RESAMPLES} resamples, {CI_BLOCK_WINDOWS}-window blocks) "
                                 "of the share inside the 95 % bounds after k_t -- this is the "
                                 "CONFIRMATORY test" + (f"; {note}" if note else ""),
                                 chash, seq, frames_label))
        # Frame-to-frame, labelled.
        s_f = nees.summary(fr[m]["t"], 3)
        for stat in ("mean", "median", "inside95"):
            rows.append(_row(arm_m, f"nees_t_f2f_{stat}_model_{m}", s_f[stat],
                             f"FRAME-TO-FRAME translation NEES (chi2_3), model ({m}); reported "
                             "alongside the windows and MORE EXPOSED TO GT NOISE, since one "
                             "10 Hz step is about 1 m" + (f"; {note}" if note else ""),
                             chash, seq, frames_label))
    _log(rows, f"({seq} NEES)")

    # --- descriptive per-bin NEES -------------------------------------------------------
    rows = []
    groups = bin_groups(recs)
    for group, labels in groups.items():
        for label in sorted(set(labels)):
            sel = np.array([l == label for l in labels])
            rows.append(_row(arm, f"bin_n_{group}_{label}", int(sel.sum()),
                             f"DESCRIPTIVE bin: number of windows with {group} = {label} "
                             "(bins come from ground truth and are used for grouping only)"
                             + (f"; {note}" if note else ""), chash, seq, frames_label))
            for m in MODELS:
                k_t = _k_value(cfg, "k_t_fit", m)
                v = np.array([r[f"nees_t_{m}"] for r in recs])[sel]
                v = v / k_t if np.isfinite(k_t) and k_t > 0 else v
                rows.append(_row(f"{arm} model ({m})",
                                 f"bin_nees_t_mean_{group}_{label}_model_{m}",
                                 float(np.mean(v)) if v.size else float("nan"),
                                 f"DESCRIPTIVE only: mean window translation NEES "
                                 f"after k_t for {group} = {label}, model ({m}); "
                                 + ("inlier depth is ours, not GT, and is labelled as such"
                                    if group == "inlier_depth" else "bin from GT")
                                 + (f"; {note}" if note else ""), chash, seq, frames_label))
    _log(rows, f"({seq} bins)")

    # --- GT noise floor, where the sequence has a stationary stretch --------------------
    rows = []
    floor, n_stat = gt_floor_for(run, "t")
    if floor is not None:
        rows.append(_row(arm, "gt_floor_stationary_frames", n_stat,
                         "length of the longest stationary GT stretch found from GT speed "
                         f"(< {STATIONARY_STEP_M} m/frame)" + (f"; {note}" if note else ""),
                         chash, seq, frames_label))
        for ax, name in enumerate("xyz"):
            rows.append(_row(arm, f"gt_floor_t{name}_m", floor[ax],
                             f"GT noise floor: std of GT relative translation along {name} over "
                             f"{n_stat} stationary frames, where the true motion is zero. "
                             "Whether OXTS smooths or clamps while stopped is UNVERIFIED"
                             + (f"; {note}" if note else ""), chash, seq, frames_label))
        for m in MODELS:
            pred = predicted_step_std(run, m, "t")
            ok = nees.testable(floor, pred)
            for ax, name in enumerate("xyz"):
                rows.append(_row(f"{arm} model ({m})", f"predicted_std_t{name}_m_model_{m}",
                                 pred[ax],
                                 f"median per-step predicted translation sigma along {name}, "
                                 f"model ({m}); the GT floor's comparand"
                                 + (f"; {note}" if note else ""), chash, seq, frames_label))
                rows.append(_row(f"{arm} model ({m})", f"testable_t{name}_model_{m}",
                                 1.0 if ok[ax] else 0.0,
                                 f"1 = the GT floor is below the predicted sigma on {name}, so a "
                                 f"NEES there measures the estimator; 0 = NOT TESTABLE ON KITTI "
                                 f"GT, model ({m})" + (f"; {note}" if note else ""),
                                 chash, seq, frames_label))
        _log(rows, f"({seq} GT floor)")

    write_run_folder(run, recs, Path(a.out), a.tag, metrics, chash, run_ids)
    return run


def _load_frozen(a):
    """The frozen config, or a hard stop. report/long-drive run with nothing else."""
    p = Path(a.frozen)
    if not p.is_file():
        raise SystemExit(f"no frozen config at {p}; run `python -m svo.batch freeze` first")
    blob = json.loads(p.read_text(encoding="utf-8"))
    cfg = blob["config"]
    chash = fz.config_hash(cfg)
    if chash != blob.get("hash"):
        raise SystemExit(f"{p} is internally inconsistent: stored hash {blob.get('hash')} "
                         f"but config hashes to {chash}")
    print(f"frozen config {p} (hash {chash[:12]}...), sigma_px={cfg['sigma_px']}, "
          f"sigma_d={cfg['sigma_d']}, k_t_fit={cfg.get('k_t_fit')}")
    return cfg, chash


# ---------------------------------------------------------------------------------------
# confound: the (a)-vs-(b) 2x2 (analysis A1, post-hoc 2026-06-12)
# ---------------------------------------------------------------------------------------

# Where the confound rows live in the ledger. The existing frozen rows sit on sequence
# "03+06+00" with frames "tuning"; these say so in one field so a reader of the sequence column
# alone can see that no report sequence was touched.
CONFOUND_SEQ_LABEL = "03+06+00 tuning"
CONFOUND_FRAMES_LABEL = "tuning"
# The rerun must REPRODUCE the frozen tuning fit, because the VO is deterministic and nothing
# about models (a) and (b) changed. These are the rows it has to land on.
CONFOUND_REPRO = {"a": "r270", "b": "r277"}
CONFOUND_REPRO_RTOL = 1e-6
CONFOUND_WHY = (
    "[post-hoc] A1: model (a) READS its noise scale off its own residuals while model (b) "
    "ASSERTS sigma_px, so (a) vs (b) changes the noise scale and the landmark term at once. "
    "This rerun adds the two missing corners on the same inliers and the same Jacobians: (a2) "
    "is model (b)'s code with zero point covariances at the frozen sigma_px, (b2) is model (b) "
    "at the step's own residual scale s. (a2) vs (b) and (a) vs (b2) each differ in the "
    "landmark term alone"
)


def _ledger_value(run_id: str, path: Path = None):
    """One existing ledger row's value as a float, or None. Read-only: nothing is rewritten."""
    p = Path(path) if path is not None else REPO_ROOT / CSV_PATH
    if not p.is_file():
        return None
    with p.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("run_id") == run_id:
                try:
                    return float(row["value"])
                except (TypeError, ValueError):
                    return None
    return None


def _parse_runs(spec):
    """["04:0:40"] -> [("04", (0, 40))]; empty -> the tuning runs. Only a smoke test passes one."""
    if not spec:
        return list(TUNING_RUNS)
    out = []
    for s in spec:
        parts = str(s).split(":")
        if len(parts) == 1:
            out.append((parts[0], None))
        elif len(parts) == 3:
            out.append((parts[0], (int(parts[1]), int(parts[2]))))
        else:
            raise SystemExit(f"--runs takes seq or seq:start:stop, got {s!r}")
    return out


def cmd_confound(a) -> int:
    """Rerun the frozen VO on the tuning sequences carrying all four corners of the 2x2.

    Nothing here chooses a parameter: the config is read from configs/frozen-v1.json and never
    written, and the data is the pre-registered tuning split only. The rerun's own job is first
    to reproduce k_t(a) and k_t(b); if it does not, the VO is not what it was and no number from
    it means anything, so it logs nothing and stops.
    """
    cfg, chash = _load_frozen(a)
    data_root = Path(a.data_root)
    window = int(cfg.get("nees_window", 10))
    runs = _parse_runs(a.runs)
    sigma_px = float(cfg["sigma_px"])

    pooled = {m: [] for m in CONFOUND_ALL}
    s_parts, per_seq = [], {}
    for seq, frames in runs:
        print(f"\n=== A1 confound rerun: {seq} {frames if frames else '(whole sequence)'} ===")
        run = run_sequence(cfg, data_root, seq, frames, frozen_path=Path(a.frozen),
                           preload=a.preload, confound=True)
        recs = window_records(run, window)
        metrics = runner.evaluate_run(run.gt, run.poses, run.stats, run.fallback_count)
        d = write_run_folder(run, recs, Path(a.out), a.tag, metrics, chash)
        for m in CONFOUND_ALL:
            pooled[m] += [r[f"nees_t_{m}"] for r in recs]
        s_seq = run.s_px[run.step_ok & np.isfinite(run.s_px)]
        s_parts.append(s_seq)
        per_seq[seq] = {"n_windows": len(recs), "fallback_frames": int(run.fallback_count),
                        "steps_with_covariance": int(run.step_ok.sum()),
                        "s_px_median": float(np.median(s_seq)) if s_seq.size else float("nan")}
        print(f"    {seq}: {len(recs)} usable windows, {run.fallback_count} fallback frames, "
              f"median s = {per_seq[seq]['s_px_median']:.4f} px -> {d}")

    k_t = {m: nees.fit_k(pooled[m], dof=3) for m in CONFOUND_ALL}
    s_all = np.concatenate(s_parts) if s_parts else np.zeros(0)
    s_median = float(np.median(s_all)) if s_all.size else float("nan")
    s_q90 = float(np.quantile(s_all, 0.9)) if s_all.size else float("nan")
    for m in CONFOUND_ALL:
        print(f"    model ({m}): k_t = {k_t[m]:.4f}  (from {len(pooled[m])} tuning windows)")
    print(f"    per-step residual scale s over {s_all.size} steps: median {s_median:.4f} px, "
          f"q90 {s_q90:.4f} px; the frozen sigma_px is {sigma_px}")

    # The reproduction gate, BEFORE anything is logged. A rerun that does not land on the frozen
    # k is not evidence about the confound, and a wrong row would become the one every later
    # check compares against, so it must never reach the ledger.
    drift = []
    for m, rid in CONFOUND_REPRO.items():
        ref = _ledger_value(rid)
        print(f"    reproduction: k_t_model_{m} = {k_t[m]!r}   ledger {rid} = {ref!r}")
        if ref is None or not abs(k_t[m] - ref) <= CONFOUND_REPRO_RTOL * abs(ref):
            drift.append(f"k_t_model_{m}: rerun {k_t[m]!r} vs {rid} {ref!r}")
    if drift:
        print("\nREPRODUCTION FAILED: the rerun does not reproduce the frozen tuning fit, so "
              "nothing was logged.")
        for line in drift:
            print(f"  - {line} (relative tolerance {CONFOUND_REPRO_RTOL})")
        return 3

    if a.no_log:
        print("\n--no-log: run folders written, nothing appended to the ledger")
        return 0

    note = CONFOUND_WHY + (f"; {a.note}" if a.note else "")

    def row(arm_model, metric, value, why, baseline="", outcome="kept"):
        arm = f"post-hoc A1 model ({arm_model})" if arm_model else "post-hoc A1 residual scale"
        return _row(arm, metric, value, f"{note}. {why}", chash, CONFOUND_SEQ_LABEL,
                    CONFOUND_FRAMES_LABEL, outcome=outcome, baseline=baseline)

    def k_why(m):
        return (f"scale that puts the median translation NEES of model ({m}) = {MODEL_NAME[m]} "
                f"on the chi2_3 median, over {len(pooled[m])} tuning windows ({window}-frame, "
                "non-overlapping, the same windows the freeze used); 1.0 would mean the "
                "covariance is already honest")

    # (a) and (b) first: they are reproductions, so they cite the frozen rows, and the two new
    # corners cite THEM (a2 is compared with b, b2 with a, because each such pair differs in the
    # landmark term alone).
    ids = _log([row(m, f"k_t_model_{m}", k_t[m], k_why(m) + f"; REPRODUCTION of {rid} on a "
                    "rerun of the frozen config, to a relative 1e-6", baseline=rid)
                for m, rid in (("a", CONFOUND_REPRO["a"]), ("b", CONFOUND_REPRO["b"]))],
               "(2x2: the reproduced corners)")
    base = dict(zip(("a", "b"), ids))
    ids2 = _log([row("a2", "k_t_model_a2", k_t["a2"], k_why("a2") + "; compared with model (b) "
                     f"({base['b']}): the pair differs ONLY in the landmark term",
                     baseline=base["b"]),
                 row("b2", "k_t_model_b2", k_t["b2"], k_why("b2") + "; compared with model (a) "
                     f"({base['a']}): the pair differs ONLY in the landmark term",
                     baseline=base["a"])],
                "(2x2: the two new corners)")
    base.update(zip(("a2", "b2"), ids2))

    scale_rows = [
        row(None, "residual_scale_px_median", s_median,
            f"median over {s_all.size} tuning steps of the per-step residual scale "
            "s = sqrt(r.r / (2N - 6)) that model (a) uses, on the final-LM inliers; the scale "
            f"model (b) asserts instead is sigma_px = {sigma_px}", outcome="baseline"),
        row(None, "residual_scale_px_q90", s_q90,
            f"90th percentile of the same {s_all.size} per-step residual scales; reported with "
            "the median because s varies over the sequence", outcome="baseline"),
    ]
    _log(scale_rows, "(residual scale)")

    _log([row(m, f"sigma_too_small_factor_model_{m}", float(np.sqrt(k_t[m])),
              f"sqrt(k_t) for model ({m}): the factor its predicted translation sigma is too "
              f"small by on tuning windows, i.e. how many times too narrow its error bars are",
              baseline=base[m])
          for m in CONFOUND_ALL], "(sqrt(k) per model)")

    (REPO_ROOT / "results" / "confound.json").write_text(
        json.dumps({"k_t": k_t, "residual_scale_px": {"median": s_median, "q90": s_q90,
                                                      "n_steps": int(s_all.size)},
                    "sigma_px_frozen": sigma_px, "config_hash": chash, "tag": a.tag,
                    "per_sequence": per_seq, "reproduces": CONFOUND_REPRO,
                    "run_ids": base}, indent=2, sort_keys=True), encoding="utf-8")
    return 0


def cmd_report(a) -> int:
    cfg, chash = _load_frozen(a)
    data_root = Path(a.data_root)
    seqs = list(a.seqs) if a.seqs else list(CORE_REPORT_SEQS) + list(STRESS_SEQS)
    for seq in seqs:
        kind = "core" if seq in CORE_REPORT_SEQS else "stress"
        print(f"\n=== report sequence {seq} ({kind}) ===")
        report_sequence(cfg, chash, data_root, seq, a, arm=f"frozen-v1 {kind}")
    return 0


# ---------------------------------------------------------------------------------------
# long-drive
# ---------------------------------------------------------------------------------------

def rotation_nees_rows(cfg, chash, run_like, seq, frames_label, arm, note, window, floor,
                       n_stat) -> list:
    """Rotation NEES (chi2_3) + k_r for one sequence, unless rotation is "not testable".

    `run_like` only needs .rel_est/.rel_gt/.step_ok/.S, so it works both on a fresh SeqRun and
    on one rebuilt from a previous run's step_cov.npz.
    """
    rows = []
    recs = window_records(run_like, window)
    for m in MODELS:
        arm_m = f"{arm} model ({m})"
        pred = predicted_step_std(run_like, m, "r")
        ok = nees.testable(floor, pred) if floor is not None else np.ones(3, bool)
        k_r = _k_value(cfg, "k_r_fit", m)
        raw = np.array([r[f"nees_r_{m}"] for r in recs], dtype=np.float64)
        scaled = raw / k_r if np.isfinite(k_r) and k_r > 0 else raw
        for ax, name in enumerate("xyz"):
            rows.append(_row(arm_m, f"testable_r{name}_model_{m}", 1.0 if ok[ax] else 0.0,
                             f"1 = the GT rotation floor ({'%.2e' % floor[ax] if floor is not None else 'n/a'} rad over "
                             f"{n_stat} stationary frames of 05/07) is below the predicted "
                             f"sigma_r along {name} ({pred[ax]:.2e} rad), so rotation NEES there "
                             f"measures the estimator; 0 = NOT TESTABLE ON KITTI GT"
                             + (f"; {note}" if note else ""), chash, seq, frames_label))
        if not ok.any():
            print(f"    model ({m}): rotation NOT TESTABLE on KITTI GT for {seq}; "
                  "NEES rows skipped by the plan's rule")
            continue
        s_raw, s_cal = nees.summary(raw, 3), nees.summary(scaled, 3)
        pre = (f"{window}-frame non-overlapping window ROTATION NEES (chi2_3), model ({m}) = "
               f"{MODEL_NAME[m]}")
        for stat in ("mean", "median", "inside95"):
            rows.append(_row(arm_m, f"nees_r_{stat}_raw_model_{m}", s_raw[stat],
                             f"{pre}, RAW" + (f"; {note}" if note else ""),
                             chash, seq, frames_label))
            rows.append(_row(arm_m, f"nees_r_{stat}_k_model_{m}", s_cal[stat],
                             f"{pre}, after dividing by the tuning-fitted k_r = {k_r:.4f}"
                             + (f"; {note}" if note else ""), chash, seq, frames_label))
        if raw.size >= 2:
            flags = nees.inside95_flags(scaled, 3)
            lo, hi = ev.block_bootstrap_ci(flags, CI_BLOCK_WINDOWS, CI_RESAMPLES, CI_SEED)
            for bound, val in (("lo", lo), ("hi", hi)):
                rows.append(_row(arm_m, f"nees_r_inside95_k_ci_{bound}_model_{m}", val,
                                 f"{pre}: {bound} end of the 95 % block-bootstrap CI of the "
                                 "share inside the 95 % bounds after k_r"
                                 + (f"; {note}" if note else ""), chash, seq, frames_label))
    return rows


def _rebuilt_run(cfg, data_root, seq, cached) -> SeqRun:
    """A SeqRun carrying only what the rotation NEES needs, from a cached step_cov.npz."""
    n = len(cached["poses"])
    gt = sio.load_poses(data_root / "poses" / f"{seq}.txt")[:n]
    return SeqRun(seq=seq, start=0, stop=n, cfg=cfg, poses=cached["poses"], gt=gt, stats=[],
                  fallback_count=0, step_ok=cached["step_ok"], S=cached["S"],
                  inlier_depth=cached["inlier_depth"], n_inliers=cached["n_inliers"],
                  s_px=cached.get("s_px"))


def cmd_long_drive(a) -> int:
    cfg, chash = _load_frozen(a)
    data_root = Path(a.data_root)
    window = int(cfg.get("nees_window", 10))

    if not a.skip_fetch:
        from svo import data as svodata
        print(f"fetching {' '.join(LONG_DRIVE_SEQS)} (frames + poses + calib via HTTP range reads)")
        svodata.fetch(seqs_extra=list(LONG_DRIVE_SEQS), root=data_root)

    # 1. The two extra sequences get the full report treatment.
    runs = {}
    for seq in LONG_DRIVE_SEQS:
        print(f"\n=== long-drive sequence {seq} ===")
        runs[seq] = report_sequence(cfg, chash, data_root, seq, a, arm="frozen-v1 long-drive")

    # 2. The rotation GT floor, from the stationary stretches of 05 and 07. This needs ground
    #    truth only, so it costs no VO pass; it is the same rule the translation floor uses.
    from scipy.spatial.transform import Rotation
    floors, n_stat_total = [], 0
    for seq in GT_FLOOR_SEQS:
        gt = sio.load_poses(data_root / "poses" / f"{seq}.txt")
        rel = sio.relative(gt)
        st = nees.stationary_runs(rel, STATIONARY_STEP_M, STATIONARY_MIN_LEN)
        if not st:
            continue
        s, e = st[0]
        floors.append(Rotation.from_matrix(rel[s:e, :3, :3]).as_rotvec())
        n_stat_total += e - s
    floor = nees.gt_floor(np.concatenate(floors)) if floors else None
    rows = []
    if floor is not None:
        for ax, name in enumerate("xyz"):
            rows.append(_row("frozen-v1 long-drive", f"gt_floor_r{name}_rad", floor[ax],
                             f"GT ROTATION noise floor: std of the GT relative rotvec along "
                             f"{name} over {n_stat_total} stationary frames pooled from 05 and "
                             "07, where the true motion is zero. OXTS behaviour while stopped "
                             "is UNVERIFIED" + (f"; {a.note}" if a.note else ""),
                             chash, "05+07", "stationary", outcome="baseline"))
        _log(rows, "(rotation GT floor)")

    # 3. Rotation NEES for EVERY sequence. Sequences `report` already ran are reloaded from
    #    their step_cov.npz; anything missing is re-run (deterministically, so the two agree).
    all_seqs = list(CORE_REPORT_SEQS) + list(STRESS_SEQS) + list(LONG_DRIVE_SEQS)
    for seq in all_seqs:
        print(f"\n--- rotation NEES: {seq} ---")
        run_like = runs.get(seq)
        if run_like is None:
            left, _ = runner.sequence_frames(data_root, seq)
            cached = load_step_cov(Path(a.out), seq, 0, len(left), a.tag)
            run_like = (_rebuilt_run(cfg, data_root, seq, cached) if cached is not None
                        else run_sequence(cfg, data_root, seq, None, frozen_path=Path(a.frozen),
                                          preload=a.preload))
            print(f"    {'reloaded step_cov.npz' if cached is not None else 're-ran the VO'}")
        kind = ("long-drive" if seq in LONG_DRIVE_SEQS
                else "core" if seq in CORE_REPORT_SEQS else "stress")
        _log(rotation_nees_rows(cfg, chash, run_like, seq, run_like.frames_label,
                                f"frozen-v1 {kind}", a.note, window, floor, n_stat_total),
             f"({seq} rotation NEES)")
    return 0


# ---------------------------------------------------------------------------------------
# floor: the A3 GT noise floor and one testability rule, at window scale (post-hoc 2026-06-12)
# ---------------------------------------------------------------------------------------

def _window_gt_floor(data_root: Path, seqs, window: int, max_step_m: float, min_len: int):
    """The GT floor (floor_t, floor_r), pooled over `seqs`, from ground truth ALONE: no VO pass.
    -> (floor_t, floor_r, n_stationary_frames); floor_t/floor_r are NaN if nothing qualifies.
    """
    e_parts, n_stat = [], 0
    for seq in seqs:
        gt = sio.load_poses(Path(data_root) / "poses" / f"{seq}.txt")
        rel = sio.relative(gt)
        runs = nees.stationary_runs(rel, max_step_m, min_len)
        n_stat += sum(b - a for a, b in runs)
        e_parts.append(nees.window_errors(rel, runs, window))
    e = np.concatenate(e_parts, axis=0) if e_parts else np.zeros((0, 6))
    if len(e) < 2:
        return np.full(3, np.nan), np.full(3, np.nan), n_stat
    return np.std(e[:, 3:], axis=0, ddof=1), np.std(e[:, :3], axis=0, ddof=1), n_stat


def cmd_floor(a) -> int:
    """A3 (post-hoc, 2026-06-12): the GT noise floor and one testability rule, both re-estimated
    at WINDOW scale. Reads ONLY saved report run folders (step_cov.npz's S_a/S_b,
    nees_windows.csv) and ground truth; it never runs the VO.
    """
    cfg, chash = _load_frozen(a)
    data_root = Path(a.data_root)
    out_root = Path(a.out)
    window = int(cfg.get("nees_window", 10))
    run_dirs = discover_report_run_dirs(out_root, a.tag)
    if not run_dirs:
        raise SystemExit(f"no `<seq>_<start>-<stop>_{a.tag}` run folders under {out_root}; "
                         "run `report`/`long-drive` first")

    # 1. The floor itself: strict stationary stretches first; the old 5 cm rule stands in, as an
    #    explicit INFLATED upper bound, only if no strict stretch is long enough for one window.
    floor_t, floor_r, n_strict = _window_gt_floor(data_root, GT_FLOOR_SEQS, window,
                                                   STRICT_STATIONARY_STEP_M,
                                                   STRICT_STATIONARY_MIN_LEN)
    inflated = not np.isfinite(floor_t).all()
    if inflated:
        print(f"    no strict (< {STRICT_STATIONARY_STEP_M} m) stationary stretch gives a full "
              f"{window}-frame window over {FLOOR_SEQ_LABEL}; falling back to the old "
              f"{STATIONARY_STEP_M} m rule as an INFLATED upper bound on the floor")
        floor_t, floor_r, n_strict = _window_gt_floor(data_root, GT_FLOOR_SEQS, window,
                                                       STATIONARY_STEP_M, STATIONARY_MIN_LEN)
    if not np.isfinite(floor_t).all():
        raise SystemExit(f"no stationary GT stretch at all (strict or the {STATIONARY_STEP_M} m "
                         f"fallback) gives a full {window}-frame window over {FLOOR_SEQ_LABEL}")
    note_floor = FLOOR_WHY + ("; INFLATED: no strict stretch existed, so this is an upper bound "
                              "on the floor, not the floor itself" if inflated else "")

    floor_rows = [_row("post-hoc A3 GT floor", "stationary_frames_strict", float(n_strict),
                       note_floor, chash, FLOOR_SEQ_LABEL, "stationary")]
    for ax, name in enumerate("xyz"):
        floor_rows.append(_row("post-hoc A3 GT floor", f"gt_floor_w_t{name}_m", floor_t[ax],
                               f"{note_floor}: per-axis std of the composed {window}-step GT "
                               f"translation along {name}, over every window inside a "
                               "stationary GT stretch", chash, FLOOR_SEQ_LABEL, "stationary"))
        floor_rows.append(_row("post-hoc A3 GT floor", f"gt_floor_w_r{name}_rad", floor_r[ax],
                               f"{note_floor}: the same, for the composed GT rotation",
                               chash, FLOOR_SEQ_LABEL, "stationary"))
    _log(floor_rows, "(A3 GT floor)")

    # 2. Per report sequence x model x axis: testability at window scale, from saved covariances.
    for seq in sorted(run_dirs):
        start, stop = run_dirs[seq]
        cached = load_step_cov(out_root, seq, start, stop, a.tag)
        if cached is None or not {"a", "b"} <= set(cached["S"]):
            print(f"    {seq}: no step_cov.npz with S_a/S_b under {out_root}; skipped")
            continue
        run_like = _rebuilt_run(cfg, data_root, seq, cached)
        recs = window_records(run_like, window)
        if not recs:
            print(f"    {seq}: no usable window (every one has a fallback step); skipped")
            continue
        frames_label = run_like.frames_label
        csv_recs = load_nees_windows_csv(
            out_root / f"{seq}_{start}-{stop}_{a.tag.replace(' ', '-')}")

        rows = []
        for m in MODELS:
            arm_m = f"post-hoc A3 model ({m})"
            k_t, k_r = _k_value(cfg, "k_t_fit", m), _k_value(cfg, "k_r_fit", m)
            pred_t = np.median(np.array([r[f"pred_std_t_{m}"] for r in recs]), axis=0)
            pred_r = np.median(np.array([r[f"pred_std_r_{m}"] for r in recs]), axis=0)
            ok_t = (nees.testable_scaled(floor_t, pred_t, k_t) if np.isfinite(k_t)
                   else np.zeros(3, bool))
            ok_r = (nees.testable_scaled(floor_r, pred_r, k_r) if np.isfinite(k_r)
                   else np.zeros(3, bool))
            for ax, name in enumerate("xyz"):
                rows.append(_row(arm_m, f"testable_w_t{name}_model_{m}",
                                 1.0 if ok_t[ax] else 0.0,
                                 f"{FLOOR_WHY}: 1 = the window GT floor is below "
                                 f"sqrt(k_t) x predicted window sigma along {name}, "
                                 f"model ({m}); 0 = NOT TESTABLE ON KITTI GT",
                                 chash, seq, frames_label))
                rows.append(_row(arm_m, f"testable_w_r{name}_model_{m}",
                                 1.0 if ok_r[ax] else 0.0,
                                 f"{FLOOR_WHY}: the same rule for rotation along {name}",
                                 chash, seq, frames_label))
                ratio = (float(np.sqrt(k_t) * pred_t[ax] / floor_t[ax])
                        if floor_t[ax] > 0 else float("inf"))
                rows.append(_row(arm_m, f"floor_ratio_w_t{name}_model_{m}", ratio,
                                 f"{FLOOR_WHY}: sqrt(k_t) x predicted window sigma / GT floor "
                                 f"along {name}, model ({m}); > 1 means testable",
                                 chash, seq, frames_label))
            if ok_r.all():
                raw_r = np.array([r[f"nees_r_{m}"] for r in csv_recs], dtype=np.float64)
                scaled_r = raw_r / k_r if np.isfinite(k_r) and k_r > 0 else raw_r
                s = nees.summary(scaled_r, dof=3)
                rows.append(_row(arm_m, f"nees_r_median_k_model_{m}", s["median"],
                                 f"[post-hoc] A3: {window}-frame window ROTATION NEES median "
                                 "after k_r, from nees_windows.csv; reported because all three "
                                 "rotation axes are testable at window scale (A3; otherwise "
                                 "not reported)", chash, seq, frames_label))
                rows.append(_row(arm_m, f"nees_r_inside95_k_model_{m}", s["inside95"],
                                 f"[post-hoc] A3: {window}-frame window ROTATION NEES share "
                                 "inside the 95 % chi2_3 bounds after k_r, from "
                                 "nees_windows.csv", chash, seq, frames_label))
        _log(rows, f"({seq} A3 window testability)")
    return 0


# ---------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m svo.batch")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--data-root", default=str(runner.DEFAULT_DATA_ROOT))
        p.add_argument("--frozen", default=str(FROZEN_PATH))
        p.add_argument("--out", default=str(runner.DEFAULT_OUT))
        p.add_argument("--tag", default="frozen-v1")
        p.add_argument("--preload", default="auto", choices=["auto", "on", "off"])
        p.add_argument("--note", default="", help="appended to every logged row's notes")
        return p

    f = common(sub.add_parser("freeze", help="fit noise + k, write configs/frozen-v1.json, "
                                             "then run 03 as the gate run"))
    f.add_argument("--tuned", default=str(TUNED_PATH))
    f.add_argument("--noise-frames", type=int, default=noisefit.FRAMES_PER_RUN,
                   help="frames sampled per tuning run for the noise fit")
    f.add_argument("--noise-estimator", default=noisefit.DEFAULT_ESTIMATOR,
                   choices=list(noisefit.ESTIMATORS),
                   help="robust scale for both residuals: q90 (the project's, 2026-06-12, see "
                        "docs/DESIGN.md) or mad (pre-registered, reported as a lower bound either "
                        "way)")
    f.add_argument("--baseline-run", default="", help="run_id the gate run is compared against")
    f.add_argument("--force", action="store_true",
                   help="replace an existing frozen config (normally never allowed)")
    f.add_argument("--no-log", action="store_true", help="skip the gate run's experiments rows")

    r = common(sub.add_parser("report", help="05, 07, 09, 10 (core) + 01 (stress), frozen only"))
    r.add_argument("--seqs", nargs="*", default=None,
                   help="override the sequence list (still frozen-config only)")

    j = common(sub.add_parser("long-drive", help="fetch 02 + 08, run them frozen, rotation NEES"))
    j.add_argument("--skip-fetch", action="store_true",
                   help="assume 02 and 08 are already on disk")

    c = common(sub.add_parser("confound", help="A1: rerun the tuning sequences with all four "
                                               "corners of the (a)-vs-(b) 2x2"))
    c.set_defaults(tag="posthoc-tuning")
    c.add_argument("--runs", nargs="*", default=None, metavar="SEQ[:START:STOP]",
                   help="override the tuning run list; only a smoke test passes one (the real "
                        "rerun is 03, 06 and 00[0:1500), read from svo.tune.TUNING_RUNS)")
    c.add_argument("--no-log", action="store_true",
                   help="write the run folders but append nothing to the ledger")

    common(sub.add_parser("floor", help="A3: the GT noise floor and one testability rule at "
                                        "window scale, from saved report run folders only"))
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    cv2.setNumThreads(1)
    return {"freeze": cmd_freeze, "report": cmd_report, "long-drive": cmd_long_drive,
            "confound": cmd_confound, "floor": cmd_floor}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
