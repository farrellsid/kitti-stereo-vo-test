"""Fitting sigma_px and sigma_d from image measurements on TUNING frames only.

Model (b) needs two numbers: the pixel noise of a track (sigma_px) and the noise of a stereo
disparity (sigma_d). Both are measured from the images themselves, with the SAME front end the
VO uses, never by tuning the NEES:

- sigma_px: the forward-backward residual of the Lucas-Kanade track t -> t+1 -> t, on the
  points that ended up as PnP inliers. Tracking there and back measures the same noise twice,
  so the residual's std is sqrt(2) sigma_px; a robust std is used because a few mis-tracks
  would otherwise set the number.
- sigma_d: the left-right-left disparity consistency of the stereo match. Matching L -> R and
  then R -> L gives two independent estimates of the same disparity, so the difference
  x_left - x_left_back has std sqrt(2) sigma_d.

Fitting sigma_d so that model (b)'s NEES came out calibrated was explicitly REJECTED: it would force (b) to look honest on tuning data by construction and k_t would
then measure nothing. These numbers are therefore an input to the research question, not an
output of it, and they go into the frozen config (so they are covered by its hash).

DEVIATION FROM THE PRE-REGISTRATION (2026-06-12; evidenced, dated, not silent)
--------------------------------------------------------------------------------
The plan prescribed the MAD as the robust scale of both residuals. Measured on KITTI 04 it
gives sigma_px = 0.016 px and sigma_d = 0.041 px, roughly 15x below the robust std of the LM
reprojection residual that the very same inliers leave behind (0.29 px, RMS 0.41 px). The
cause is mechanical: OpenCV's backward LK pass is initialised AT the forward pass's answer and
re-minimises the same windowed SSD objective, so a converged track's forward-backward residual
is ~0 by construction. The residual distribution is therefore bimodal - median |fb| 0.019 px
while 29.5 % of tracks fail the 0.98 px forward-backward gate, and the same for L->R->L
disparity (median 0.053 px, q90 1.76 px) - and the MAD reads the width of LK's convergence
spike (lk_eps = 0.01), not the width of the error population. The residual is a mis-track
DETECTOR, not a noise gauge.

The resolution (2026-06-12, see docs/DESIGN.md):
keep the two prescribed MEASUREMENTS exactly as pre-registered, but take the robust scale from the
upper tail instead of the middle - q90(|residual - median|) / 1.6449, which is the std of a
Gaussian read off its 90th percentile - and keep the MAD-based numbers reported alongside as
an explicit LOWER BOUND. Both are logged, both go into the frozen config, and the README
headline shows model (b)'s k under BOTH estimators so a reader sees what the choice bought.

This is the right order of magnitude, not an unbiased estimate: with roughly 70 % of the mass
in the convergence spike, the 90th percentile of the mixture sits near the 67th percentile of
the real population, so q90/1.6449 still recovers only about 0.6 sigma of it. That is exactly
why the MAD stays in the table as a bound rather than being dropped.
"""
from pathlib import Path

import cv2
import numpy as np

from svo import io as sio
from svo.run import read_gray, sequence_frames
from svo.tune import TUNING_RUNS
from svo.vo import ClassicalFrontEnd, default_config, estimate_motion, pixels, triangulate

# 1.4826 = 1 / Phi^-1(0.75): makes the median absolute deviation an estimator of the std of a
# Gaussian. 1.6449 = Phi^-1(0.95): for x ~ N(0, s) the 90th percentile of |x| is 1.6449 s, so
# q90(|x|) / 1.6449 is the same kind of estimator read off the tail instead of the middle.
MAD_TO_STD = 1.4826
Q90_TO_STD = 1.6449

# "q90" is the project's estimator since 2026-06-12 (see the module docstring); "mad"
# is the pre-registered one, kept so every fit reports it as an explicit lower bound.
ESTIMATORS = ("q90", "mad")
DEFAULT_ESTIMATOR = "q90"

# Frames sampled per tuning run. Each sample costs one detection, two stereo LK passes, two
# temporal LK passes and one PnP (~60 ms), and the estimate is a robust spread over tens of
# thousands of points, so more frames buy precision we do not need.
FRAMES_PER_RUN = 60


def _finite(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    return x[np.isfinite(x)]


def mad_std(x) -> float:
    """MAD-based std: 1.4826 * median(|x - median(x)|). NaN for an empty sample.

    The pre-registered estimator. On these residuals it measures the width of LK's convergence
    spike rather than the error population, so it is reported as a LOWER BOUND (module
    docstring); it is still the right answer for any unimodal residual, which is why it stays.
    """
    x = _finite(x)
    if x.size == 0:
        return float("nan")
    return float(MAD_TO_STD * np.median(np.abs(x - np.median(x))))


def q90_std(x) -> float:
    """Tail-based robust std: q90(|x - median(x)|) / 1.6449. NaN for an empty sample.

    Centred on the median, exactly like mad_std, so the two estimators differ ONLY in which
    quantile of |x - median| they read (0.5 vs 0.9). The design decision called for
    q90(|residual|); centring is the same number here (the residuals' medians are 0.019 px and
    0.053 px against q90s of order 1 px) and it keeps a systematic L->R->L bias, which would be
    a calibration error rather than noise, out of the noise estimate.
    """
    x = _finite(x)
    if x.size == 0:
        return float("nan")
    return float(np.quantile(np.abs(x - np.median(x)), 0.90) / Q90_TO_STD)


def robust_std(x, estimator: str = DEFAULT_ESTIMATOR) -> float:
    """q90_std (default) or mad_std of x. -> float."""
    if estimator not in ESTIMATORS:
        raise ValueError(f"estimator must be one of {ESTIMATORS}, got {estimator!r}")
    return q90_std(x) if estimator == "q90" else mad_std(x)


def _lk(front_end, img_a, img_b, pts, width):
    """One LK pass with the front end's own parameters. -> (pts_b (N,2), status (N,) bool)."""
    pts = np.ascontiguousarray(np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2))
    p, st, _ = cv2.calcOpticalFlowPyrLK(img_a, img_b, pts, None,
                                        **front_end.lk_params(width))
    p = p.reshape(-1, 2)
    return p, st.reshape(-1).astype(bool) & np.isfinite(p).all(axis=1)


def frame_samples(front_end, cfg, K, baseline, img_l, img_r, img_l_next) -> dict:
    """The raw noise measurements of ONE stereo frame (and its successor).

    -> {"fb": (M, 2) forward-backward track residuals of the PnP inliers,
        "disp": (P,) left-right-left disparity differences of the depth-gated matches,
        "n_gate_tested": tracks that reached the forward-backward gate,
        "n_gate_failed": how many of those the gate rejected}

    The two counters are the bimodality evidence behind the estimator deviation (module
    docstring): "fb" can only contain residuals the gate PASSED, so the share it rejects is the
    only place the other mode of the distribution is visible.
    """
    h, w = img_l.shape[:2]
    pts = front_end.detect(img_l)
    out = {"fb": np.zeros((0, 2)), "disp": np.zeros(0),
           "n_gate_tested": 0, "n_gate_failed": 0}
    if len(pts) == 0:
        return out

    # --- sigma_d: match L -> R, then the same tracker R -> L -------------------------------
    pts_r, ok_lr = front_end.match_stereo(img_l, img_r, pts)
    back, ok_rl = _lk(front_end, img_r, img_l, pts_r, w)
    d_fwd = pts[:, 0] - pts_r[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        Z = K[0, 0] * float(baseline) / d_fwd
    gate = (ok_lr & ok_rl
            & (Z >= float(cfg["min_depth_m"])) & (Z <= float(cfg["max_depth_m"])))
    # x_left - x_left_back: the disparity measured L->R minus the one measured R->L, which share
    # the right-image point and so difference out everything except the two matches' own noise.
    out["disp"] = (pts[gate, 0] - back[gate, 0]).astype(np.float64)

    # --- sigma_px: track the gated points t -> t+1 -> t, keep the PnP inliers ---------------
    X = triangulate(pts[ok_lr], pts_r[ok_lr], K, baseline)
    keep = (X[:, 2] >= float(cfg["min_depth_m"])) & (X[:, 2] <= float(cfg["max_depth_m"]))
    pts_g, X = pts[ok_lr][keep], X[keep]
    if len(pts_g) == 0:
        return out

    p1, ok_f = _lk(front_end, img_l, img_l_next, pts_g, w)
    p0b, ok_b = _lk(front_end, img_l_next, img_l, p1, w)
    fb = (p0b - pts_g).astype(np.float64)
    reached = (ok_f & ok_b
               & (p1[:, 0] >= 0) & (p1[:, 0] <= w - 1)
               & (p1[:, 1] >= 0) & (p1[:, 1] <= h - 1))
    passes = np.linalg.norm(fb, axis=1) <= pixels(cfg["fb_tol_frac"], w)
    out["n_gate_tested"] = int(reached.sum())
    out["n_gate_failed"] = int((reached & ~passes).sum())
    tracked = reached & passes
    if tracked.sum() < 6:
        return out
    res = estimate_motion(X[tracked], p1[tracked], K, cfg, width=w)
    if res.ok:
        out["fb"] = fb[tracked][res.inliers]
    return out


def fit_noise(cfg: dict = None, data_root="data", runs=TUNING_RUNS,
              frames_per_run: int = FRAMES_PER_RUN, verbose: bool = True,
              estimator: str = DEFAULT_ESTIMATOR) -> dict:
    """Fit sigma_px and sigma_d on tuning frames. -> dict with BOTH estimators' values.

    `runs` is a sequence of (seq, frames) pairs; the default is the project's tuning split
    (03, 06 and 00[0:1500)). Frames are sampled at a uniform stride across each run so the fit
    sees the whole sequence (city, road, speed) rather than its first minute.

    `estimator` selects which pair is reported as "sigma_px"/"sigma_d" (the one that goes into
    the frozen config); the other pair is always present as sigma_*_q90 / sigma_*_mad, as are
    the bimodality diagnostics that justify the default (module docstring).
    """
    if estimator not in ESTIMATORS:
        raise ValueError(f"estimator must be one of {ESTIMATORS}, got {estimator!r}")
    cfg = default_config() if cfg is None else cfg
    data_root = Path(data_root)
    front_end = ClassicalFrontEnd(cfg)

    fb, disp, n_frames = [], [], 0
    n_gate_tested = n_gate_failed = 0
    for seq, frames in runs:
        left, right = sequence_frames(data_root, seq)
        start, stop = (0, len(left)) if frames is None else frames
        # stop - 1: every sample needs the NEXT left frame too.
        idx = np.unique(np.linspace(start, stop - 2, frames_per_run).round().astype(int))
        calib = sio.load_calib(data_root / "sequences" / seq / "calib.txt")
        for k in idx:
            s = frame_samples(front_end, cfg, calib.K, calib.baseline,
                              read_gray(left[k]), read_gray(right[k]), read_gray(left[k + 1]))
            fb.append(s["fb"])
            disp.append(s["disp"])
            n_gate_tested += s["n_gate_tested"]
            n_gate_failed += s["n_gate_failed"]
            n_frames += 1
        if verbose:
            print(f"  noise fit: {seq} sampled {len(idx)} frames")

    fb = np.concatenate(fb) if fb else np.zeros((0, 2))
    disp = np.concatenate(disp) if disp else np.zeros(0)
    if fb.size == 0 or disp.size == 0:
        raise RuntimeError("noise fit collected no samples; check the data root and the config")

    # The forward-backward residual is the sum of two independent track errors, and the
    # left-right-left disparity difference of two independent match errors: both carry
    # sqrt(2) times the single-measurement noise. u and v are pooled, which is exactly the
    # isotropic assumption cov.stereo_point_cov makes about sigma_px.
    fb1d = fb.reshape(-1)
    out = {
        "estimator": estimator,
        "sigma_px_q90": float(q90_std(fb1d) / np.sqrt(2.0)),
        "sigma_d_q90": float(q90_std(disp) / np.sqrt(2.0)),
        "sigma_px_mad": float(mad_std(fb1d) / np.sqrt(2.0)),
        "sigma_d_mad": float(mad_std(disp) / np.sqrt(2.0)),
        "n_frames": int(n_frames),
        "n_track_samples": int(fb.shape[0]),
        "n_disparity_samples": int(disp.size),
        # The evidence for the estimator deviation, re-measured by every fit rather than quoted:
        # a unimodal residual would have median |.| near 0.6745 of its q90 and an fb gate that
        # rejects almost nothing.
        "fb_median_abs_px": float(np.median(np.abs(fb1d))),
        "fb_q90_abs_px": float(np.quantile(np.abs(fb1d), 0.90)),
        "disp_median_abs_px": float(np.median(np.abs(disp))),
        "disp_q90_abs_px": float(np.quantile(np.abs(disp), 0.90)),
        "fb_gate_tested": int(n_gate_tested),
        "fb_gate_reject_share": (float(n_gate_failed / n_gate_tested)
                                 if n_gate_tested else float("nan")),
    }
    out["sigma_px"] = out[f"sigma_px_{estimator}"]
    out["sigma_d"] = out[f"sigma_d_{estimator}"]
    if verbose:
        print(f"  sigma_px = {out['sigma_px']:.4f} px  [{estimator}]  (MAD lower bound "
              f"{out['sigma_px_mad']:.4f} px; from {out['n_track_samples']} inlier tracks over "
              f"{n_frames} frames)")
        print(f"  sigma_d  = {out['sigma_d']:.4f} px  [{estimator}]  (MAD lower bound "
              f"{out['sigma_d_mad']:.4f} px; from {out['n_disparity_samples']} stereo matches)")
        print(f"  bimodality: median |fb| {out['fb_median_abs_px']:.4f} px vs q90 "
              f"{out['fb_q90_abs_px']:.4f} px; the forward-backward gate rejected "
              f"{100.0 * out['fb_gate_reject_share']:.1f} % of {out['fb_gate_tested']} tracks")
    return out
