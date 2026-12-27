"""Monte-Carlo validation of both covariance models, BEFORE any KITTI NEES.

Two experiments, both on synthetic scenes with KITTI intrinsics and baseline, so the truth is
known exactly and the only thing under test is the covariance formula:

(i) ONE step, 500 LM solves. Noisy stereo observations (sigma_d on the disparity, sigma_px on
    the left pixels) give noisy landmarks; noisy t+1 pixels give the reprojection target. The
    predicted Sigma of each model is compared with the empirical covariance of the pose error.
    Reported as the trace ratio empirical/predicted (1.0 = honest, > 1 = overconfident) and as
    the mean/median translation NEES.

(ii) A 10-frame CHAIN with shared images: the same landmarks are observed by consecutive steps,
     so frame t's pixel noise enters step t-1 (as its target pixels) and step t (through the
     triangulated landmarks) at once. svo.nees.compose_cov treats steps as independent, so this
     measures the SIZE AND SIGN of that violation: the shared noise enters the two steps with
     opposite sign, so their errors can partly cancel and the independent composition can
     OVERSTATE the window covariance rather than understate it. A control run with
     independent noise for every step's target pixels is included: its ratio should sit at 1,
     which is what makes the shared-image number interpretable.

(iii) The RE-DETECTION sweep (design decision of 2026-06-12: report the bound AND run the intermediate
      case). (ii)'s two cases are the extremes of one knob, and the real VO sits between them:
      it re-detects corners in every frame, so the pixel a frame contributes as step t-1's LK
      target and the pixel it contributes as step t's triangulation source are two DIFFERENT
      measurements of the same scene point in the same image - correlated by the image's own
      noise, not identical and not independent. So the frame's two roles get two noise draws
      correlated at rho, and rho is swept over {0, 0.25, 0.5, 0.75, 1.0}: rho = 1 is (ii)'s
      shared case, rho = 0 its independent control. Every rho uses the SAME seed, so the draws
      are identical across the sweep and only the mixing changes.

Both numbers go to results/experiments.csv with sequence "synthetic". The independence
violation is REPORTED, not hidden: if it is large, the claim's wording changes, which
is a design decision, not this script's.

    python scripts/monte_carlo.py [--cases single window rho] [--trials 500] [--sigma-px 0.5]
                                 [--sigma-d 0.5] [--no-log]

--cases selects which experiments run and which rows are logged; results/monte_carlo.json is
MERGED rather than overwritten, so re-running one case does not orphan the others' run ids.
"""
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from scipy.spatial.transform import Rotation

from svo import cov, nees
from svo.experiments import CSV_PATH, log_run
from svo.vo import refine_motion, triangulate

# KITTI odometry 00-02 left gray camera (the same numbers tests/acceptance/test_cov.py pins).
FX = FY = 718.856
CX, CY = 607.1928, 185.2157
BASELINE = 386.1448 / 718.856
K = np.array([[FX, 0.0, CX], [0.0, FY, CY], [0.0, 0.0, 1.0]])
WIDTH, HEIGHT = 1241, 376

# A typical KITTI step at ~10 Hz on a road: 1 m forward with a 1 degree yaw.
STEP_YAW_DEG = 1.0
STEP_TRANSLATION = (0.05, 0.01, 1.0)

JSON_PATH = REPO_ROOT / "results" / "monte_carlo.json"


def step_motion() -> np.ndarray:
    """T_t_{t+1} for one synthetic step."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("y", STEP_YAW_DEG, degrees=True).as_matrix()
    T[:3, 3] = STEP_TRANSLATION
    return T


def visible(X) -> np.ndarray:
    """Points that project inside the image with positive depth."""
    X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
    uv = cov.project(X, K)
    return ((X[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < WIDTH)
            & (uv[:, 1] >= 0) & (uv[:, 1] < HEIGHT))


def scene(rng, n=250, z=(5.0, 60.0)) -> np.ndarray:
    """A landmark cloud in the camera frame at t, roughly a road corridor."""
    return np.column_stack([rng.uniform(-15.0, 15.0, n),
                            rng.uniform(-2.0, 2.0, n),
                            rng.uniform(z[0], z[1], n)])


def observe(rng, X_true, sigma_px, sigma_d):
    """Noisy stereo measurement of X_true. -> (uv, disparity, triangulated points)."""
    uv = cov.project(X_true, K) + rng.normal(0.0, sigma_px, (len(X_true), 2))
    d = cov.disparity_from_depth(X_true[:, 2], K, BASELINE) + rng.normal(0.0, sigma_d, len(X_true))
    X = triangulate(uv, uv - np.column_stack([d, np.zeros_like(d)]), K, BASELINE)
    return uv, d, X


def model_b_cov(X_true, T, sigma_px, sigma_d) -> np.ndarray:
    """Model (b)'s predicted Sigma at the true geometry (no noise realisation involved)."""
    uv = cov.project(X_true, K)
    d = cov.disparity_from_depth(X_true[:, 2], K, BASELINE)
    Sp = cov.stereo_point_covs(uv, d, K, BASELINE, sigma_px, sigma_d)
    return cov.cov_landmark_aware(X_true, T, K, Sp, sigma_px)


# ---------------------------------------------------------------------------------------
# (i) one step
# ---------------------------------------------------------------------------------------

def single_step(trials: int, sigma_px: float, sigma_d: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    T = step_motion()
    X = scene(rng)
    X = X[visible(X) & visible(cov.to_next_frame(T, X))]
    p1_true = cov.project(cov.to_next_frame(T, X), K)

    errs, Sa_each, nees_a, nees_b = [], [], [], []
    Sb = model_b_cov(X, T, sigma_px, sigma_d)
    for _ in range(trials):
        _, _, Xn = observe(rng, X, sigma_px, sigma_d)
        p1n = p1_true + rng.normal(0.0, sigma_px, p1_true.shape)
        Te = refine_motion(Xn, p1n, K, T)
        e = cov.pose_error(T, Te)
        errs.append(e)
        # Model (a) is computed exactly as the VO computes it: on the noisy landmarks, at the
        # estimated pose, with the residuals that solve actually left behind.
        J = cov.reprojection_jacobian(Xn, Te, K)
        Sa_i = cov.cov_reprojection(J, cov.reprojection_residuals(Xn, p1n, Te, K))
        Sa_each.append(Sa_i)
        nees_a.append(nees.nees(e[3:], Sa_i[3:, 3:]))
        nees_b.append(nees.nees(e[3:], Sb[3:, 3:]))

    errs = np.array(errs)
    emp = np.cov(errs.T)
    Sa = np.mean(Sa_each, axis=0)
    out = {
        "n_points": int(len(X)), "trials": int(trials),
        "sigma_px": sigma_px, "sigma_d": sigma_d,
        "trace_ratio_t_a": float(np.trace(emp[3:, 3:]) / np.trace(Sa[3:, 3:])),
        "trace_ratio_t_b": float(np.trace(emp[3:, 3:]) / np.trace(Sb[3:, 3:])),
        "trace_ratio_r_a": float(np.trace(emp[:3, :3]) / np.trace(Sa[:3, :3])),
        "trace_ratio_r_b": float(np.trace(emp[:3, :3]) / np.trace(Sb[:3, :3])),
        "nees_t_mean_a": float(np.mean(nees_a)), "nees_t_median_a": float(np.median(nees_a)),
        "nees_t_mean_b": float(np.mean(nees_b)), "nees_t_median_b": float(np.median(nees_b)),
        "empirical_std_t_m": [float(x) for x in np.sqrt(np.diag(emp)[3:])],
        "predicted_std_t_a_m": [float(x) for x in np.sqrt(np.diag(Sa)[3:])],
        "predicted_std_t_b_m": [float(x) for x in np.sqrt(np.diag(Sb)[3:])],
    }
    return out


# ---------------------------------------------------------------------------------------
# (ii) a 10-frame chain
# ---------------------------------------------------------------------------------------

def chain(trials: int, sigma_px: float, sigma_d: float, seed: int, steps: int = 10,
          shared: bool = True) -> dict:
    """One synthetic window. shared=True reuses frame t's measurement in both of its steps."""
    rng = np.random.default_rng(seed)
    T = step_motion()
    X0 = scene(rng, n=300, z=(15.0, 60.0))

    # The same physical landmarks are tracked through the whole window: X_frames[t] is the cloud
    # in the camera frame at t. Keep only those visible in every frame, so each step sees the
    # same scene and the sharing is maximal and unambiguous.
    X_frames = [X0]
    for _ in range(steps):
        X_frames.append(cov.to_next_frame(T, X_frames[-1]))
    keep = np.ones(len(X0), bool)
    for Xf in X_frames:
        keep &= visible(Xf)
    X_frames = [Xf[keep] for Xf in X_frames]

    rel_true = np.tile(T, (steps, 1, 1))
    S_steps = np.stack([model_b_cov(X_frames[t], T, sigma_px, sigma_d) for t in range(steps)])
    T_win_true, S_win = nees.compose_cov(rel_true, S_steps)

    errs, nees_t = [], []
    for _ in range(trials):
        obs = [observe(rng, Xf, sigma_px, sigma_d) for Xf in X_frames]
        rel_est = np.empty((steps, 4, 4))
        for t in range(steps):
            if shared:
                p1 = obs[t + 1][0]                        # frame t+1's own measured pixels
            else:
                p1 = (cov.project(X_frames[t + 1], K)
                      + rng.normal(0.0, sigma_px, (len(X_frames[t + 1]), 2)))
            rel_est[t] = refine_motion(obs[t][2], p1, K, T)
        errs.append(cov.pose_error(nees.compose(rel_est), T_win_true))
        nees_t.append(nees.nees(errs[-1][3:], S_win[3:, 3:]))

    emp = np.cov(np.array(errs).T)
    return {
        "n_points": int(keep.sum()), "trials": int(trials), "steps": int(steps),
        "shared_images": bool(shared), "rho": 1.0 if shared else 0.0,
        "trace_ratio_t": float(np.trace(emp[3:, 3:]) / np.trace(S_win[3:, 3:])),
        "trace_ratio_r": float(np.trace(emp[:3, :3]) / np.trace(S_win[:3, :3])),
        "nees_t_mean": float(np.mean(nees_t)), "nees_t_median": float(np.median(nees_t)),
        "empirical_std_t_m": [float(x) for x in np.sqrt(np.diag(emp)[3:])],
        "predicted_std_t_m": [float(x) for x in np.sqrt(np.diag(S_win)[3:])],
    }


# ---------------------------------------------------------------------------------------
# (iii) the re-detection sweep: the frame's two roles, correlated at rho
# ---------------------------------------------------------------------------------------

def chain_rho(trials: int, sigma_px: float, sigma_d: float, seed: int, steps: int = 10,
              rho: float = 1.0) -> dict:
    """chain() with the sharing turned into a knob. rho = 1 is shared, rho = 0 independent.

    Every frame draws TWO pixel-noise fields: eps_a, which goes into the stereo measurement it
    is triangulated from (its role as a step's source), and eps_t = rho eps_a +
    sqrt(1 - rho^2) eps_c, which goes into the pixels the previous step aims at (its role as
    that step's target). corr(eps_a, eps_t) = rho by construction, and both are N(0, sigma_px),
    so rho is the only thing that changes across the sweep. eps_c is drawn even at rho = 1 so
    the random stream - and therefore every realisation of the scene's noise - is identical for
    every rho: the sweep is PAIRED, and a difference between two rho values is the knob, not
    Monte-Carlo scatter.
    """
    rng = np.random.default_rng(seed)
    T = step_motion()
    X0 = scene(rng, n=300, z=(15.0, 60.0))

    X_frames = [X0]
    for _ in range(steps):
        X_frames.append(cov.to_next_frame(T, X_frames[-1]))
    keep = np.ones(len(X0), bool)
    for Xf in X_frames:
        keep &= visible(Xf)
    X_frames = [Xf[keep] for Xf in X_frames]

    rel_true = np.tile(T, (steps, 1, 1))
    S_steps = np.stack([model_b_cov(X_frames[t], T, sigma_px, sigma_d) for t in range(steps)])
    T_win_true, S_win = nees.compose_cov(rel_true, S_steps)

    uv_true = [cov.project(Xf, K) for Xf in X_frames]
    d_true = [cov.disparity_from_depth(Xf[:, 2], K, BASELINE) for Xf in X_frames]
    w_shared = float(rho)
    w_fresh = float(np.sqrt(max(0.0, 1.0 - float(rho) ** 2)))

    errs, nees_t = [], []
    for _ in range(trials):
        X_tri, p_target = [], []
        for t in range(steps + 1):
            eps_a = rng.normal(0.0, sigma_px, uv_true[t].shape)
            eps_d = rng.normal(0.0, sigma_d, len(d_true[t]))
            eps_c = rng.normal(0.0, sigma_px, uv_true[t].shape)
            uv = uv_true[t] + eps_a
            d = d_true[t] + eps_d
            X_tri.append(triangulate(uv, uv - np.column_stack([d, np.zeros_like(d)]),
                                     K, BASELINE))
            p_target.append(uv_true[t] + w_shared * eps_a + w_fresh * eps_c)
        rel_est = np.empty((steps, 4, 4))
        for t in range(steps):
            rel_est[t] = refine_motion(X_tri[t], p_target[t + 1], K, T)
        errs.append(cov.pose_error(nees.compose(rel_est), T_win_true))
        nees_t.append(nees.nees(errs[-1][3:], S_win[3:, 3:]))

    emp = np.cov(np.array(errs).T)
    return {
        "rho": float(rho), "n_points": int(keep.sum()), "trials": int(trials),
        "steps": int(steps),
        "trace_ratio_t": float(np.trace(emp[3:, 3:]) / np.trace(S_win[3:, 3:])),
        "trace_ratio_r": float(np.trace(emp[:3, :3]) / np.trace(S_win[:3, :3])),
        "nees_t_mean": float(np.mean(nees_t)), "nees_t_median": float(np.median(nees_t)),
        "empirical_std_t_m": [float(x) for x in np.sqrt(np.diag(emp)[3:])],
        "predicted_std_t_m": [float(x) for x in np.sqrt(np.diag(S_win)[3:])],
    }


# ---------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------

def rows_for(one: dict, shared: dict, indep: dict, note: str, sweep=None,
             sigma_px: float = None, sigma_d: float = None):
    """Every number above, one experiments.csv row each (sequence "synthetic").

    Each of `one`, (`shared`, `indep`) and `sweep` may be None: --cases decides which
    experiments ran, and only those get rows.
    """
    sigma_px = one["sigma_px"] if sigma_px is None else sigma_px
    sigma_d = one["sigma_d"] if sigma_d is None else sigma_d
    tag = (f"sigma_px={sigma_px} px, sigma_d={sigma_d} px, "
           f"{one['trials'] if one else 0} trials, {one['n_points'] if one else 0} synthetic "
           f"landmarks with KITTI intrinsics/baseline")
    rows = []

    def add(arm, metric, value, notes):
        rows.append({"arm": arm, "metric": metric, "value": float(value),
                     "baseline_run_id": "", "outcome": "baseline",
                     "notes": notes + (f"; {note}" if note else ""),
                     "config_hash": "", "sequence": "synthetic", "frames": ""})

    for model in ("a", "b") if one else ():
        name = ("reprojection-only" if model == "a" else "landmark-aware")
        add(f"monte-carlo model ({model})", f"mc_trace_ratio_t_model_{model}",
            one[f"trace_ratio_t_{model}"],
            f"single-step Monte-Carlo: empirical / predicted TRANSLATION covariance trace for "
            f"model ({model}) ({name}); 1.0 = honest, > 1 = overconfident; {tag}")
        add(f"monte-carlo model ({model})", f"mc_trace_ratio_r_model_{model}",
            one[f"trace_ratio_r_{model}"],
            f"single-step Monte-Carlo: empirical / predicted ROTATION covariance trace for "
            f"model ({model}) ({name}); {tag}")
        add(f"monte-carlo model ({model})", f"mc_nees_t_mean_model_{model}",
            one[f"nees_t_mean_{model}"],
            f"single-step Monte-Carlo: mean translation NEES for model ({model}) ({name}); "
            f"chi2_3 expects 3.0; {tag}")
        add(f"monte-carlo model ({model})", f"mc_nees_t_median_model_{model}",
            one[f"nees_t_median_{model}"],
            f"single-step Monte-Carlo: median translation NEES for model ({model}) ({name}); "
            f"chi2_3 expects 2.366; {tag}")

    for label, res in ((("shared_images", shared), ("independent_images", indep))
                       if shared is not None else ()):
        what = ("the same landmarks observed by consecutive steps (the real VO's situation)"
                if res["shared_images"] else
                "independent noise for every step's target pixels (control: compose_cov's "
                "independence assumption actually holds here)")
        add("monte-carlo window independence", f"mc_window_trace_ratio_t_{label}",
            res["trace_ratio_t"],
            f"{res['steps']}-step window Monte-Carlo with {what}: empirical / compose_cov "
            f"TRANSLATION covariance trace; > 1 means the independence assumption UNDERSTATES "
            f"the window covariance, < 1 that it OVERSTATES it (consecutive steps share a "
            f"frame's pixel noise with opposite sign, so their errors partly cancel); "
            f"{res['trials']} trials, "
            f"{res['n_points']} landmarks, sigma_px={sigma_px} px, "
            f"sigma_d={sigma_d} px")
        add("monte-carlo window independence", f"mc_window_nees_t_mean_{label}",
            res["nees_t_mean"],
            f"{res['steps']}-step window Monte-Carlo with {what}: mean window translation "
            f"NEES against compose_cov's Sigma (chi2_3 expects 3.0)")

    for res in (sweep or []):
        rho = res["rho"]
        lab = f"rho{round(rho * 100):03d}"
        what = (f"a frame's two roles (step t-1's LK target pixels, step t's triangulation "
                f"source) given two pixel-noise draws correlated at rho = {rho:.2f}"
                + (" -- identical draws, i.e. the shared-image extreme" if rho == 1.0 else
                   " -- independent draws, i.e. the re-detection control" if rho == 0.0 else
                   " -- the intermediate case the real VO sits in, since it re-detects corners "
                   "every frame and the two measurements share only the image's own noise"))
        add("monte-carlo re-detection sweep", f"mc_window_trace_ratio_t_{lab}",
            res["trace_ratio_t"],
            f"{res['steps']}-step window Monte-Carlo with {what}: empirical / compose_cov "
            f"TRANSLATION covariance trace; > 1 means the independence assumption UNDERSTATES "
            f"the window covariance, < 1 that it OVERSTATES it (so 1 / this number is the "
            f"factor by which window NEES flatters both models); PAIRED sweep -- every rho uses "
            f"the same seed and therefore the same noise draws; {res['trials']} trials, "
            f"{res['n_points']} landmarks, sigma_px={sigma_px} px, sigma_d={sigma_d} px")
        add("monte-carlo re-detection sweep", f"mc_window_nees_t_mean_{lab}",
            res["nees_t_mean"],
            f"{res['steps']}-step window Monte-Carlo with {what}: mean window translation NEES "
            f"against compose_cov's Sigma (chi2_3 expects 3.0)")
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python scripts/monte_carlo.py")
    ap.add_argument("--trials", type=int, default=500)
    ap.add_argument("--chain-trials", type=int, default=500)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--sigma-px", type=float, default=0.5)
    ap.add_argument("--sigma-d", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--cases", nargs="+", default=["single", "window", "rho"],
                    choices=["single", "window", "rho"],
                    help="which experiments to run and log; monte_carlo.json is merged")
    ap.add_argument("--rho", nargs="+", type=float, default=[0.0, 0.25, 0.5, 0.75, 1.0],
                    help="correlation between a frame's two noise draws (case iii)")
    ap.add_argument("--rho-trials", type=int, default=500)
    ap.add_argument("--note", default="")
    ap.add_argument("--no-log", action="store_true")
    a = ap.parse_args(argv)

    one = shared = indep = None
    sweep = []
    if "single" in a.cases:
        print(f"(i) single step: {a.trials} LM solves, sigma_px={a.sigma_px}, "
              f"sigma_d={a.sigma_d}")
        one = single_step(a.trials, a.sigma_px, a.sigma_d, a.seed)
        print(f"    model (a) translation trace ratio (empirical/predicted): "
              f"{one['trace_ratio_t_a']:.3f}   mean NEES {one['nees_t_mean_a']:.3f}")
        print(f"    model (b) translation trace ratio (empirical/predicted): "
              f"{one['trace_ratio_t_b']:.3f}   mean NEES {one['nees_t_mean_b']:.3f}")

    if "window" in a.cases:
        print(f"(ii) {a.steps}-step chain: {a.chain_trials} trials, shared images")
        shared = chain(a.chain_trials, a.sigma_px, a.sigma_d, a.seed + 1, steps=a.steps,
                       shared=True)
        indep = chain(a.chain_trials, a.sigma_px, a.sigma_d, a.seed + 2, steps=a.steps,
                      shared=False)
        print(f"    shared images      : window translation trace ratio "
              f"{shared['trace_ratio_t']:.3f}  mean NEES {shared['nees_t_mean']:.3f}")
        print(f"    independent control: window translation trace ratio "
              f"{indep['trace_ratio_t']:.3f}  mean NEES {indep['nees_t_mean']:.3f}")

    if "rho" in a.cases:
        print(f"(iii) re-detection sweep: rho in {a.rho}, {a.rho_trials} trials each, "
              f"{a.steps}-step windows, paired (one seed for the whole sweep)")
        for rho in a.rho:
            res = chain_rho(a.rho_trials, a.sigma_px, a.sigma_d, a.seed + 3, steps=a.steps,
                            rho=rho)
            sweep.append(res)
            print(f"    rho = {rho:.2f}: window translation trace ratio "
                  f"{res['trace_ratio_t']:.3f} (independence overstates the covariance "
                  f"{1.0 / res['trace_ratio_t']:.2f}x)  mean NEES {res['nees_t_mean']:.3f}")

    rows = rows_for(one, shared, indep, a.note, sweep=sweep,
                    sigma_px=a.sigma_px, sigma_d=a.sigma_d)
    run_ids = []
    if not a.no_log and rows:
        run_ids = log_run(rows, path=REPO_ROOT / CSV_PATH)
        print(f"\nlogged {len(run_ids)} rows ({run_ids[0]}..{run_ids[-1]}) -> {CSV_PATH}")

    if a.no_log:
        # --no-log is a dry run: the JSON is the companion of the logged rows (it stores their
        # run ids), so writing it without them would leave un-citable numbers behind.
        print("--no-log: nothing logged and results/monte_carlo.json left untouched")
        return 0

    # Merge, never overwrite: a re-run of one case must not orphan the run ids of the others.
    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    blob = (json.loads(JSON_PATH.read_text(encoding="utf-8")) if JSON_PATH.is_file() else {})
    fresh = {"single_step": one, "window_shared_images": shared,
             "window_independent_images": indep,
             "redetection_sweep": sweep if sweep else None}
    blob.update({k: v for k, v in fresh.items() if v is not None})
    ids = dict(blob.get("run_ids") or {})
    ids.update({r["metric"]: rid for r, rid in zip(rows, run_ids or [""] * len(rows))})
    blob["run_ids"] = ids
    JSON_PATH.write_text(json.dumps(blob, indent=2, sort_keys=True), encoding="utf-8")
    print(f"details: {JSON_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
