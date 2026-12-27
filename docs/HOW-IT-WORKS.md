# How it works

This walks through the pipeline for someone who knows linear algebra and probability but
hasn't built a visual odometry (VO) system before. Each section names the file and function
that implements it, so you can jump straight to the code. The research question (is the VO's
own uncertainty estimate honest?) comes up in the last three sections. Everything before that
is the estimator the question is about.

## 0. The problem in one sentence

A stereo camera pair takes two pictures per instant, `height` pixels tall, from two lenses a
known `baseline` apart. Between two instants `t` and `t+1`, the vehicle moved by some unknown
rigid transform `T_t_{t+1}` (rotation + translation, an element of SE(3)). The system has to
estimate that transform at every frame and chain the estimates into a trajectory, with no GPS
and no map, only pixels.

## 1. Data and calibration (`svo/data.py`, `svo/io.py`)

KITTI publishes stereo image pairs, ground-truth poses and a calibration file per driving
sequence. `svo/data.py`'s `fetch`/`verify` pull only the files this project needs out of the
public archive with HTTP range reads (the archive is 23 GB; this project uses about a quarter of
it), and pin every downloaded byte by sha256 in `MANIFEST.json`. `svo/io.py`'s `load_calib` turns
the calibration text file into a `Calib` dataclass: a 3x3 intrinsic matrix `K` (focal lengths
`fx`, `fy` and principal point `cx`, `cy`) and a `baseline` in metres, derived from the KITTI
projection matrices `P0`/`P1`. `load_poses` turns the ground-truth file into an `(N, 4, 4)`
array of camera-to-world matrices `T_w_i`. The repo uses one convention everywhere: poses are
camera-to-world, `relative()` computes `T_i_{i+1} = inv(T_w_i) @ T_w_{i+1}`, and `chain()` is
the exact inverse, `T_w_{i+1} = T_w_i @ T_i_{i+1}`.

## 2. Detecting features (`svo/vo.py`, `ClassicalFrontEnd.detect`)

On every frame the left image is cut into a 6x16 grid of buckets (6 rows x 16 columns,
`cfg["bucket_grid"]`, frozen in `configs/frozen-v1.json`), and Shi-Tomasi corners
(`cv2.goodFeaturesToTrack`) are found separately *inside each bucket*, capped at
`max_per_bucket` (12, same file). Shi-Tomasi's score is the smaller eigenvalue of the local
image-gradient structure tensor. That is the same quantity that decides whether the matcher in
the next two stages can track a patch at all, so detection and tracking agree on what
"trackable" means. Running the detector per bucket instead of once over the whole image is how
weakly textured regions (sky, a blank wall) still get points. A single global threshold would be
set by the most strongly textured region in the image and return nothing anywhere else.

## 3. Stereo matching and triangulation (`ClassicalFrontEnd.match_stereo`, `svo.vo.triangulate`)

Each detected left-image point is matched into the right image with pyramidal Lucas-Kanade
optical flow (`cv2.calcOpticalFlowPyrLK`). The next section uses the same primitive for tracking
across time, so there is only one algorithm to explain. A match is kept only if it fits the
rectified-pair geometry: the rows must line up (`|y_left - y_right|` under a tolerance) and the
disparity `x_left - x_right` must be positive. `triangulate` then turns `(u, v, disparity)` into
a 3D point in the left camera's frame with the closed-form pinhole-stereo relations `Z = fx *
baseline / disparity`, `X = (u - cx) * Z / fx`, `Y = (v - cy) * Z / fy`. `Y` uses the left
image's row only, not an average of the two rows, because that is the exact parameterisation the
covariance model in §8 differentiates (and the one `docs/derivations.md`'s
triangulation-Jacobian derivation works through). Points outside a depth gate of 4-60 m
(`min_depth_m` / `max_depth_m`, frozen in `configs/frozen-v1.json`) are dropped. The near limit
comes from what a 4-level LK pyramid can search (a 2 m point has about 193 px of disparity,
further than the matcher looks), and the far limit is where one pixel of disparity error already
costs several metres of depth.

## 4. Tracking across time (`ClassicalFrontEnd.track`)

The 3D points that passed the gate in the previous frame are tracked into the current left
image, again with pyramidal LK, this time with a forward-backward consistency check. Each point
is tracked forward (frame `t` to `t+1`) and then backward (`t+1` back to `t`), and if it doesn't
land close to where it started, the track is dropped. §9's noise fit reuses this measurement,
since a forward-backward residual that is zero up to noise tells you how precisely the track's
pixel location is known.

## 5. Solving for the motion: PnP-RANSAC + LM refine (`svo.vo.estimate_motion`, `refine_motion`)

At this point there are two things that should agree: the previous frame's gated 3D points
`X_t`, and their tracked 2D locations in the current image `p_{t+1}`. Finding the rigid
transform that best explains this correspondence is the Perspective-n-Point (PnP) problem.
`estimate_motion` calls `cv2.solvePnPRansac` with the EPnP solver inside a RANSAC loop (minimal
sets of 5 points per hypothesis, 200 iterations, 99.9% confidence) to throw out outlier tracks
(a passing car, a mis-track). It then runs Levenberg-Marquardt (`cv2.solvePnPRefineLM`) on the
RANSAC inliers to polish the pose, recomputes the inlier set against the refined pose, and
refines once more if that changed anything. So the result's `.inliers` mask is always exactly the
point set the final LM pass used. That matters later, because the covariance models in §8 are
built on the points actually used and not on the RANSAC hypothesis's guess at them.
`MotionResult.T` is `T_t_{t+1}`: the pose of the camera at `t+1` as seen from the camera at `t`,
which is the relative motion `svo.io.chain` expects.

## 6. Building the trajectory, with a fallback (`VisualOdometry.process`/`.update`)

`VisualOdometry` runs stages 2-5 once per frame and composes the motions:
`T_w_current = T_w_current @ T_t_{t+1}`. If a frame's PnP-RANSAC finds fewer than
`n_min_inliers` (default 30) inliers, `.update` falls back to repeating the last successful
motion (constant velocity) instead of trusting a degenerate solve. `fallback_count` counts how
often this happens and is reported with every run. Features are re-detected from scratch every
frame instead of being tracked through a persistent map. The window covariance composition in
§10 assumes each per-frame motion is independent of the others, and real data contradicts that
assumption: the measured window-to-frame-to-frame NEES ratio is far above what independent
composition predicts (see README.md "For the technical reader" and `docs/DESIGN.md`'s
window-independence entry).

## 7. Measuring drift (`svo/evaluate.py`)

Once a whole sequence has been chained into an estimated trajectory, `segment_errors` applies
the KITTI devkit's segment rule. For each start frame (every 10 frames) and each target length
(100-800 m), it finds the first frame whose ground-truth distance along the path is strictly
greater than `start + length`, and computes the pose error between what the estimate says
happened over that segment and what the ground truth says happened. `kitti_metrics` turns a list
of segment errors into the two headline numbers: `t_rel` (mean translation error as a percentage
of segment length) and `r_rel` (mean rotation error in degrees per 100 m). `ate` computes
absolute trajectory error after rigidly aligning the estimate to the ground truth, either by the
first pose only (`align="origin"`, the headline, because aligning the whole trajectory would
hide an early heading error inside the alignment) or over the whole trajectory (`align="se3"`,
secondary). `rpe` computes relative pose error at a fixed frame offset. `block_bootstrap_ci`
gives a confidence interval for any of these by resampling contiguous blocks instead of
individual frames, since consecutive errors are not independent.

## 8. Two models of "how sure are we?" (`svo/cov.py`)

Every PnP-RANSAC + LM solve leaves a residual that should say how certain the resulting pose is.
This project compares two ways of turning that into a 6x6 covariance in SE(3) tangent space
(`[rotation; translation]`):

- Model (a), reprojection-only (`cov_reprojection`), is the textbook least-squares covariance,
  `Sigma_a = s^2 * (J^T J)^-1`, where `J` is the Jacobian of 2D reprojection error with respect
  to the pose and `s^2` is the residual variance. It treats the 3D landmarks `X_t` as exact and
  puts all the leftover error on pixel noise. That is the assumption under test.
- Model (b), landmark-aware (`cov_landmark_aware`, `stereo_point_cov`), gives each triangulated
  point its own uncertainty by propagating pixel noise (`sigma_px`) and disparity noise
  (`sigma_d`) through the triangulation formula in §3. This is a 3x3 Jacobian, and since `Z`
  depends on disparity as `1/d`, depth variance grows with `Z^4`. The per-point 3x3 covariance
  is pushed forward into an extra 2x2 pixel covariance for each point, which down-weights far
  (low-disparity, high-uncertainty) points in the pose solve's weighted least squares,
  `Sigma_b = (J^T W J)^-1`.

With zero landmark uncertainty, model (b) collapses to model (a)'s mathematical form, except that
the noise scale is asserted up front instead of read off the residuals. So comparing (a) and (b)
directly mixes up two things: whether triangulation noise is modelled (the research question),
and what pixel-noise scale each model is given. README.md "For the technical reader" reports a
controlled 2x2 that holds the scale fixed and toggles only the landmark term (model (a2)/(b2),
`svo.batch confound`). `cov_landmark_aware(X, T, K, 0, sigma_px)` is model (b)'s code with the
landmark term zeroed out, at model (b)'s own asserted scale, and the same code at model (a)'s own
per-step residual scale gives the other corner. This project treats that 2x2, and not the raw
(a)-vs-(b) comparison, as the honest answer to "does modelling triangulation noise help".

## 9. Measuring the two noise numbers model (b) needs (`svo/noise.py`)

Model (b) needs `sigma_px` (pixel tracking noise) and `sigma_d` (disparity noise) as real
numbers measured from images, not assumed ones. `fit_noise` measures both on tuning frames only,
from the same forward-backward LK residual (§4) and left-right-left disparity consistency (§3)
the VO already computes. It uses a robust scale (the 90th percentile of the absolute residual,
scaled to a Gaussian-equivalent sigma) instead of the median absolute deviation the plan
originally prescribed. The MAD turned out to measure the width of LK's own convergence tolerance
and not the true error population. That deviation is dated, backed by evidence, and recorded in
this module's docstring and in the README. Both estimators are always computed and logged, so
anyone can audit the change.

## 10. Is the covariance honest? NEES (`svo/nees.py`)

The normalised estimation error squared, `NEES = e^T Sigma^-1 e` (`nees.nees`), is the standard
way to check whether a predicted covariance matches reality. If `Sigma` is honest and the error
is Gaussian, translation NEES (3 degrees of freedom) should follow a chi-squared distribution
with mean 3. This project doesn't test single-step NEES directly, because single steps are noisy
and correlated with GT noise. Instead it composes 10 consecutive relative motions into
non-overlapping windows (`nees.windows`, `compose_cov`) and propagates each step's own covariance
through one numerical Jacobian of the whole window composition. A single scale factor `k` per
model (`fit_k`) is fitted on tuning windows only and then divided out of report-sequence NEES,
so the confirmatory test ("is the covariance calibrated?") never sees report data during
fitting. A GT noise floor (`gt_floor`, `nees.testable_scaled`) checks whether KITTI's own ground
truth is quiet enough on its stationary stretches to test a given component at all. If the
predicted sigma is already below the floor, a test would measure the ground truth's noise and
not the estimator's, so the result is reported as "not testable" instead of as a number.

Post-hoc, 2026-06-12 (a dated deviation from the original rule): the floor and the prediction
are now compared at the same scale. The original rule compared the floor against the unscaled
per-step sigma, which put every translation `testable_t*` row at 0 even though translation NEES
was reported anyway (the old rows are kept and cited in README.md "For the technical reader").
The corrected rule compares both at window scale instead: testable iff
`floor_window_axis < sqrt(k) * predicted_window_sigma_axis` (`nees.testable_scaled`). The floor
itself is re-estimated on a strictly stationary GT stretch (step < 5 mm, at least 11 frames,
pooled over sequences 05 and 07: `nees.stationary_runs`, `nees.window_floor`) instead of the
original 5 cm stretch. Under this rule, translation and, for the first time, rotation (where all
three axes pass) come out testable on every report sequence and model checked. The numbers are
in README.md's rotation-NEES section and `docs/DESIGN.md`'s floor entry.

## 11. Freezing and tuning (`svo/freeze.py`, `svo/tune.py`)

Every tunable parameter lives in one flat config dict, and `freeze.config_hash` hashes its
canonical JSON. `freeze.check_run` refuses to run a report sequence unless the running config's
hash matches `configs/frozen-v1.json` exactly. That is how "nothing here was tuned on report
data" is enforced by the code. `tune.py` implements the grid search and ablation ladder that
produced the frozen config, all run on tuning sequences only (03, 06, 00 frames 0-1500).

## 12. Running it all (`svo/run.py`, `svo/batch.py`, `svo/report.py`)

`svo/run.py` is the single-sequence CLI that ties stages 1-7 together and logs every metric to
`results/experiments.csv` through `svo/experiments.py`. `svo/batch.py` runs the project-level
stages that touch many sequences or models at once: `freeze` (fit noise, fit `k`, write the
frozen config, run the 03 gate), `report` (run every core/stress sequence once, through both
covariance models, with NEES, GT-floor and ablation rows), and `long-drive` (the same treatment for
sequences 02/08, plus the rotation-NEES check in §10). `svo/report.py` reads only
`results/experiments.csv` and `results/runs/` and never re-runs the VO, with one documented
exception: it redraws the worst-frame gallery's inlier pixels by replaying two already-run frames
through the identical frozen config. It turns the ledger into the figures, the offline Plotly
demo page and the README's results block, where every number carries the run id that produced
it.
