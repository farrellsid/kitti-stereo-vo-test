# Design decisions

This file is a curated record of the non-obvious design choices behind this project: what was chosen, the
alternatives considered, and why each alternative was rejected. Every entry below has a concrete
answer to "why not just do X" and, where relevant, a measured number that backs it up. See `docs/HOW-IT-WORKS.md` for what
each piece of code does; this file is about why it looks the way it does.

## Front end (detection, matching, triangulation)

**Detector: Shi-Tomasi per bucket, not a global threshold or a different corner detector.**
Shi-Tomasi's min-eigenvalue score is exactly the quantity Lucas-Kanade's own solvability depends
on, so detection and tracking agree about what counts as a trackable corner. Running it
independently inside each cell of a 6x16 grid (capped at 12 points/cell, frozen in
`configs/frozen-v1.json`) makes the threshold adaptive for free: a single global threshold is set
by the strongest-textured region and returns nothing from weakly-textured regions. FAST with a
fixed intensity threshold was tried first and failed exactly that way on a synthetic weak-texture
fixture. Harris corners score the same cost but with a different quantity than LK's own
solvability test, so detection and tracking would silently disagree about what "trackable" means.
ORB/SIFT descriptor matching was rejected without measurement, on the general expectation that
descriptor extraction and matching costs more per frame than LK while gaining nothing for
frame-to-frame motion at these short baselines (consecutive KITTI frames overlap almost
completely); this project never benchmarked ORB or SIFT against LK on this data, so the
rejection is a design judgement, disclosed as unmeasured, not a measured comparison.

**Stereo matching: pyramidal LK left-to-right, not dense stereo (SGBM) or a 1-D block search.**
Reuses the one matching primitive the pipeline already needs for temporal tracking, gives
subpixel disparity directly, and is checked against the rectified-pair geometry (row tolerance +
positive disparity) rather than trusted blindly. Dense stereo (SGBM/BM) was rejected because it
computes disparity for the whole image when only a few hundred points are wanted, and its
subpixel output is quantised to 1/16 px — which would put an artificial floor under the
disparity-noise estimate this project later measures (§9 of `HOW-IT-WORKS.md`).

**Depth gate 4-60 m (`min_depth_m` / `max_depth_m` in `configs/frozen-v1.json`), not a wider or
tighter one.** The near limit is set by what a 4-level LK pyramid can actually search (a 2 m
point has ~193 px of disparity, beyond the pyramid's reach), not by taste — points below 4 m fail
stereo matching rather than being used, so narrowing the gate further would not recover them. The
far limit (60 m) is where 1 px of disparity error already costs several metres of depth (see
`docs/derivations.md` for why that cost grows as the fourth power of depth). Both bounds are
a-priori values, included in the tuning grid, and never moved to fit a result.

**Triangulated Y uses the left image's row only, not the average of the two rows.** Averaging
would reduce the real pixel noise by `sqrt(2)` while the covariance model in §8 still assumes a
single noisy row — making model (b) look more confident for a reason that has nothing to do with
the research question. This keeps the estimator and the covariance model in sync by construction.

## Motion estimation

**PnP solver: EPnP inside RANSAC, not P3P or the OpenCV default (ITERATIVE).** EPnP's 5-point
minimal sets average pixel noise over more points per hypothesis than P3P's 4-point sets; at the
30% synthetic outlier rate the acceptance tests use, the extra point costs nothing in robustness
(iteration count was never the binding constraint). ITERATIVE needs a decent starting guess,
which a RANSAC minimal-set hypothesis does not have.

**LM refines twice: once on the RANSAC inliers, then once more on the recomputed inlier set.**
This keeps a hard invariant: the reported inlier mask is always exactly the point set the FINAL
LM pass used, not the RANSAC hypothesis's guess at it. That invariant is what lets §8's
covariance models claim they are built on "the points actually used." The alternative — refine
once and report the RANSAC mask — would compute covariances on slightly the wrong points.
Iterating to convergence instead of stopping after one extra pass was rejected as unbounded,
risky work for a gain the single extra pass already captures.

**Pixel-dependent parameters are fractions of image width/height, never raw pixels.** Report
sequences are 1226x370; tuning sequences are 1241x376 / 1242x375. A raw-pixel threshold would
mean something different on the two kinds of data, silently breaking the no-leakage promise of
the frozen config. `estimate_motion` takes an optional `width=`, falling back to `2*cx` only
when no image is available (the acceptance test calls it without one); the real pipeline always
passes the true width.

## The research hook: two covariance models

**Noise estimator: the measurement tail (q90), with the originally planned MAD kept as a
reported lower bound — a dated, evidenced deviation from the pre-registered plan, not a silent
change.** The plan prescribed the median absolute deviation of the LK forward-backward residual
and the stereo left-right-left disparity difference. Measured on TUNING frames, the MAD gives
`sigma_px = 0.0133 px` [run:r284] and `sigma_d = 0.0664 px` [run:r285] — reported as explicit
LOWER BOUNDS, not as the frozen values. The mechanism: OpenCV's backward LK pass is initialised
AT the forward pass's answer and re-minimises the same objective, so a converged track's own
forward-backward residual is close to zero by construction, and the MAD reads the width of that
convergence spike rather than the true error population (confirmed bimodal: median absolute
forward-backward residual 0.01265 px [run:r286], while 19.2% [run:r288] of tracks are rejected
by the forward-backward gate entirely — the other mode of the same distribution, invisible to
any statistic computed on the survivors). The resolution: keep both pre-registered measurements,
but take the robust scale from the 90th percentile of the residual instead of the middle, giving
the frozen `sigma_px` of 0.0566 px [run:r266] and `sigma_d` of 1.2565 px [run:r267], and report
the MAD values alongside as explicit lower bounds rather than dropping them. Both numbers are
logged and both are in the README, so the deviation is checkable by a reader, not hidden inside a
single number. Even the frozen, q90-based `sigma_px` sits well below the per-step residual scale
model (a) actually fits on real tuning data — see README.md "For the technical reader"
(`k_t_model_a` vs `k_t_model_a2`) for that gap and the confound analysis it feeds.

**Model (b) is reported under both noise estimators as a named third variant (`b_mad`), not
silently swapped.** Computing it costs one extra 6x6 covariance assembly per step inside the
existing tuning pass rather than a second full set of VO runs, and it is logged as an explicit
dead end citing the main `b` row as its baseline, keeping the ledger honest about which number
the project actually uses.

**The window-independence assumption is measured with a correlation sweep, not asserted or
ignored.** `compose_cov` treats a window's 10 steps as independent, but on real data consecutive
steps share an image (one step's tracking target is the next step's triangulation source). A
synthetic 10-frame chain with the two roles' pixel noise correlated at `rho in {0, .25, .5, .75,
1}` shows the independence assumption overstates the window covariance's trace by 1.05x-3.71x
depending on how correlated the steps really are (a shared frame's noise enters the two steps it
touches with opposite signs and partly cancels), which makes the overconfidence this synthetic
mechanism alone would produce a LOWER bound, not the whole story. POST-HOC, 2026-06-12: real
KITTI data CONTRADICTS the sign this synthetic mechanism alone would suggest. The ratio of median
window translation NEES to the frame-to-frame median, pooled per report sequence, is
6.4x [run:r1185] to 10.1x [run:r1198] for model (a) and 7.5x [run:r1188] to 12.8x [run:r1201]
for model (b) — far above the ~3.16x (sqrt(10)) independent composition alone would predict, and in
the opposite direction from what the correlated-frame-noise mechanism above produces. So this
synthetic sweep is evidence the correlated-noise mechanism is not what makes the real covariance
overconfident; see README.md "For the technical reader" for the full comparison. Reporting only
the worst case (shared image, rho=1) was rejected as overstating the real cost of the synthetic
mechanism; estimating KITTI's true rho from image data was rejected as off-plan and circular (it
would need report data to compute).

**Rotation NEES's `k_r` is frozen alongside `k_t`, even though it is only checked later, on the
long-drive sequences.** Fitting `k_r` after seeing report data would be exactly the leakage the freeze exists to
prevent, even if the number is not used until later. In the end, every report and long-drive
sequence failed the GT-floor testability check on every rotation axis for both models — the
honest result is a null one (rotation NEES cannot be tested on this ground truth, not merely
"wasn't tested"), reported as such rather than omitted.

## Evaluation and freezing

**Headline ATE is origin-anchored, not whole-trajectory-aligned.** Whole-trajectory (Umeyama)
alignment spreads an early heading error across the entire trajectory during the alignment
itself, which flatters exactly the kind of error this project wants visible. SE(3)-aligned ATE
is kept as a secondary number for comparability with other work.

**The freeze gate is enforced by a config-hash check in the runner (`svo.freeze.check_run`),
not by convention.** A report sequence cannot be run at all unless the active config's canonical-
JSON hash matches `configs/frozen-v1.json` exactly. This makes "nothing was tuned on report
data" a property the code enforces, not a promise in a README.

**Evaluator correctness is checked against hand-derived fixtures, not a second implementation.**
A shared misunderstanding between the implementation and a from-scratch reference would pass
both; closed-form expected values (e.g. a known constant scale error implies a known `t_rel`
exactly) do not have that failure mode. An external cross-check against the official KITTI devkit is a planned but not-yet-run follow-up
(see "What I would do next" in `results/summary.md`), kept separate for exactly this reason: it
is the independent check, and bringing it in early would not have changed anything core depends
on.

## Reporting

**Report sequences are discovered from `results/runs/`, not hard-coded.** The report builder
scans for folders matching the run-output naming convention and classifies each sequence as
core/stress/long-drive via one shared lookup table, so adding a sequence (as adding the
long-drive sequences 02/08 did) requires no code change to the report builder — only a re-run.

**The worst-frame gallery recomputes its two frames per crop instead of persisting every run's
inlier pixels.** `results/runs/` keeps poses, metrics and per-step covariances, not raw inlier
pixel coordinates — persisting those for every run would bloat every future run's output for a
feature only six crops need. Replaying exactly two frames through the same frozen config is
deterministic (the front end has no state beyond the immediately previous frame) and costs
nothing an acceptance test does not already cover.
