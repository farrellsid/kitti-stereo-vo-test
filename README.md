# Tracking a car's path from two cameras alone (stereo visual odometry on KITTI)

<!-- lede:start -->
A robot, rover or self-driving car that loses GPS (in a tunnel, a warehouse or on another planet) has to work out how far it has moved from its own cameras, and if it is too sure of that estimate, it has no way of knowing when to stop trusting it.

I tested this estimator on all seven driving recordings in the evaluation. On six of them its distance error stays small (1.80% on one city drive [run:r307]), while a constant-velocity guess on the same drive is off by 73.27% [run:r330].

The seventh, a fast highway drive with a car passing, is a failure (41.12% error [run:r692]). In the failure window, 98% of the points it tracked were on the passing car instead of the static scene [run:r1326].

Its own error bars (the width of its confidence interval) were also far too narrow, by a factor of about 40 to 77 [run:r1010][run:r1012], and the data so far doesn't show why (see 'For the technical reader' below).

Accuracy is not the contribution here. What the project adds is a test of whether the estimator's confidence is honest.

The interactive demo (https://farrellsid.github.io/kitti-stereo-vo-test/, source in docs/index.html) plays back each drive next to that honesty test.
<!-- lede:end -->

![Sequence 05 (a city drive): the estimated path against ground truth](results/figures/trajectory_05.png)

Sequence 05, a city drive: the estimated path against ground truth, with a distance error of 1.80% [run:r307].

## What I tested
When this estimator reports a confidence interval on how far it moved, is that interval honest, or does it only look honest because of how the comparison is set up?

I compared two versions of the confidence estimate. Model (a) ignores noise in the depth the stereo cameras measure, and model (b) models it. My first comparison between them was confounded. Model (a) reads its noise scale off the residual of its own fit (median 0.378 px, 90th percentile 0.445 px over tuning [run:r1008][run:r1009]), while model (b) was handed a noise scale about 7x smaller (0.0566 px [run:r266]). So the two models differed in the noise scale they assumed as well as in whether they modelled depth noise, and that comparison couldn't tell which difference mattered.

To separate the two, I held the noise scale fixed and toggled only the depth-noise term. Adding it drops the overconfidence factor k_t from 68,847.6 to 5,901.7 [run:r1006][run:r1005] at model (b)'s noise scale, and from 1,567.7 to 283.1 [run:r1004][run:r1007] at model (a)'s. With the confound removed, modelling depth noise makes the confidence estimate more honest in both pairings, which is the opposite of what the confounded comparison suggested.

## Results
<!-- results:start -->
### Per-sequence accuracy and runtime (frozen config)
Each report sequence below was run once, with the frozen config (`configs/frozen-v1.json`, which reached a translation error of 2.04% [run:r298] on its tuning gate sequence, well under the plan's threshold), and none of them was used to choose anything. I keep "highway" (a fast sequence with a passing car, see the gallery below) and "long drive" (the two longest sequences) apart from "city" because I don't expect them to behave the same way. Accuracy is not what this project tests; "Is the covariance still honest" below covers the question it does test.

| sequence | kind | t_rel (%) | r_rel (deg per hundred m) | ATE origin-anchored (m), headline | ATE rigid-aligned (m), secondary | runtime median (ms per frame) |
| --- | --- | --- | --- | --- | --- | --- |
| 01 | highway | 41.12 [run:r692] | 2.01 [run:r693] | 651.70 [run:r694] | 355.27 [run:r695] | 71.4 [run:r711] |
| 02 | long drive | 2.46 [run:r775] | 0.88 [run:r776] | 135.96 [run:r777] | 49.45 [run:r778] | 155.3 [run:r794] |
| 05 | city | 1.80 [run:r307] | 0.83 [run:r308] | 20.74 [run:r309] | 11.11 [run:r310] | 70.0 [run:r326] |
| 07 | city | 2.56 [run:r408] | 1.75 [run:r409] | 12.26 [run:r410] | 5.51 [run:r411] | 65.2 [run:r427] |
| 08 | long drive | 2.14 [run:r857] | 0.82 [run:r858] | 53.71 [run:r859] | 15.63 [run:r860] | 142.9 [run:r876] |
| 09 | city | 2.49 [run:r509] | 0.69 [run:r510] | 26.89 [run:r511] | 13.88 [run:r512] | 71.5 [run:r528] |
| 10 | city | 1.07 [run:r591] | 0.64 [run:r592] | 13.91 [run:r593] | 2.57 [run:r594] | 68.0 [run:r610] |

The headline ATE is origin-anchored (only the first pose is rigidly aligned), because aligning the whole trajectory hides early heading error; the whole-trajectory rigid-aligned number is secondary. I make no real-time claim anywhere. The runtime column is this Python/OpenCV implementation's median wall-clock time per frame, single-threaded, on the machine I measured it on. The figures are `results/figures/trajectory_<seq>.png`, `drift_vs_distance.png` and `runtime_per_stage.png`.

Each report sequence also logs a constant-velocity baseline (the first measured motion repeated for every later frame) as a sanity check, e.g. 93.4% t_rel [run:r715] on sequence 01 against 41.12% [run:r692] for the full estimator. It trails on every report sequence, and I don't treat it as a competitive baseline (`B1` rows in `results/experiments.csv`).

Runtime on the "long drive" sequences is well above the "city" and "highway" ones (e.g. 155.3 ms total [run:r794] on 02 vs 70.0 ms [run:r326] on 05). Tracking is the stage that grows most in absolute terms (69.3 ms [run:r788] vs 28.9 ms [run:r320]). I didn't investigate why.

### Ablation ladder (tuning sequences only, never used to choose anything)
- no bucketing, no LM refine (bare RANSAC pose): 00 2.16 [run:r160], 03 2.44 [run:r142], 06 2.60 [run:r151]
- + bucketing restored: 00 2.16 [run:r187], 03 2.12 [run:r169], 06 2.56 [run:r178]
- + LM refine (= the grid winner, the tuned config): 00 2.87 [run:r214], 03 2.04 [run:r196], 06 1.83 [run:r205]

Adding LM refine (rung 2 -> rung 3) made sequence 00 worse (2.16% [run:r187] -> 2.87% [run:r214]) and improved 03 and 06 (bullets above). The grid search optimises the mean t_rel over all three tuning sequences, so this rung still won even though 00 got worse.

See `results/figures/ablation_ladder.png` (every bar is labelled with its value).

### Is the covariance still honest once report sequences see it?
`k_t` (see the headline table above) is fitted on tuning windows only and divided out here. Report sequences never choose it.

- On the tuning windows, the raw comparison still has model (b) needing a bigger correction than model (a): k_t = 1567.7 [run:r1004] for (a) vs k_t = 5901.7 [run:r1005] for (b). But (a) and (b) differ in two things at once. One is the noise scale: (a) reads its own per-step residual, median 0.378 px [run:r1008], and (b) asserts the frozen sigma_px of 0.0566 px. The other is the landmark (depth-noise) term. A 2x2 that holds each one fixed in turn (post-hoc, 2026-06-12) shows that the scale drives this gap and the landmark term does not. At (b)'s asserted scale, adding the landmark term drops k_t from 68847.6 [run:r1006] to 5901.7 [run:r1005]; at (a)'s real scale, it drops k_t from 1567.7 [run:r1004] to 283.1 [run:r1007]. So once the scale confound is removed, modelling stereo depth noise makes the covariance more honest. That is the opposite sign from the raw comparison above, and it fits the hypothesis this project set out to test. The raw comparison's sign comes from the noise-scale confound, so it is not an honest measurement of the landmark term.

On report sequences, the pre-registered share (inside the 95 % chi-squared bounds after k_t, e.g. 57.6% [run:r727] on sequence 01; each sequence's share is in the table below) favours model (a) on 6 of 7 sequences (02, 05, 07, 08, 09, 10), and the block-bootstrap CIs on 02 and 08 don't overlap (see the table below).
Sequence 01 favours (b) by the share metric, but that depends on the metric. By ratio to the chi-squared mean, (a) is still closer (mean window NEES after k_t is 1778.8 [run:r723] for (a) vs 3840.2 [run:r734] for (b)), (b)'s share CI overlaps (a) instead of excluding it, and this is the run that failed (sequence 01, see "Why the highway drive failed").

| sequence | model | median window NEES after k_t | share inside the chi-squared bounds | block-bootstrap CI of that share |
| --- | --- | --- | --- | --- |
| 01 | (a) reprojection-only (stereo depth noise ignored) | 4.022 [run:r725] | 0.576 [run:r727] | [0.471, 0.682] [run:r728][run:r729] |
| 01 | (b) landmark-aware (stereo depth noise modelled) | 1.230 [run:r736] | 0.659 [run:r738] | [0.564, 0.753] [run:r739][run:r740] |
| 02 | (a) reprojection-only (stereo depth noise ignored) | 2.645 [run:r808] | 0.835 [run:r810] | [0.800, 0.869] [run:r811][run:r812] |
| 02 | (b) landmark-aware (stereo depth noise modelled) | 5.635 [run:r819] | 0.639 [run:r821] | [0.594, 0.685] [run:r822][run:r823] |
| 05 | (a) reprojection-only (stereo depth noise ignored) | 1.728 [run:r340] | 0.971 [run:r342] | [0.949, 0.989] [run:r343][run:r344] |
| 05 | (b) landmark-aware (stereo depth noise modelled) | 1.673 [run:r351] | 0.924 [run:r353] | [0.891, 0.953] [run:r354][run:r355] |
| 07 | (a) reprojection-only (stereo depth noise ignored) | 1.378 [run:r441] | 0.909 [run:r443] | [0.855, 0.955] [run:r444][run:r445] |
| 07 | (b) landmark-aware (stereo depth noise modelled) | 1.980 [run:r452] | 0.891 [run:r454] | [0.827, 0.945] [run:r455][run:r456] |
| 08 | (a) reprojection-only (stereo depth noise ignored) | 3.331 [run:r890] | 0.796 [run:r892] | [0.757, 0.835] [run:r893][run:r894] |
| 08 | (b) landmark-aware (stereo depth noise modelled) | 5.291 [run:r901] | 0.629 [run:r903] | [0.582, 0.676] [run:r904][run:r905] |
| 09 | (a) reprojection-only (stereo depth noise ignored) | 1.757 [run:r542] | 0.931 [run:r544] | [0.887, 0.969] [run:r545][run:r546] |
| 09 | (b) landmark-aware (stereo depth noise modelled) | 2.021 [run:r553] | 0.925 [run:r555] | [0.881, 0.962] [run:r556][run:r557] |
| 10 | (a) reprojection-only (stereo depth noise ignored) | 1.407 [run:r624] | 0.883 [run:r626] | [0.825, 0.942] [run:r627][run:r628] |
| 10 | (b) landmark-aware (stereo depth noise modelled) | 2.341 [run:r635] | 0.808 [run:r637] | [0.733, 0.875] [run:r638][run:r639] |

`svo.nees.compose_cov` treats a window's 10 steps as independent, and real data contradicts that (post-hoc, 2026-06-12). Pooled per report sequence, the ratio of median window translation NEES to the existing frame-to-frame median runs from 6.4x [run:r1185] to 10.1x [run:r1198] for model (a) and from 7.5x [run:r1188] to 12.8x [run:r1201] for model (b), far above the ~3.16x (sqrt(10)) an independent composition would predict. A synthetic chain Monte Carlo also probes this mechanism (see the rho sweep under 'For the technical reader'), but it simulates model (b) only, so it is no extra evidence about model (a).

KITTI's own ground truth is noisy too. On sequence 05's longest stationary stretch (73 frames [run:r392]), the GT relative-translation noise floor is not zero (`svo.nees.gt_floor`). Under the original per-step rule, which compared the floor against the unscaled sigma, every translation `testable_t*_model_*` row came out 0, even though translation NEES was reported anyway (see e.g. `results/experiments.csv`).

Post-hoc, 2026-06-12: the floor is re-estimated at the same window scale the NEES test uses, on strictly stationary GT (61 frames [run:r1014], per-axis std 0.0085 [run:r1015], 0.0070 [run:r1017], 0.0046 [run:r1019]), and compared against sqrt(k_t) times the predicted window sigma instead of the unscaled per-step one. Under this rule, translation is testable on 42 of 42 sequence/model/axis combinations, which reverses the old rule's all-zero result above. For example, the floor ratio (sqrt(k_t) x predicted window sigma / GT floor) is 59.9 [run:r1023] on sequence 01 model (a); see the `testable_w_t*_model_*` and `floor_ratio_w_t*_model_*` rows.

See `results/figures/nees_calibration.png` (pooled over report sequences, leaving out 01; model (a) k_t = 1567.69 [run:r270], model (b) k_t = 5901.69 [run:r277]), `nees_calibration_seq01.png` (sequence 01 on its own, since it is the failed run; its run ids are in `results/figures/README.md`) and `nees_per_bin.png`. That last one is descriptive only: its bins come from ground truth and group windows after the fact, and nothing was chosen with them.

### Rotation NEES (chi-squared, three degrees of freedom)
`k_r` is fitted on tuning windows the same way as `k_t` (model (a) k_r = 113.0 [run:r271], model (b) k_r = 764.3 [run:r278]) and was frozen before any report sequence ran, so report sequences can't choose it after seeing the data. Whether it can be used on a given sequence/model/axis is a separate question, and the project has had two testability rules for it.

Under the original per-step rule, rotation NEES was not testable on KITTI GT for any sequence/model/axis checked ([run:r985], [run:r986]; every `testable_r*_model_*` row in `results/experiments.csv` agrees), because the stationary-stretch GT rotation floor was already larger than the frozen covariance's unscaled predicted sigma_r.

Post-hoc, 2026-06-12: under the new window-scale rule (the same rule the translation floor above now uses), rotation is testable on every axis for every sequence/model combination checked. See the `testable_w_r*_model_*` rows, e.g. [run:r1022], [run:r1025], [run:r1028] for sequence 01 model (a).

| sequence | model | median window rotation NEES after k_r | share inside the chi-squared bounds |
| --- | --- | --- | --- |
| 01 | (a) reprojection-only (stereo depth noise ignored) | 1.671 [run:r1030] | 0.812 [run:r1031] |
| 01 | (b) landmark-aware (stereo depth noise modelled) | 1.818 [run:r1041] | 0.847 [run:r1042] |
| 02 | (a) reprojection-only (stereo depth noise ignored) | 1.313 [run:r1052] | 0.856 [run:r1053] |
| 02 | (b) landmark-aware (stereo depth noise modelled) | 2.188 [run:r1063] | 0.861 [run:r1064] |
| 05 | (a) reprojection-only (stereo depth noise ignored) | 1.515 [run:r1074] | 0.819 [run:r1075] |
| 05 | (b) landmark-aware (stereo depth noise modelled) | 1.879 [run:r1085] | 0.877 [run:r1086] |
| 07 | (a) reprojection-only (stereo depth noise ignored) | 2.001 [run:r1096] | 0.782 [run:r1097] |
| 07 | (b) landmark-aware (stereo depth noise modelled) | 2.188 [run:r1107] | 0.809 [run:r1108] |
| 08 | (a) reprojection-only (stereo depth noise ignored) | 1.636 [run:r1118] | 0.823 [run:r1119] |
| 08 | (b) landmark-aware (stereo depth noise modelled) | 2.355 [run:r1129] | 0.845 [run:r1130] |
| 09 | (a) reprojection-only (stereo depth noise ignored) | 1.439 [run:r1140] | 0.868 [run:r1141] |
| 09 | (b) landmark-aware (stereo depth noise modelled) | 2.347 [run:r1151] | 0.912 [run:r1152] |
| 10 | (a) reprojection-only (stereo depth noise ignored) | 1.209 [run:r1162] | 0.867 [run:r1163] |
| 10 | (b) landmark-aware (stereo depth noise modelled) | 1.753 [run:r1173] | 0.867 [run:r1174] |

### Worst-frame gallery
These are the worst per-step translation errors across report sequences, taking at most one frame per hundred-frame span per sequence so that the gallery samples distinct events instead of one event's tail. Inliers are drawn in green and rejected tracks in red: `demo/assets/` (crops licensed `demo/assets/LICENSE`).

- #1: sequence 01 (highway), overall 41.12% t_rel [run:r692], frame 461, 297.4 cm step translation error (`worst_1_seq01_frame461.png`).
- #2: sequence 01 (highway), overall 41.12% t_rel [run:r692], frame 626, 276.0 cm step translation error (`worst_2_seq01_frame626.png`).
- #3: sequence 01 (highway), overall 41.12% t_rel [run:r692], frame 796, 270.8 cm step translation error (`worst_3_seq01_frame796.png`).
- #4: sequence 01 (highway), overall 41.12% t_rel [run:r692], frame 214, 269.1 cm step translation error (`worst_4_seq01_frame214.png`).
- #5: sequence 01 (highway), overall 41.12% t_rel [run:r692], frame 506, 268.6 cm step translation error (`worst_5_seq01_frame506.png`).
- #6: sequence 01 (highway), overall 41.12% t_rel [run:r692], frame 817, 267.1 cm step translation error (`worst_6_seq01_frame817.png`).

<!-- results:end -->

## For the technical reader

### Is model (b) actually more honest, once the noise-scale confound is removed?
*(Post-hoc, 2026-06-12. The pre-registered comparison below stays for context; it is not withdrawn.)*

| model | k_t (window translation, tuning only) | metric |
| --- | --- | --- |
| (a) reprojection-only (stereo depth noise ignored) | 1567.69 [run:r270] | `k_t_model_a` |
| (b) landmark-aware, sigma from the q90 scale (frozen) | 5901.69 [run:r277] | `k_t_model_b` |

A single scalar k is fitted on tuning windows only. It is the factor that puts the median 10-frame window translation NEES on the chi2_3 median, so k = 1 means the covariance is already honest.

The raw comparison above has model (b) needing the bigger correction, but (a) and (b) differ in two things at once. One is the noise scale: model (a) reads its own per-step residual scale (median 0.378 px [run:r1008], 90th percentile 0.445 px [run:r1009]), and model (b) asserts the frozen sigma_px of 0.0566 px [run:r266]. The other is whether the depth-noise (landmark) term is modelled at all. Two extra variants hold the scale fixed and toggle only the landmark term. Model (a2) is model (b)'s formula with zero landmark covariance, at model (b)'s asserted scale. Model (b2) is model (b)'s formula at model (a)'s own residual scale:

- at model (b)'s noise scale: k_t drops from 68,847.6 [run:r1006] (no landmark term) to 5,901.7 [run:r1005] (with it)
- at model (a)'s noise scale: k_t drops from 1,567.7 [run:r1004] (no landmark term, equal to model (a) itself) to 283.1 [run:r1007] (with it)

With the noise scale held equal, modelling depth noise makes the confidence estimate more honest in both pairings, which reverses the sign of the raw comparison above.

### Dead end: fitting sigma from the MAD instead of the q90 tail
The pre-registered pixel-noise estimator took the MAD of the LK forward-backward residual. On tuning frames it gives sigma_px 0.0133 px [run:r284] and sigma_d 0.0664 px [run:r285], and both are logged as explicit lower bounds. The reason is that the forward-backward residual is bimodal. A converged track's residual is close to 0 by construction, because OpenCV's backward LK pass starts from the forward pass's own answer. The median absolute residual is 0.0126 px [run:r286], while the forward-backward gate rejects 19.2% of tracks outright [run:r288]. So the residual works as a mistrack detector and doesn't measure the real noise population. On 2026-06-12 I kept both pre-registered measurements but took the robust scale from the tail instead, q90(|residual - median|) / 1.6449, which gives the frozen sigma_px of 0.0566 px [run:r266] and sigma_d of 1.2565 px [run:r267]. Even that is about 6.7x (median [run:r1008]) to 7.9x (90th percentile [run:r1009]) below the per-step residual scale model (a) actually fits, so the q90-based k above is a best case for model (b), not a guaranteed one.

Frozen k table, including the dead-end row:

| model | k_t | note |
| --- | --- | --- |
| (a) reprojection-only | 1567.69 [run:r270] | frozen |
| (b) landmark-aware, sigma from q90 | 5901.69 [run:r277] | frozen |
| (b), sigma from the MAD instead | 175864.13 [run:r291] | sigma lower bound, so k upper bound: diagnostic, never frozen, a dead end |

### Does treating window steps as independent flatter the result?
`svo.nees.compose_cov` treats a window's 10 steps as independent. A synthetic 10-frame chain tests this. Each frame plays two roles (once as a tracking target, once as a triangulation source), and the chain gives those two roles pixel-noise draws correlated at rho:

| rho (correlation of a frame's two roles) | empirical / composed trace | independence overstates by | run id |
| --- | --- | --- | --- |
| 0.00 (independent re-detection) | 0.955 | 1.05x | r256 |
| 0.25 | 0.775 | 1.29x | r258 |
| 0.50 | 0.599 | 1.67x | r260 |
| 0.75 | 0.427 | 2.34x | r262 |
| 1.00 (the same measurement reused) | 0.270 | 3.71x | r264 |

In this synthetic chain, independence overstates the window covariance by 1.05x to 3.71x in trace (the endpoints reproduce two cases logged separately as r254 and r252), so the overconfidence this mechanism alone would produce is a lower bound there. Real KITTI data has the opposite sign. Pooled per report sequence, the ratio of median window translation NEES to the frame-to-frame median is 6.4x to 10.1x for model (a) and 7.5x to 12.8x for model (b) [run:r1185][run:r1198][run:r1188][run:r1201]. That is far above the ~3.16x (sqrt(10)) independence alone would predict, and it goes the other way from what correlated frame noise does in the synthetic chain. The chain also simulates model (b) only, so it is no extra evidence about model (a).

### Why is the covariance so overconfident on real data at all?
A single scalar scale correction fitted on tuning data only (the pooled estimated/GT step-length ratio over moving steps, c = 1.0078 [run:r1175]) barely moves k_t once refit on the corrected poses. It goes from 1567.7 to 1308.2 for model (a) [run:r270][run:r1176] and from 5901.7 to 5841.8 for model (b) [run:r277][run:r1177], drops of about 17% and 1%. So a small systematic per-step bias may contribute something, but it explains only a small part of the 40-77x gap in the lede. Most of the cause is not established.

### Distribution shape
Mean window translation NEES (after k_t) sits above its median wherever it was checked. On the city drive above, for example, the mean is 2.40 [run:r338] against a median of 1.73 (in the Results table) for model (a), and 3.27 [run:r349] against 1.67 for model (b). The distribution is right-skewed. A per-sequence Kolmogorov-Smirnov test against chi2_3 makes that formal: on the highway drive, KS = 0.398 (p = 1.2e-12) for model (a) [run:r1269][run:r1270] and KS = 0.313 (p = 6.5e-08) for model (b) [run:r1271][run:r1272], so both reject chi2_3 at any reasonable threshold. See `results/figures/nees_qq.png`.

### Monte Carlo: at 0.5 px and at the fitted operating point
Before touching KITTI, both covariance formulas were validated on a 500-trial synthetic scene with KITTI intrinsics and baseline. At sigma_px = sigma_d = 0.5 px, the empirical/predicted translation covariance trace is 1.40 for model (a) [run:r244] and 1.02 for model (b) [run:r248]. Both are close to honest, which shows the mechanism works; it says nothing about KITTI. Rerun at the fitted operating point (sigma_px 0.0566 px, sigma_d 1.2565 px), the same ratio is 5.14 for model (a) [run:r1330] and 2.39 for model (b) [run:r1334]. Both models look more overconfident at the real noise scale than at 0.5 px, and model (b) is still less overconfident than model (a) at that scale. I did not run a KITTI-like depth distribution, a full RANSAC-plus-inlier-gate pass, or a chain Monte Carlo for model (a); the chain Monte Carlo above simulates model (b) only.

### sigma_d and its bimodal tail
sigma_d (1.2565 px [run:r267]) comes from the 90th percentile of the left-right-left disparity difference, and that distribution has a bimodal tail: the median absolute difference is 0.0634 px [run:r289] and the 90th percentile is 2.92 px [run:r290]. Refitting sigma_d on consistency-gated matches only would change the frozen configuration, so it is out of this pass. It is listed under "what I'd do next" in `results/summary.md`.

### Why the highway drive failed
I replayed the failure window (frames 438-478) through the frozen pipeline. The median PnP-RANSAC inlier count stayed reasonable (54 [run:r1325]), but a median of 98% of those inliers were ego-inconsistent [run:r1326]: their reprojection error under the ground-truth relative motion was above a label-free threshold for "sits on a moving object". The median inlier depth was 8.98 m [run:r1327], and the inliers were spread across 15 of the 96 detection-grid cells [run:r1328]. Five frames in the window fell back to constant velocity [run:r1329]. I tried no mitigation. The highway drive is a report sequence, and picking a fix because of what it showed would be tuning on report data.

### What wasn't done
There is no external baseline yet. The KITTI devkit was not run, and I quote no published peer figure (e.g. for another classical stereo VO system), since I couldn't independently verify one in this pass. Instead, each report sequence's accuracy comes with a 95% moving-block bootstrap CI (20 start-frame blocks, 2000 resamples, seed 20261224), e.g. [1.57, 2.24]% on the city drive above [run:r1305][run:r1306], against the point estimate of 1.80% [run:r307].

The full design decisions and the alternatives considered are in `docs/DESIGN.md`. A plainer walkthrough of the pipeline is in `docs/HOW-IT-WORKS.md`.

## My role
I picked this project over an alternative (edge detection on drone footage) because I wanted to practise this kind of problem: re-implementing an estimator from first principles, debugging the linear algebra, and reasoning about probability and optimisation.

I decided that the sensor noise parameters (the pixel and disparity noise the covariance model needs) should be fitted from real image measurements instead of taken from a textbook value. A wrong a-priori guess wouldn't show up in the result, and it would blur the comparison this project is about.

I set the project's scope: a classical pipeline plus a later comparison against learned features, with no full SLAM system and no external benchmark run in this pass. The pipeline was built end to end from a written plan that I approved before any run started.

On 2026-06-12 the pre-registered pixel-noise estimator (the MAD) turned out to measure the wrong thing: the width of the tracker's convergence spike instead of the real residual population. I chose a fallback (a robust scale from the tail of the residual distribution, q90) over the two other options I was given, and I asked for the original MAD number to stay in the report as an explicit lower bound instead of being quietly replaced.

For the synthetic test of whether treating tracking steps as independent flatters the result, I asked for both the bound and an intermediate case (a partial correlation, not just the two extremes) to be reported.

Built with AI coding assistance (Claude). I chose the questions, made the design calls and checked the results.

## Reproduce
```
pip install -r requirements.txt   # or create a venv first
python -m svo.data fetch          # pulls the pinned frames/poses/calib via HTTP range reads
python -m svo.data verify         # re-hashes data/ against MANIFEST.json
python -m svo.batch report        # runs the core + highway report sequences through the frozen config
python -m svo.batch long-drive    # adds the two long-drive sequences
python -m svo.report build        # regenerates this README's results block and results/figures/*.png
python -m svo.demo build          # regenerates docs/index.html, the interactive demo
```
`MANIFEST.json` pins the exact bytes fetched. It sits at the repo root, not inside `data/`
(`data/` is a local, gitignored cache and is never committed).

Most rows in `results/experiments.csv` carry a `-dirty` commit suffix. That doesn't mean the
code had uncommitted changes: every run appends a new row to `results/experiments.csv`, and that
alone makes the next run's git status report a dirty tree. Each row's `config_hash` pins its
exact parameters, so a `-dirty` suffix doesn't make a result unreproducible. The `commit` column
refers to the private development history, which is available on request; this public
repository has a single commit.

## Development checks
`python -m pytest` runs the unit and acceptance tests. Two small scripts in `tools/` check the
results ledger: `tools/check_runs.py` confirms that a metric has a row in
`results/experiments.csv` for each sequence (optionally only rows under the frozen config's
hash), and `tools/check_readme.py` confirms that every number in this README's results block
cites a real row.

## Data and licence
KITTI odometry (Geiger, Lenz, Urtasun, CVPR 2012) is released under CC BY-NC-SA 3.0:
non-commercial use with attribution, a link to the licence, a statement of changes, and
share-alike for anything derived from it. `MANIFEST.json` pins exactly which frames, poses and
calibration files were used; the frames themselves are not in this repo.

This project's own code is MIT licensed. `results/figures/*.png` and everything under
`docs/assets/` are derived from KITTI frames and ground truth, so they carry KITTI's licence
instead (CC BY-NC-SA 3.0): see `results/figures/LICENSE` and `docs/assets/LICENSE`.
