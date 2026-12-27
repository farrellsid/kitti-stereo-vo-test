# Figures

One caption per PNG in this folder. Every figure is generated code (`svo/report.py` unless noted
otherwise) from `results/experiments.csv` and `results/runs/`; none is hand-drawn. Licensing for
figures derived from KITTI frames or poses is in `results/figures/LICENSE` (CC BY-NC-SA 3.0,
separate from this project's own MIT code licence).

- **`gt03_replot.png`** — NOT a result. This is the evaluator's own pose-convention check: KITTI
  sequence 03's ground-truth poses are converted to relative motions by `svo.io.relative` and
  chained back with `svo.io.chain`, then plotted against the original poses to confirm the two
  operations are exact inverses (`gt_chain_max_err_m` is around `1e-12`, machine precision, not a
  measurement of the estimator). It predates the covariance research question and is kept as the
  evidence for that convention check, not deleted.
- **`trajectory_01.png`**, **`trajectory_02.png`**, **`trajectory_05.png`**, **`trajectory_07.png`**,
  **`trajectory_08.png`**, **`trajectory_09.png`**, **`trajectory_10.png`** — for each report
  sequence, the estimated camera path (dashed) against the KITTI ground-truth path (solid),
  viewed from above (`fig_trajectory` in `svo/report.py`). The accuracy number for each sequence
  is in the README's results table, with its own run id.
- **`drift_vs_distance.png`** — for every report sequence, translation error as a function of
  the KITTI devkit segment length (100-800 m), the same segment errors `kitti_metrics` averages
  into `t_rel` (`fig_drift_vs_distance`).
- **`ablation_ladder.png`** — the three-rung tuning ablation (no bucketing/no LM refine; +
  bucketing; + LM refine, the frozen config) on the three tuning sequences, every bar labelled
  with its value (`fig_ablation_ladder`); tuning sequences only, never used to choose anything
  else.
- **`nees_calibration.png`** — a 2x2 grid (rows: model (a)/(b); columns: raw / after the
  tuning-fitted `k_t`) of pooled report-sequence window translation NEES against the chi-squared
  (3 d.o.f.) density and its 95% bounds, EXCLUDING sequence 01 (the failed run, see
  `nees_calibration_seq01.png`) (`fig_nees_calibration`).
- **`nees_calibration_seq01.png`** — the same 2x2 grid, for sequence 01 only, kept separate
  because it is the one report sequence where the pipeline failed (see `results/seq01_diagnosis.json`
  and the README's "Why the highway drive failed" section).
- **`nees_per_bin.png`** — window translation NEES after `k_t`, grouped into bins by the
  ground-truth step length that produced each window; descriptive only, bins come from ground
  truth after the fact and are never used to choose anything (`fig_per_bin_nees`).
- **`nees_qq.png`** — a per-sequence quantile-quantile plot of window translation NEES (after
  `k_t`) against the chi-squared (3 d.o.f.) distribution, the figure behind the Kolmogorov-Smirnov
  shape-of-distribution check (`svo/diagnose.py: shape`).
- **`runtime_per_stage.png`** — median per-frame wall-clock time, broken down by pipeline stage
  (detect/match/track/solve), for every report sequence (`fig_runtime_per_stage`); no real-time
  claim is made anywhere in this project, these are this Python/OpenCV implementation's own
  measured costs.
- **`seq01_diagnosis.png`** — the sequence 01 failure-window diagnosis (`svo/diagnose.py: seq01`,
  the post-hoc failure analysis): per-frame inlier count, inlier depth histogram against the depth gate,
  detection-grid bucket occupancy, and the ego-inconsistent inlier share (the fraction of inliers
  whose reprojection error under the GROUND-TRUTH relative motion is too large to be consistent
  with a static scene — a label-free stand-in for "sits on the passing car"), replayed over
  frames 438-478 through the frozen pipeline.
