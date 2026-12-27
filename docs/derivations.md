# Derivations

Three pieces of math behind `svo/cov.py`, written out one step per line, each step pointing at
the file and function it matches exactly. This file walks through the math step by step;
`docs/DESIGN.md` is why each choice was made,
`docs/HOW-IT-WORKS.md` is what the code does end to end. Notation matches `svo/cov.py`'s own
module docstring: a 6-vector `xi = [rotvec (3), translation (3)]`, rotation first.

## Sigma_b: from the per-point pixel weight to the pose covariance

Model (b) (`cov_landmark_aware`) treats each triangulated landmark `X_t` as itself uncertain,
with a 3x3 covariance `Sigma_p` from stereo triangulation noise (next section), and folds that
into the per-point pixel weight before solving the pose least-squares. Step by step:

1. The landmark's own pixel-space Jacobian is `J_p = d pixel_{t+1} / d X_t`, a (2, 3) matrix; code: 
   `svo/cov.py: landmark_pixel_jacobian`.
2. First-order (delta-method) propagation of the landmark's uncertainty into pixel space:
   `Var(J_p X_t) = J_p Sigma_p J_p^T`, a (2, 2) matrix.
3. The pixel measurement itself also has isotropic noise `sigma_px^2 I_2`, independent of the
   landmark noise, so the two add: `W_i^-1 = sigma_px^2 I_2 + J_p,i Sigma_p,i J_p,i^T` . This is
   exactly `svo/cov.py: cov_landmark_aware`'s `W_inv` line, one line per point `i`.
4. Invert each point's (2, 2) block to get its pixel weight (information) matrix:
   `W_i = (W_i^-1)^-1`; code: `cov_landmark_aware`'s `np.linalg.inv(W_inv)`.
5. The pose estimate is the weighted least-squares solution of
   `minimize_xi sum_i r_i(xi)^T W_i r_i(xi)`, where `r_i` is point `i`'s reprojection residual.
6. At the converged pose (`xi = 0` after LM has already found it), the normal-equations
   information matrix of `xi` is `A = J^T W J = sum_i J_i^T W_i J_i`, where `J` is the (2N, 6)
   stacked pose Jacobian (`reprojection_jacobian`) and `W` is block-diagonal with blocks `W_i`; code: 
   `cov_landmark_aware`'s `np.einsum("nji,njk,nkl->il", J, W, J, ...)`.
7. The covariance of the pose estimate is the inverse of that information matrix:
   `Sigma_b = A^-1 = (J^T W J)^-1`; code: `cov_landmark_aware`'s final `np.linalg.inv(A)`, matching
   the module docstring's `Sigma_b = (J^T W J)^-1` exactly.
8. Sanity check built into the code: with `point_covs = 0`, step 3 collapses to
   `W_i^-1 = sigma_px^2 I_2`, so `W_i = I_2 / sigma_px^2`, step 6 becomes
   `A = (1 / sigma_px^2) J^T J`, and `Sigma_b` reduces to model (a)'s form
   `sigma_px^2 (J^T J)^-1` . That is the asserted-noise analogue of model (a)'s fitted-noise
   `s^2 (J^T J)^-1` (`cov_reprojection`). This is the `confound=True` corner `(a2)`/`(b2)` the
   README's "For the technical reader" section uses to separate the noise-scale question from
   the landmark-term question.

## The stereo triangulation Jacobian

`svo/vo.triangulate` turns a matched stereo point `(u, v, d)` (left-image pixel plus disparity)
into a camera-frame 3D point via:

```
Z = fx * b / d
X = (u - cx) * Z / fx
Y = (v - cy) * Z / fy
```

`svo/cov.py: stereo_point_cov` differentiates exactly this map to get `J = d(X, Y, Z) / d(u, v, d)`,
one partial derivative per line:

1. `dZ/dd = -fx * b / d^2 = -Z / d` (since `Z = fx b / d`); code: `stereo_point_cov`'s `dZ_dd = -Z / d`.
2. `dZ/du = 0`, `dZ/dv = 0` (disparity alone sets `Z`); code: the zero entries of `J[2, 0]`, `J[2, 1]`.
3. `dX/du = Z / fx` (holding `d`, and so `Z`, fixed); code: `J[0, 0] = Z / fx`.
4. `dX/dd = (u - cx) / fx * dZ/dd` (chain rule through `Z`); code: `J[0, 2] = (u - cx) / fx * dZ_dd`.
5. `dX/dv = 0` (no dependence); code: the zero entry `J[0, 1]`.
6. `dY/dv = Z / fy`, `dY/dd = (v - cy) / fy * dZ/dd`, `dY/du = 0`; code: the symmetric row,
   `J[1, 1]`, `J[1, 2]`.
7. Stacked: `J = [[Z/fx, 0, (u-cx)/fx * dZ/dd], [0, Z/fy, (v-cy)/fy * dZ/dd], [0, 0, dZ/dd]]`; code: 
   `stereo_point_cov`'s `J` array, entry for entry.
8. Independent noise `sigma_px` on `(u, v)` and `sigma_d` on `d` propagates (first-order, delta
   method) as `Sigma_p = J diag(sigma_px^2, sigma_px^2, sigma_d^2) J^T`; code: `stereo_point_cov`'s
   `S = J @ np.diag([sigma_px**2, sigma_px**2, sigma_d**2]) @ J.T`.

**Why depth variance grows as `Z^4`.** From step 1, `Var(Z)` from disparity noise alone is
`(dZ/dd)^2 * sigma_d^2 = (Z/d)^2 * sigma_d^2`. Substitute `d = fx * b / Z` (the forward relation):
`Z/d = Z^2 / (fx * b)`, so `Var(Z) = (Z^2 / (fx b))^2 sigma_d^2 = Z^4 * sigma_d^2 / (fx b)^2`. The
reason is that disparity is proportional to `1/Z`, and differentiating `1/Z` once already
produces a `1/Z^2` factor; a fixed disparity error `dd` maps to a depth error
`dZ = (Z^2 / (fx b)) * dd` that itself grows quadratically with `Z`, so the depth error's
variance (its square) grows with the fourth power. At 50 m depth a KITTI stereo pair has about
7.7 px of disparity (`fx * baseline / 50`), which is why the far end of the `[4 m, 60 m]` depth
gate (`docs/DESIGN.md`) is exactly where this term dominates.

## Why the post-LM s^2 is biased low

Model (a) (`cov_reprojection`) estimates the pixel-noise variance from the fit's own residuals:
`s^2 = r^T r / (2N - 6)`, computed after Levenberg-Marquardt has converged, on the inlier set
RANSAC kept (`svo/vo.py: estimate_motion`/`refine_motion`; `svo/cov.py: cov_reprojection`'s
`dof = r.size - 6`).

1. Classical result: for a least-squares fit of `p = 6` parameters to `M = 2N` i.i.d.
   Gaussian-noise measurements with true variance `sigma0^2`, `E[r^T r] = sigma0^2 (M - p)`, so
   `s^2 = r^T r / (M - p)` is unbiased for `sigma0^2` , provided the `M` measurements are fixed
   in advance, independent of the realised noise.
2. Here `M` is not fixed in advance: it is the number of tracks that survived RANSAC's inlier
   threshold, and inlier membership is decided by each point's own residual (roughly,
   `|residual| < threshold` is kept, the rest discarded) ; see `svo/vo.py: estimate_motion`'s
   `cv2.solvePnPRansac` call, then `MotionResult.inliers`, matches "the point set the final LM
   pass used" by construction (`docs/HOW-IT-WORKS.md` §5).
3. So the residuals `r` entering step 1's formula are drawn from a selected sample, conditioned
   on (approximately) "residual small enough to pass the gate" : a truncation of the true noise
   distribution that removes exactly its largest-magnitude tail.
4. A sample with its largest values removed has a smaller `r^T r` than an unconditioned i.i.d.
   sample of the same size would, for any fixed noise level `sigma0^2` , so `s^2` computed on
   the selected sample underestimates `sigma0^2`: it is biased low.
5. The `(2N - 6)` correction in step 1 only removes the first-order effect of fitting 6
   parameters to a fixed point set (the 6 directions in which the residual is, by construction
   of the least-squares solution, orthogonal to `J`'s columns). It does not know anything about,
   and so cannot correct for, the second effect in step 3-4: that which points are in the sample
   was itself chosen using the residuals. Both effects push `s^2` down; the classical
   degrees-of-freedom correction cancels only the first one.
6. This is why the noise-scale comparison in `README.md` ("For the technical reader") measures
   model (a)'s noise scale empirically per step (`residual_scale_px_median`/`_q90`) rather than
   trusting `s^2` as an absolute calibration of `sigma_px` . `s^2` is informative about relative
   noise levels across sequences, but a biased-low absolute estimate of `sigma0^2` understates
   how much worse model (a)'s implicit noise assumption is relative to model (b)'s asserted one.
