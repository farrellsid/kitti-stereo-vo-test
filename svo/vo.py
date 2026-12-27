"""Stereo visual odometry core: front end, triangulation, PnP-RANSAC, LM refine, fallback.

One frame of the pipeline:

    detect (bucketed Shi-Tomasi, left image)
      -> match_stereo (pyramidal LK left->right, row tolerance, positive disparity)
      -> triangulate (rectified stereo, depth gate in metres)
      -> track (pyramidal LK t->t+1 with a forward-backward check)
      -> estimate_motion (EPnP inside RANSAC, then Levenberg-Marquardt on the inliers)
      -> VisualOdometry.update (constant-velocity fallback when too few inliers)

Conventions (fixed by tests/acceptance/test_geometry.py and svo.io):
- Triangulated points are in the LEFT camera frame at time t; the right camera sits at
  +baseline along x, so disparity is x_left - x_right > 0.
- estimate_motion/refine_motion return T_t_{t+1}: the pose of the camera at t+1 expressed in
  the frame of the camera at t, i.e. X_{t+1} = inv(T_t_{t+1}) @ X_t. This is exactly the
  relative motion svo.io.chain expects: T_w_{t+1} = T_w_t @ T_t_{t+1}.
- OpenCV's (rvec, tvec) for the PnP problem "object = camera t, camera = camera t+1" is the
  INVERSE of that pose, so every conversion goes through _rt_to_T / _T_to_rt.
- Pixel-dependent parameters are fractions of the image width (or height for the stereo row
  tolerance); depth gates are in metres. Report sequences are 1226x370 and tuning ones
  1241x376, so no parameter may be stated in raw pixels.

Nothing in this module is tuned: every default below is an a-priori value, recorded as a
decision. The tuning grid searches them on tuning data only.
"""
from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

STAGES = ("detect", "stereo", "track", "pnp", "refine")

# EPnP needs 4 points and OpenCV's RANSAC draws minimal sets of 5; below 6 the solve is not
# worth attempting and some OpenCV builds raise instead of returning.
MIN_PNP_POINTS = 6

_NO_DIST = np.zeros((5, 1), dtype=np.float64)


def default_config() -> dict:
    """Every VO parameter in one JSON-serialisable dict (hashed by svo.freeze.config_hash).

    sigma_px, sigma_d (the noise fit), nees_window and k_t_fit (the k fit) are placeholders
    here: they belong to the frozen config but do not affect this module.
    """
    return {
        # --- front end ---------------------------------------------------------------
        "front_end": "classical",
        "bucket_grid": [4, 12],            # (rows, cols) detection buckets over the image
        "max_per_bucket": 10,              # feature cap per bucket
        "detect_quality": 0.01,            # Shi-Tomasi qualityLevel = the detector threshold,
                                           # relative to the best corner IN EACH BUCKET
        "detect_min_dist_frac": 0.008,     # min corner spacing, fraction of image width
        "detect_block_size": 3,            # Shi-Tomasi structure-tensor window (OpenCV default)
        "subpix_win_px": 5,                # cornerSubPix half-window (px on purpose)
        # --- matching ----------------------------------------------------------------
        "lk_win_frac": 0.017,              # LK window, fraction of image width (~21 px)
        "lk_levels": 4,                    # pyramid levels (maxLevel = levels - 1)
        "lk_iters": 30,
        "lk_eps": 0.01,
        "lk_min_eig": 1e-4,                # LK minEigThreshold: drops untrackable patches
        "stereo_row_tol_frac": 0.0053,     # |y_l - y_r| tolerance, fraction of image HEIGHT (~2 px)
        "fb_tol_frac": 0.0008,             # forward-backward check, fraction of width (~1 px)
        # --- geometry ------------------------------------------------------------------
        "min_depth_m": 5.0,                # depth gate, metres (docs/DESIGN.md: coupled to the
        "max_depth_m": 50.0,               # LK pyramid's disparity range at the near end)
        "ransac_thresh_frac": 0.0016,      # RANSAC reprojection threshold, fraction of width (~2 px)
        "ransac_iters": 200,
        "ransac_confidence": 0.999,
        "n_min_inliers": 30,
        "fallback": "constant_velocity",
        "refine_lm": True,                 # ablation lever (ladder rung 3): False skips
                                           # the post-RANSAC LM polish in estimate_motion and
                                           # reports the raw RANSAC pose/inliers instead
        # --- filled by later steps ---------------------------------------------------------
        "sigma_px": None,                  # fitted on tuning windows (svo.noise)
        "sigma_d": None,                   # fitted on tuning windows (svo.noise)
        "nees_window": 10,                 # svo.nees window length
        "k_t_fit": "tuning_median",        # replaced by the fitted k at freeze time
    }


def pixels(frac, size) -> float:
    """A pixel-dependent parameter: a fraction of one image dimension, in pixels."""
    return float(frac) * float(size)


def _odd(n: float) -> int:
    return int(round(n)) | 1


# ---------------------------------------------------------------------------------------
# Front end
# ---------------------------------------------------------------------------------------

class ClassicalFrontEnd:
    """Bucketed Shi-Tomasi detection + pyramidal Lucas-Kanade stereo and temporal matching."""

    name = "classical"

    def __init__(self, cfg: dict = None):
        self.cfg = default_config() if cfg is None else cfg

    # -- helpers ------------------------------------------------------------------------
    def _lk(self, width: int) -> dict:
        win = max(5, _odd(pixels(self.cfg["lk_win_frac"], width)))
        return dict(
            winSize=(win, win),
            maxLevel=max(0, int(self.cfg["lk_levels"]) - 1),
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                      int(self.cfg["lk_iters"]), float(self.cfg["lk_eps"])),
            minEigThreshold=float(self.cfg["lk_min_eig"]),
        )

    # Public name for the same helper: svo.noise fits sigma_px from the forward-backward
    # residual of THIS tracker, so it must build its LK parameters from here rather than
    # re-deriving them from the config (which would silently drift).
    lk_params = _lk

    @staticmethod
    def _in_bounds(pts: np.ndarray, shape) -> np.ndarray:
        h, w = shape[:2]
        return ((pts[:, 0] >= 0) & (pts[:, 0] <= w - 1)
                & (pts[:, 1] >= 0) & (pts[:, 1] <= h - 1))

    def _subpix(self, img: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """Refine corners to subpixel accuracy; keep the raw corner where that diverges."""
        win = int(self.cfg["subpix_win_px"])
        h, w = img.shape[:2]
        if win <= 0 or len(pts) == 0:
            return pts
        inner = ((pts[:, 0] > win + 1) & (pts[:, 0] < w - win - 2)
                 & (pts[:, 1] > win + 1) & (pts[:, 1] < h - win - 2))
        if not inner.any():
            return pts
        raw = pts[inner]
        buf = np.ascontiguousarray(raw, dtype=np.float32).reshape(-1, 1, 2)
        cv2.cornerSubPix(img, buf, (win, win), (-1, -1),
                         (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
        ref = buf.reshape(-1, 2)
        # cornerSubPix solves a small linear system per corner; in near-uniform patches it can
        # diverge or return NaN, so any corner that moved further than the window is rejected.
        bad = ~np.isfinite(ref).all(axis=1)
        bad |= np.linalg.norm(ref - raw, axis=1) > win
        ref[bad] = raw[bad]
        out = pts.copy()
        out[inner] = ref
        return out.astype(np.float32)

    # -- interface ----------------------------------------------------------------------
    def detect(self, img: np.ndarray) -> np.ndarray:
        """(N, 2) float32 corners (x, y), at most `max_per_bucket` per bucket_grid cell.

        Each bucket is detected on its own, so the qualityLevel threshold is relative to the
        best corner IN THAT BUCKET: a weakly textured part of the image still contributes its
        own best corners instead of being swamped by a strongly textured one.
        """
        cfg = self.cfg
        h, w = img.shape[:2]
        rows, cols = (int(v) for v in cfg["bucket_grid"])
        cap = int(cfg["max_per_bucket"])
        min_dist = max(1.0, pixels(cfg["detect_min_dist_frac"], w))
        ys = np.linspace(0, h, rows + 1).round().astype(int)
        xs = np.linspace(0, w, cols + 1).round().astype(int)

        found = []
        for i in range(rows):
            for j in range(cols):
                cell = img[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
                if cell.size == 0:
                    continue
                c = cv2.goodFeaturesToTrack(cell, maxCorners=cap,
                                            qualityLevel=float(cfg["detect_quality"]),
                                            minDistance=min_dist,
                                            blockSize=int(cfg["detect_block_size"]))
                if c is None or len(c) == 0:
                    continue
                found.append(c.reshape(-1, 2) + np.array([xs[j], ys[i]], dtype=np.float32))
        if not found:
            return np.zeros((0, 2), dtype=np.float32)
        return self._subpix(img, np.concatenate(found).astype(np.float32))

    def match_stereo(self, img_l, img_r, pts):
        """Match left-image points into the right image. -> (pts_r, valid), len(pts) rows.

        LK finds the match; the epipolar constraint of a rectified pair is then enforced as a
        rejection test (row tolerance as a fraction of the image height) together with the
        requirement that the disparity x_l - x_r is strictly positive.
        """
        pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
        n = len(pts)
        if n == 0:
            return np.zeros((0, 2), np.float32), np.zeros(0, bool)
        h, w = img_l.shape[:2]
        p1, st, _ = cv2.calcOpticalFlowPyrLK(
            img_l, img_r, np.ascontiguousarray(pts).reshape(-1, 1, 2), None, **self._lk(w))
        pr = p1.reshape(-1, 2)
        valid = st.reshape(-1).astype(bool) & np.isfinite(pr).all(axis=1)
        valid &= self._in_bounds(pr, img_r.shape)
        valid &= np.abs(pr[:, 1] - pts[:, 1]) <= pixels(self.cfg["stereo_row_tol_frac"], h)
        valid &= (pts[:, 0] - pr[:, 0]) > 0
        return pr.astype(np.float32), valid

    def track(self, img_a, img_b, pts):
        """Track points from img_a to img_b. -> (pts_b, valid), len(pts) rows.

        Forward-backward check: a point is kept only if tracking it back from img_b lands
        within fb_tol_frac * width of where it started.
        """
        pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
        n = len(pts)
        if n == 0:
            return np.zeros((0, 2), np.float32), np.zeros(0, bool)
        h, w = img_a.shape[:2]
        lk = self._lk(w)
        p0 = np.ascontiguousarray(pts).reshape(-1, 1, 2)
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(img_a, img_b, p0, None, **lk)
        p0b, st0, _ = cv2.calcOpticalFlowPyrLK(img_b, img_a, p1, None, **lk)
        pb = p1.reshape(-1, 2)
        back = p0b.reshape(-1, 2)
        valid = (st1.reshape(-1).astype(bool) & st0.reshape(-1).astype(bool)
                 & np.isfinite(pb).all(axis=1) & np.isfinite(back).all(axis=1))
        valid &= self._in_bounds(pb, img_b.shape)
        valid &= np.linalg.norm(back - pts, axis=1) <= pixels(self.cfg["fb_tol_frac"], w)
        return pb.astype(np.float32), valid


# ---------------------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------------------

def triangulate(pts_l, pts_r, K, baseline) -> np.ndarray:
    """(N, 3) points in the LEFT camera frame from a rectified stereo pair.

    Z = fx * baseline / (x_l - x_r), X = (x_l - cx) Z / fx, Y = (y_l - cy) Z / fy, using the
    LEFT image's row only (the same parameterisation svo.cov's stereo_point_cov differentiates,
    so the two stay consistent). A non-positive disparity gives NaN, which every depth gate
    and inlier test below rejects.
    """
    pts_l = np.asarray(pts_l, dtype=np.float64).reshape(-1, 2)
    pts_r = np.asarray(pts_r, dtype=np.float64).reshape(-1, 2)
    K = np.asarray(K, dtype=np.float64)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    d = pts_l[:, 0] - pts_r[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        Z = np.where(d > 0, fx * float(baseline) / d, np.nan)
        X = (pts_l[:, 0] - cx) * Z / fx
        Y = (pts_l[:, 1] - cy) * Z / fy
    return np.column_stack([X, Y, Z])


def _rt_to_T(rvec, tvec) -> np.ndarray:
    """OpenCV (rvec, tvec) maps X_t -> X_{t+1}; T_t_{t+1} is its inverse."""
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(tvec, dtype=np.float64).reshape(3)
    return np.linalg.inv(T)


def _T_to_rt(T):
    """Inverse of _rt_to_T. Returns (3, 1) float64 arrays, as solvePnPRefineLM requires."""
    Tc = np.linalg.inv(np.asarray(T, dtype=np.float64))
    rvec, _ = cv2.Rodrigues(np.ascontiguousarray(Tc[:3, :3]))
    return (np.ascontiguousarray(rvec, dtype=np.float64).reshape(3, 1),
            np.ascontiguousarray(Tc[:3, 3], dtype=np.float64).reshape(3, 1))


def _reprojection_error(X, p, rvec, tvec, K) -> np.ndarray:
    proj, _ = cv2.projectPoints(X.reshape(-1, 1, 3), rvec, tvec, K, _NO_DIST)
    return np.linalg.norm(proj.reshape(-1, 2) - p, axis=1)


@dataclass
class MotionResult:
    """Output of estimate_motion. `inliers` is exactly the set the final LM used."""
    T: np.ndarray
    inliers: np.ndarray
    n_inliers: int
    ok: bool
    thresh_px: float = 0.0
    ms_pnp: float = 0.0
    ms_refine: float = 0.0


def estimate_motion(pts3d_t, pts2d_t1, K, cfg, width=None) -> MotionResult:
    """EPnP inside RANSAC, then Levenberg-Marquardt on the inliers. -> MotionResult (T_t_{t+1}).

    `width` is the image width the pixel-fraction thresholds refer to; when it is not given it
    is taken as 2*cx, which is the image width to within ~2 % on rectified KITTI.
    ok is False when fewer than cfg["n_min_inliers"] points survive, and the caller
    (VisualOdometry.update) then falls back to constant velocity.
    """
    X = np.ascontiguousarray(pts3d_t, dtype=np.float64).reshape(-1, 3)
    p = np.ascontiguousarray(pts2d_t1, dtype=np.float64).reshape(-1, 2)
    K = np.ascontiguousarray(K, dtype=np.float64)
    n = len(X)
    n_min = int(cfg["n_min_inliers"])
    thresh = pixels(cfg["ransac_thresh_frac"], 2.0 * K[0, 2] if width is None else width)
    fail = MotionResult(T=np.eye(4), inliers=np.zeros(n, bool), n_inliers=0, ok=False,
                        thresh_px=thresh)
    if n < MIN_PNP_POINTS or len(p) != n:
        return fail

    # A non-positive disparity triangulates to NaN (see triangulate); drop those rows rather
    # than letting one of them fail the whole frame, and scatter the inlier mask back.
    finite = np.isfinite(X).all(axis=1) & np.isfinite(p).all(axis=1)
    if not finite.all():
        sub = estimate_motion(X[finite], p[finite], K, cfg, width=width)
        mask = np.zeros(n, bool)
        mask[np.flatnonzero(finite)[sub.inliers]] = True
        return MotionResult(T=sub.T, inliers=mask, n_inliers=sub.n_inliers, ok=sub.ok,
                            thresh_px=sub.thresh_px, ms_pnp=sub.ms_pnp, ms_refine=sub.ms_refine)

    t0 = perf_counter()
    try:
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            X.reshape(-1, 1, 3), p.reshape(-1, 1, 2), K, _NO_DIST,
            iterationsCount=int(cfg["ransac_iters"]),
            reprojectionError=float(thresh),
            confidence=float(cfg["ransac_confidence"]),
            flags=cv2.SOLVEPNP_EPNP)
    except cv2.error:
        fail.ms_pnp = (perf_counter() - t0) * 1e3
        return fail
    ms_pnp = (perf_counter() - t0) * 1e3
    if not ok or inl is None or len(inl) == 0:
        fail.ms_pnp = ms_pnp
        return fail

    mask = np.zeros(n, bool)
    mask[np.asarray(inl).reshape(-1)] = True

    # LM on the inliers, then one polish pass: after refinement the inlier set is recomputed,
    # and if it changed, LM runs again on it. .inliers is therefore always the set the final
    # LM actually used, which is what svo.cov needs for its covariances.
    t0 = perf_counter()
    rvec = np.ascontiguousarray(rvec, dtype=np.float64).reshape(3, 1)
    tvec = np.ascontiguousarray(tvec, dtype=np.float64).reshape(3, 1)
    if bool(cfg.get("refine_lm", True)):
        for _ in range(2):
            idx = np.flatnonzero(mask)
            if len(idx) < 4:
                break
            # solvePnPRefineLM refines rvec/tvec IN PLACE and only with (3, 1) float64 arrays
            # (with 1-D inputs it silently returns the input unchanged: design decision,
            # see docs/DESIGN.md).
            cv2.solvePnPRefineLM(X[idx].reshape(-1, 1, 3), p[idx].reshape(-1, 1, 2), K, _NO_DIST,
                                 rvec, tvec)
            new_mask = _reprojection_error(X, p, rvec, tvec, K) <= thresh
            if int(new_mask.sum()) < max(n_min, 4) or bool((new_mask == mask).all()):
                break
            mask = new_mask
    ms_refine = (perf_counter() - t0) * 1e3

    n_in = int(mask.sum())
    return MotionResult(T=_rt_to_T(rvec, tvec), inliers=mask, n_inliers=n_in,
                        ok=n_in >= n_min, thresh_px=thresh, ms_pnp=ms_pnp, ms_refine=ms_refine)


def refine_motion(X_t, p_t1, K, T_init) -> np.ndarray:
    """Levenberg-Marquardt on ALL given points (no RANSAC). -> 4x4 T_t_{t+1}."""
    X = np.ascontiguousarray(X_t, dtype=np.float64).reshape(-1, 3)
    p = np.ascontiguousarray(p_t1, dtype=np.float64).reshape(-1, 2)
    if len(X) < 4:
        return np.array(T_init, dtype=np.float64)
    K = np.ascontiguousarray(K, dtype=np.float64)
    rvec, tvec = _T_to_rt(T_init)
    cv2.solvePnPRefineLM(X.reshape(-1, 1, 3), p.reshape(-1, 1, 2), K, _NO_DIST, rvec, tvec)
    return _rt_to_T(rvec, tvec)


# ---------------------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------------------

@dataclass
class _Frame:
    img_l: np.ndarray
    pts: np.ndarray        # left-image points that have a gated 3D point
    X: np.ndarray          # (N, 3) in the left camera frame of this frame


class VisualOdometry:
    """Frame-to-frame stereo VO: one T_w_current per processed stereo pair.

    .update(result) applies the constant-velocity fallback and is also the single place the
    chained trajectory grows; .process(img_l, img_r) runs a whole frame and returns
    T_w_current. Per-stage timings (ms) and per-frame counts land in .stats.
    """

    def __init__(self, K, baseline, cfg, front_end=None):
        self.K = np.asarray(K, dtype=np.float64)
        self.baseline = float(baseline)
        self.cfg = cfg
        if front_end is None:
            if cfg.get("front_end", "classical") != "classical":
                raise ValueError(f"no front end for cfg['front_end'] = {cfg['front_end']!r}; "
                                 "pass front_end= explicitly")
            front_end = ClassicalFrontEnd(cfg)
        self.front_end = front_end
        self.T_w_c = np.eye(4)
        self.last_motion = None
        self.fallback_count = 0
        self.frame_index = -1
        self.stats = []
        self.last_result = None
        # Everything svo.cov needs for the last step's covariance, which cannot be recovered
        # afterwards because _prev has already been replaced by the time process() returns.
        # Overwritten every frame, so it costs one frame of points, not a whole sequence.
        self.last_step = None
        self._prev = None

    def update(self, result) -> np.ndarray:
        """-> the T_t_{t+1} actually used: result.T, or the last used motion, or identity."""
        if getattr(result, "ok", False):
            T = np.asarray(result.T, dtype=np.float64)
        else:
            self.fallback_count += 1
            T = np.eye(4) if self.last_motion is None else self.last_motion
        self.last_motion = np.array(T, dtype=np.float64)
        return self.last_motion.copy()

    def process(self, img_l, img_r) -> np.ndarray:
        """Run one stereo frame. -> T_w_current (4x4 camera-to-world)."""
        cfg = self.cfg
        self.frame_index += 1
        h, w = img_l.shape[:2]
        row = {"frame": self.frame_index, "n_detected": 0, "n_stereo": 0, "n_depth": 0,
               "n_tracked": 0, "n_inliers": 0, "fallback": 0}
        for s in STAGES:
            row["ms_" + s] = 0.0

        if self._prev is not None:
            t0 = perf_counter()
            pts1, tracked = self.front_end.track(self._prev.img_l, img_l, self._prev.pts)
            row["ms_track"] = (perf_counter() - t0) * 1e3
            row["n_tracked"] = int(tracked.sum())
            res = estimate_motion(self._prev.X[tracked], pts1[tracked], self.K, cfg, width=w)
            row["ms_pnp"], row["ms_refine"] = res.ms_pnp, res.ms_refine
            row["n_inliers"] = res.n_inliers
            row["fallback"] = 0 if res.ok else 1
            self.last_result = res
            # The exact data the motion was solved from: the left-image pixels (u, v) and the
            # triangulated points X_t of the PREVIOUS frame, and the tracked pixels at t+1.
            # res.inliers indexes into these rows (design decision, see docs/DESIGN.md), so
            # svo.cov can build both covariance models on the points the final LM actually used.
            self.last_step = {"uv": self._prev.pts[tracked], "X": self._prev.X[tracked],
                              "p1": pts1[tracked], "result": res}
            self.T_w_c = self.T_w_c @ self.update(res)

        # Points for the NEXT frame's motion: detect, stereo-match, triangulate, depth gate.
        t0 = perf_counter()
        pts = self.front_end.detect(img_l)
        row["ms_detect"] = (perf_counter() - t0) * 1e3
        t0 = perf_counter()
        pts_r, matched = self.front_end.match_stereo(img_l, img_r, pts)
        row["ms_stereo"] = (perf_counter() - t0) * 1e3
        pts_m = pts[matched]
        X = triangulate(pts_m, pts_r[matched], self.K, self.baseline)
        gate = (X[:, 2] >= float(cfg["min_depth_m"])) & (X[:, 2] <= float(cfg["max_depth_m"]))
        self._prev = _Frame(img_l=img_l, pts=pts_m[gate].astype(np.float32), X=X[gate])

        row["n_detected"] = int(len(pts))
        row["n_stereo"] = int(matched.sum())
        row["n_depth"] = int(gate.sum())
        row["ms_total"] = float(sum(row["ms_" + s] for s in STAGES))
        self.stats.append(row)
        return self.T_w_c.copy()
