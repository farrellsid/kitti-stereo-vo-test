"""The interactive demo page (docs/index.html). Tests for the pure functions:
tests/acceptance/test_demo.py.

Interface:
    ellipse_xz(S6, R_w, conf=0.95) -> (a, b, angle)   2D x-z translation ellipse, world frame
    decimate(xy, max_points) -> (M, 2)                keeps the endpoints, M <= max_points
    thumbnail(img, max_width=400) -> array            aspect kept, JPEG-ready (not yet encoded)
    headline(ledger) -> {name: {"run_ids": [...], ...}}   nothing without a run id
    render_html(data) -> str                          data inlined as JS, no fetch, no external
                                                       src, so the page works from file://

Two more pieces live here, outside that interface:

    python -m svo.demo clips   # replay the two demo clips (05 [0,150) every 3rd frame,
                                # 01 [440,476) every frame) through the FROZEN config; writes
                                # docs/assets/clips/<id>/*.jpg + docs/assets/clips.json. Reads a saved
                                # `<seq>_<start>-<stop>_frozen-v1` run folder's step_cov.npz for
                                # poses/covariances (never re-measures anything); the only VO
                                # replay is for the inlier pixel positions a thumbnail draws
                                # (results/runs/ never keeps pixels -- the same technique
                                # svo.report.render_worst_frame and svo.diagnose use).
    python -m svo.demo build   # Assembles docs/index.html (title, problem sentence, headline
                                # result lines, the "Watch it drive" scrubber, the all-drives
                                # picker, the worst-frame gallery, "for the technical reader",
                                # the footer licence block) from the ledger, the saved report
                                # run folders and docs/assets/clips.json (written by `clips`
                                # above). --remove-legacy deletes the old demo/index.html +
                                # demo/assets/* + the empty demo/ folder. --blur-boxes PATH
                                # applies a box blur to named thumbnails under docs/assets from a
                                # {file: [[x0,y0,x1,y1], ...]} JSON, in case a by-eye privacy
                                # check ever finds something to hide.

`clips` and `build` are exercised in this repo's own tests only on tiny synthetic fixtures
(tests/unit/test_demo_clips_cmd.py); the real page is assembled from the real ledger and the
real saved run folders already on disk, which is cheap (file reads plus a handful of two-frame
VO replays for the gallery thumbnails), not a new multi-hundred-frame compute pass.
"""
import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import chi2

from svo import io as sio
from svo import nees as nees_mod
from svo import report as rpt
from svo import run as runner
from svo.batch import (CONFOUND_SEQ_LABEL, FLOOR_SEQ_LABEL, MAD_MODEL, MODELS,
                       discover_report_run_dirs, load_step_cov)
from svo.vo import VisualOdometry

REPO_ROOT = Path(__file__).resolve().parents[1]
FROZEN_PATH = Path("configs/frozen-v1.json")
LEDGER_PATH = REPO_ROOT / "results" / "experiments.csv"
REPORT_TAG = "frozen-v1"
DOCS_DIR = REPO_ROOT / "docs"
ASSETS_DIR = DOCS_DIR / "assets"
CLIPS_JSON = ASSETS_DIR / "clips.json"
LEGACY_DEMO_DIR = REPO_ROOT / "demo"

# The two demo clips: seq 05 [0, 150) every 3rd frame (50 thumbnails, a
# fixed rule chosen before looking), seq 01 [440, 476) every frame (36 thumbnails: the failure,
# with the passing car).
CLIP_SPECS = {
    "05_0-150": {"seq": "05", "start": 0, "stop": 150, "stride": 3},
    "01_440-476": {"seq": "01", "start": 440, "stop": 476, "stride": 1},
}

ELLIPSE_CONF = 0.95
THUMB_MAX_WIDTH = 400
THUMB_MAX_BYTES = 58_000

# "build" (the page assembly)
GALLERY_N = 3                  # 2-3 thumbnails from distinct events
GALLERY_PREFIX = "gallery"
TRAJ_MAX_POINTS = 1000         # "All drives" picker, per sequence
NEES_HIST_BINS = 30
NEES_HIST_XMAX = 20.0          # pooled window NEES after k_t rarely exceeds this; clipped above

# The non-technical problem sentence: no NEES,
# covariance, KITTI, stereo, odometry, PnP or sigma -- the same sentence README's lede uses, so
# the two "front doors" of this project (the README and the demo) open on the same claim.
PROBLEM_SENTENCE = (
    "A robot, rover or self-driving car that loses GPS (in a tunnel, a warehouse or on another "
    "planet) has to work out how far it has moved using only its own cameras, and if it is also "
    "too sure of itself about that estimate, it will not know when to stop trusting it.")

DEMO_LICENSE_TEXT = """KITTI-derived assets (docs/assets/**)

Licence: Creative Commons Attribution-NonCommercial-ShareAlike 3.0 Unported (CC BY-NC-SA 3.0)
https://creativecommons.org/licenses/by-nc-sa/3.0/

Source dataset: KITTI Odometry Benchmark.
Attribution: A. Geiger, P. Lenz, R. Urtasun, "Are we ready for Autonomous Driving? The KITTI
Vision Benchmark Suite", CVPR 2012.

These thumbnails are downscaled and annotated (inlier dots in green, rejected tracks in red);
the trajectories drawn on this page are plotted from KITTI ground-truth poses and from this
estimator's own output, both adaptations of KITTI data. Released under CC BY-NC-SA 3.0; the
full KITTI dataset is not included in this repository.
"""


# ---------------------------------------------------------------------------------------
# Pure functions
# ---------------------------------------------------------------------------------------

def ellipse_xz(S6, R_w, conf: float = 0.95):
    """2D x-z translation ellipse in the WORLD frame (tested in tests/acceptance/

    test_demo.py). S6 is a 6x6 pose covariance in the xi = [rotvec, translation]
    convention of svo.cov/svo.nees; its translation block S6[3:, 3:] is rotated into the world
    frame by R_w (R_w S R_w^T), then the x and z rows/cols are kept (y, the vertical axis, is
    dropped: the map is a top-down view). Semi-axes are sqrt(chi2(2).ppf(conf) * eigenvalue);
    `angle` is the direction of axis `a` (the one paired with eigenvalue w[1], the larger of the
    two) from the world x axis, towards z, in radians -- the test accepts either sense of
    rotation, so this always reports the eigenvector's own atan2.
    """
    S6 = np.asarray(S6, dtype=np.float64).reshape(6, 6)
    R_w = np.asarray(R_w, dtype=np.float64).reshape(3, 3)
    St_world = R_w @ S6[3:, 3:] @ R_w.T
    M = St_world[np.ix_([0, 2], [0, 2])]
    M = 0.5 * (M + M.T)
    w, v = np.linalg.eigh(M)
    q = float(chi2(2).ppf(conf))
    a = math.sqrt(max(float(w[1]), 0.0) * q)
    b = math.sqrt(max(float(w[0]), 0.0) * q)
    angle = math.atan2(float(v[1, 1]), float(v[0, 1]))
    return a, b, angle


def decimate(xy, max_points):
    """(M, 2) with M <= max_points, first and last point of `xy` always kept.

    Uniform index sampling over `np.linspace`, whose first/last values are exactly 0 and n - 1
    before rounding, so the endpoints survive `np.unique` without a special case.
    """
    xy = np.asarray(xy)
    n = len(xy)
    mp = max(2, int(max_points))
    if n <= mp:
        return xy
    idx = np.unique(np.round(np.linspace(0, n - 1, mp)).astype(np.int64))
    return xy[idx]


def thumbnail(img, max_width: int = 400):
    """At most `max_width` wide, aspect ratio kept to within 1 px. JPEG-ready: an
    array, not yet encoded (the `clips` subcommand below encodes and size-checks it)."""
    img = np.asarray(img)
    h, w = img.shape[:2]
    max_width = int(max_width)
    if w <= max_width:
        return img
    new_w = max_width
    new_h = max(1, int(round(h * new_w / w)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


# The fixed set of headline-page quantities (accuracy, the highway failure, "N times too
# narrow", the A1 one-liner). (name, arm, metric, sequence).
HEADLINE_ITEMS = [
    ("gate_t_rel_pct", "frozen-v1 gate", "t_rel_pct", "03"),
    ("k_t_tuning_model_a", "frozen-v1 model (a)", "k_t_model_a", "03+06+00"),
    ("k_t_tuning_model_b", "frozen-v1 model (b)", "k_t_model_b", "03+06+00"),
    ("sigma_too_small_factor_a", "post-hoc A1 model (a)",
     "sigma_too_small_factor_model_a", CONFOUND_SEQ_LABEL),
    ("sigma_too_small_factor_a2", "post-hoc A1 model (a2)",
     "sigma_too_small_factor_model_a2", CONFOUND_SEQ_LABEL),
    ("sigma_too_small_factor_b", "post-hoc A1 model (b)",
     "sigma_too_small_factor_model_b", CONFOUND_SEQ_LABEL),
    ("sigma_too_small_factor_b2", "post-hoc A1 model (b2)",
     "sigma_too_small_factor_model_b2", CONFOUND_SEQ_LABEL),
    ("seq01_ego_inconsistent_share_median", "post-hoc A4",
     "seq01_ego_inconsistent_share_median", "01"),
    ("seq01_inliers_median", "post-hoc A4", "seq01_inliers_median", "01"),
]


def headline(ledger) -> dict:
    """{name: {"value": v, "run_ids": [...]}} for every HEADLINE_ITEMS quantity (and every
    per-report-sequence accuracy row) that HAS a ledger row today (nothing without a
    run id). A quantity whose row does not exist yet (for example before `svo.batch confound`
    has run) is silently omitted, never invented.

    Pure: reads only `ledger.rows` / `ledger.get(arm, metric, sequence)` (the svo.report.Ledger
    interface), never the filesystem, so a report sequence is discovered from the ledger's own
    `frozen-v1 <kind>` arms rather than from results/runs/.
    """
    out = {}
    for name, arm, metric, seq in HEADLINE_ITEMS:
        rid, v = ledger.get(arm, metric, seq)
        if rid is not None and v is not None and math.isfinite(v):
            out[name] = {"value": v, "run_ids": [rid]}

    report_arms = sorted({(r["sequence"], r["arm"]) for r in ledger.rows
                          if r["metric"] == "t_rel_pct" and r["arm"].startswith("frozen-v1 ")
                          and " model (" not in r["arm"] and r["arm"] != "frozen-v1 gate"})
    for seq, arm in report_arms:
        rid, v = ledger.get(arm, "t_rel_pct", seq)
        if rid is None or v is None or not math.isfinite(v):
            continue
        item = {"value": v, "run_ids": [rid]}
        b1_rid, b1_v = ledger.get("B1", "t_rel_pct", seq)
        if b1_rid is not None and b1_v is not None and math.isfinite(b1_v):
            item["baseline_value"] = b1_v
            item["run_ids"] = [rid, b1_rid]
        out[f"t_rel_pct_{seq}"] = item
    return out


def _json_inline(data) -> str:
    """JSON text safe to inline inside a `<script>` tag (no `</script>` breakout)."""
    return json.dumps(data, ensure_ascii=False, sort_keys=True).replace("</", "<\\/")


def render_html(data) -> str:
    """A minimal, self-contained HTML page with `data` inlined as a JS object: no
    `fetch`, no external `src`/`<link href>`, so it works from `file://`. This is a generic
    utility, not the finished demo page (render_demo_page writes the real markup); what
    matters here is that whatever JSON-serialisable `data` is passed in ends up readable
    by the page's own JS with no network request of any kind.
    """
    payload = _json_inline(data)
    return (
        "<!DOCTYPE html>\n"
        "<html lang=\"en\">\n"
        "<head>\n"
        "<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        "<title>Tracking a car's path from two cameras alone, no GPS</title>\n"
        "</head>\n"
        "<body>\n"
        "<script>\n"
        f"window.DEMO_DATA = {payload};\n"
        "</script>\n"
        "</body>\n"
        "</html>\n"
    )


# ---------------------------------------------------------------------------------------
# clips ("Watch it drive")
# ---------------------------------------------------------------------------------------

def _load_frozen_config(frozen_path) -> dict:
    p = Path(frozen_path)
    if not p.is_file():
        raise SystemExit(f"no frozen config at {p}; run `python -m svo.batch freeze` first")
    return json.loads(p.read_text(encoding="utf-8"))["config"]


def _run_dir(out_root: Path, seq: str, start: int, stop: int, tag: str) -> Path:
    return Path(out_root) / f"{seq}_{start}-{stop}_{tag.replace(' ', '-')}"


def _rel(root: Path, p: Path) -> str:
    return Path(p).resolve().relative_to(Path(root).resolve()).as_posix()


def _replay_clip_frames(cfg, data_root: Path, seq: str, start: int, stop: int) -> dict:
    """Fresh VisualOdometry over [start, stop) with the FROZEN config, for the inlier pixel
    positions a thumbnail draws (results/runs/ keeps poses and covariances, never pixels -- the
    same redraw technique svo.report.render_worst_frame and svo.diagnose use, here over a whole
    clip instead of one step). -> {abs_frame: (img_path, p1 (N,2), inlier_mask (N,))}; the first
    processed frame has no entry (no transition yet, the same convention svo.diagnose's seq01
    window replay uses).
    """
    left, right = runner.sequence_frames(Path(data_root), seq)
    calib = sio.load_calib(Path(data_root) / "sequences" / seq / "calib.txt")
    vo = VisualOdometry(calib.K, calib.baseline, cfg)
    out = {}
    for k in range(start, stop):
        vo.process(runner.read_gray(left[k]), runner.read_gray(right[k]))
        step = vo.last_step
        if step is None:
            continue
        inliers = np.asarray(step["result"].inliers, dtype=bool)
        p1 = np.asarray(step["p1"], dtype=np.float64)
        out[k] = (left[k], p1, inliers)
    return out


def _draw_inliers(img_path, p1, inliers) -> np.ndarray:
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    for (x, y), ok in zip(p1, inliers):
        color = (60, 180, 60) if ok else (40, 40, 220)   # green: inlier, red: rejected
        cv2.circle(img, (int(round(x)), int(round(y))), 3, color, -1, lineType=cv2.LINE_AA)
    return img


def _write_thumbnail(img: np.ndarray, out_path: Path, max_width: int = THUMB_MAX_WIDTH,
                     max_bytes: int = THUMB_MAX_BYTES) -> None:
    small = thumbnail(img, max_width)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    quality, buf = 85, None
    while True:
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError(f"could not encode {out_path}")
        if buf.nbytes <= max_bytes or quality <= 30:
            break
        quality -= 15
    out_path.write_bytes(buf.tobytes())


def _clip_ellipses(rel_est, S: dict, step_ok, loc0: int, loc_i: int, R_w, k_t: dict,
                   conf: float = ELLIPSE_CONF) -> dict:
    """{"a": {"raw": [a,b,angle]/None, "scaled": [...]/None}, "b": {...}}: the tracker's own
    x-z uncertainty ellipse composed from the saved step covariances since the clip start
    (svo.nees.compose_cov over [loc0, loc_i)), in the world frame of the CURRENT frame
    (R_w = that frame's own camera-to-world rotation -- the frame svo.batch.window_records'
    NEES error is itself expressed in). Null once any step in the window lacks a covariance
    (a fallback frame): composition cannot skip over a missing per-step Sigma. "scaled" is the
    raw covariance times k_t[model] (the frozen scale that divides NEES down to chi2_3), i.e.
    the page's x sqrt(k) toggle.
    """
    out = {m: {"raw": None, "scaled": None} for m in S}
    if loc_i <= loc0 or not bool(np.all(step_ok[loc0:loc_i])):
        return out
    for m, S_m in S.items():
        _, Sw = nees_mod.compose_cov(rel_est[loc0:loc_i], S_m[loc0:loc_i])
        out[m]["raw"] = [float(x) for x in ellipse_xz(Sw, R_w, conf)]
        k = float((k_t or {}).get(m, 1.0))
        out[m]["scaled"] = [float(x) for x in ellipse_xz(Sw * k if k > 0 else Sw, R_w, conf)]
    return out


def cmd_clips(a) -> int:
    cfg = _load_frozen_config(a.frozen)
    data_root = Path(a.data_root)
    out_root = Path(a.out)
    k_t = cfg.get("k_t_fit") or {}

    report_dirs = discover_report_run_dirs(out_root, REPORT_TAG)
    clips_out = {}
    for clip_id, spec in CLIP_SPECS.items():
        seq, c_start, c_stop, stride = spec["seq"], spec["start"], spec["stop"], spec["stride"]
        if seq not in report_dirs:
            raise SystemExit(f"clip {clip_id}: no `{seq}_*_{REPORT_TAG}` run folder under "
                             f"{out_root}; run `python -m svo.batch report`/`long-drive` first")
        f_start, f_stop = report_dirs[seq]
        if not (f_start <= c_start and c_stop <= f_stop):
            raise SystemExit(f"clip {clip_id}: [{c_start}, {c_stop}) is outside the saved run "
                             f"[{f_start}, {f_stop})")
        cached = load_step_cov(out_root, seq, f_start, f_stop, REPORT_TAG)
        if cached is None or not set(MODELS) <= set(cached["S"]):
            raise SystemExit(f"clip {clip_id}: {seq}_{f_start}-{f_stop}_{REPORT_TAG} has no "
                             f"S_a/S_b in step_cov.npz")
        run_dir = _run_dir(out_root, seq, f_start, f_stop, REPORT_TAG)

        poses = np.asarray(cached["poses"], dtype=np.float64)
        rel_est = sio.relative(poses)
        gt_all = sio.load_poses(Path(data_root) / "poses" / f"{seq}.txt")[f_start:f_stop]
        loc0 = c_start - f_start
        # Re-anchor the estimate onto GT at the clip's first frame (position + orientation),
        # the same technique svo.report._origin_align uses for the headline ATE alignment.
        G = gt_all[loc0] @ np.linalg.inv(poses[loc0])

        replay = _replay_clip_frames(cfg, data_root, seq, c_start, c_stop)
        left, _ = runner.sequence_frames(data_root, seq)

        frames_out = []
        for k_abs in range(c_start, c_stop, stride):
            loc_i = k_abs - f_start
            est_pose = G @ poses[loc_i]
            est_xz = [float(est_pose[0, 3]), float(est_pose[2, 3])]
            gt_xz = [float(gt_all[loc_i][0, 3]), float(gt_all[loc_i][2, 3])]
            R_w = poses[loc_i][:3, :3]
            ellipses = _clip_ellipses(rel_est, cached["S"], cached["step_ok"], loc0, loc_i,
                                      R_w, k_t)

            thumb_rel = f"assets/clips/{clip_id}/frame_{k_abs}.jpg"
            if k_abs in replay:
                img_path, p1, inliers = replay[k_abs]
                img = _draw_inliers(img_path, p1, inliers)
            else:
                img = cv2.imread(str(left[k_abs]), cv2.IMREAD_COLOR)
            _write_thumbnail(img, DOCS_DIR / thumb_rel)

            frames_out.append({"frame": int(k_abs), "thumb": thumb_rel, "est": est_xz,
                               "gt": gt_xz, "ellipse": ellipses})

        clips_out[clip_id] = {
            "run_dir": _rel(REPO_ROOT, run_dir),
            "step_cov": _rel(REPO_ROOT, run_dir / "step_cov.npz"),
            "frames": frames_out,
        }
        print(f"    clip {clip_id}: {len(frames_out)} thumbnails from {seq}_{f_start}-{f_stop}")

    CLIPS_JSON.parent.mkdir(parents=True, exist_ok=True)
    CLIPS_JSON.write_text(json.dumps({"clips": clips_out}, indent=2), encoding="utf-8")
    print(f"wrote {CLIPS_JSON} ({len(clips_out)} clip(s))")
    return 0


# ---------------------------------------------------------------------------------------
# build (the page assembly)
# ---------------------------------------------------------------------------------------

def _span(run_id, text: str) -> str:
    """`text` wrapped so its number can be audited against `run_id`'s ledger row (or plain text
    if there is no row to cite -- never fabricate a citation)."""
    return f'<span data-run="{run_id}">{text}</span>' if run_id else text


def _fmt_pct(v: float) -> str:
    return f"{v:.2f}%"


def _origin_align_xz(gt: np.ndarray, est: np.ndarray) -> np.ndarray:
    """(N, 2) world x-z positions of `est`, rigidly re-anchored onto `gt`'s first pose -- the
    same origin alignment svo.report._origin_align uses for the headline ATE, kept to x-z only
    for the top-down map."""
    G = gt[0] @ np.linalg.inv(est[0])
    aligned = (G[:3, :3] @ est[:, :3, 3].T).T + G[:3, 3]
    return aligned[:, [0, 2]]


def _build_drives(ledger, report_runs: dict, data_root: Path) -> dict:
    """{seq: {"kind", "gt", "est", "t_rel_pct", "r_rel_deg100m"}} for the "All drives" picker:
    full decimated top-down trajectories plus the two plain-label metrics, each carrying the
    run id that measured it (nothing without one)."""
    out = {}
    for seq, info in report_runs.items():
        gt = sio.load_poses(Path(data_root) / "poses" / f"{seq}.txt")[info["start"]:info["stop"]]
        est = rpt.load_poses_est(info["dir"])
        gt_xz = gt[:, [0, 2], 3]
        est_xz = _origin_align_xz(gt, est)
        arm = f"frozen-v1 {rpt.kind_of(seq)}"
        t_rid, t_v = ledger.get(arm, "t_rel_pct", seq)
        r_rid, r_v = ledger.get(arm, "r_rel_deg100m", seq)
        out[seq] = {
            "kind": rpt.display_kind(seq),
            "gt": [[float(x), float(z)] for x, z in decimate(gt_xz, TRAJ_MAX_POINTS)],
            "est": [[float(x), float(z)] for x, z in decimate(est_xz, TRAJ_MAX_POINTS)],
            "t_rel_pct": {"value": t_v, "run_ids": [t_rid]} if t_rid else None,
            "r_rel_deg100m": {"value": r_v, "run_ids": [r_rid]} if r_rid else None,
        }
    return out


def _render_drives_table(drives: dict) -> str:
    rows = []
    for seq in sorted(drives):
        d = drives[seq]
        t, r = d.get("t_rel_pct"), d.get("r_rel_deg100m")
        t_html = _span(t["run_ids"][0], _fmt_pct(t["value"])) if t else "n/a"
        r_html = _span(r["run_ids"][0], f"{r['value']:.2f}") if r else "n/a"
        rows.append(f"<tr><td>{seq}</td><td>{d['kind']}</td><td>{t_html}</td>"
                   f"<td>{r_html}</td></tr>")
    return ("<table><thead><tr><th>sequence</th><th>kind</th>"
            "<th>distance error (t_rel, %)</th><th>rotation error (deg / 100 m)</th></tr>"
            "</thead><tbody>" + "".join(rows) + "</tbody></table>")


def _render_headline(ledger, head: dict) -> str:
    """The three result lines plus the A1 one-liner (first on the page), each
    number cited from `head` (svo.demo.headline) or, for the A1 2x2, directly from the ledger --
    every <span data-run=...> wraps exactly one number so its own value is auditable."""
    lines = []
    core_seq = next((s for s in ("05", "07", "09", "10") if f"t_rel_pct_{s}" in head), None)
    if core_seq:
        item = head[f"t_rel_pct_{core_seq}"]
        txt = (f"Tested on all seven driving recordings, this estimator keeps its distance "
              f"error small on six of them (e.g. "
              f"{_span(item['run_ids'][0], _fmt_pct(item['value']))} on a city drive)")
        if item.get("baseline_value") is not None and len(item["run_ids"]) > 1:
            txt += (f", far below a constant-velocity guess on the same drive "
                   f"({_span(item['run_ids'][1], _fmt_pct(item['baseline_value']))})")
        lines.append(f"<p>{txt}.</p>")

    seq01, ego, inl = (head.get("t_rel_pct_01"), head.get("seq01_ego_inconsistent_share_median"),
                       head.get("seq01_inliers_median"))
    if seq01 and ego and inl:
        err_span = _span(seq01["run_ids"][0], _fmt_pct(seq01["value"]))
        ego_span = _span(ego["run_ids"][0], f"{ego['value'] * 100:.0f}%")
        inl_span = _span(inl["run_ids"][0], f"{inl['value']:.0f}")
        lines.append(
            f"<p>On the seventh, a fast highway drive with a passing car, it fails "
            f"({err_span} error): in the failure window, a median {ego_span} of the "
            f"{inl_span} points it tracked sat on the passing car rather than the static "
            f"scene.</p>")

    a_f, b_f = head.get("sigma_too_small_factor_a"), head.get("sigma_too_small_factor_b")
    if a_f and b_f:
        lo, hi = sorted([a_f, b_f], key=lambda d: d["value"])
        lo_span = _span(lo["run_ids"][0], "{:.0f}".format(lo["value"]))
        hi_span = _span(hi["run_ids"][0], "{:.0f}".format(hi["value"]))
        lines.append(
            f"<p>Its own error bars (the width of its confidence interval) were also far too "
            f"narrow: about {lo_span} to {hi_span} times too narrow.</p>")

    a_, b_ = (ledger.get("post-hoc A1 model (a)", "k_t_model_a", CONFOUND_SEQ_LABEL),
             ledger.get("post-hoc A1 model (b)", "k_t_model_b", CONFOUND_SEQ_LABEL))
    a2, b2 = (ledger.get("post-hoc A1 model (a2)", "k_t_model_a2", CONFOUND_SEQ_LABEL),
             ledger.get("post-hoc A1 model (b2)", "k_t_model_b2", CONFOUND_SEQ_LABEL))
    if all(x[0] for x in (a_, b_, a2, b2)):
        lines.append(
            "<p>That raw comparison is confounded with a difference in assumed noise scale, "
            "not only whether depth noise is modelled: holding the scale fixed, modelling "
            "stereo depth noise makes the estimate MORE honest, not less -- from "
            f"{_span(a_[0], '{:.1f}'.format(a_[1]))} to "
            f"{_span(b2[0], '{:.1f}'.format(b2[1]))} at one noise scale, and from "
            f"{_span(a2[0], '{:.1f}'.format(a2[1]))} to "
            f"{_span(b_[0], '{:.1f}'.format(b_[1]))} at the other (see \"For the technical "
            "reader\" below).</p>")

    lines.append("<p>Accuracy is not the contribution here: the test of whether the "
                 "estimator's confidence is honest is.</p>")
    return "\n".join(lines)


def _render_gallery_frame(seq: str, info: dict, step_i: int, cfg: dict, data_root: Path):
    """Redraw one already-measured VO step's inliers (green) / rejected tracks (red), the same
    technique svo.report.render_worst_frame and svo.demo's own _replay_clip_frames use: a
    replay of two already-run frames through the SAME frozen config, not a new measurement."""
    left, right = runner.sequence_frames(Path(data_root), seq)
    k0, k1 = info["start"] + step_i, info["start"] + step_i + 1
    calib = sio.load_calib(Path(data_root) / "sequences" / seq / "calib.txt")
    vo = VisualOdometry(calib.K, calib.baseline, cfg)
    vo.process(runner.read_gray(left[k0]), runner.read_gray(right[k0]))
    vo.process(runner.read_gray(left[k1]), runner.read_gray(right[k1]))
    step = vo.last_step
    if step is None:
        return cv2.imread(str(left[k1]), cv2.IMREAD_COLOR)
    inliers = np.asarray(step["result"].inliers, dtype=bool)
    p1 = np.asarray(step["p1"], dtype=np.float64)
    return _draw_inliers(left[k1], p1, inliers)


def _build_gallery(ledger, report_runs: dict, cfg: dict, data_root: Path,
                   n: int = GALLERY_N) -> list:
    gallery = []
    for rank, (err, seq, info, step_i) in enumerate(rpt.worst_frames(report_runs, n), start=1):
        frame_abs = info["start"] + step_i + 1
        fname = f"{GALLERY_PREFIX}_{rank}_seq{seq}_frame{frame_abs}.jpg"
        img = _render_gallery_frame(seq, info, step_i, cfg, data_root)
        _write_thumbnail(img, ASSETS_DIR / fname)
        seq_rid, _ = ledger.get(f"frozen-v1 {rpt.kind_of(seq)}", "t_rel_pct", seq)
        gallery.append({"rank": rank, "seq": seq, "kind": rpt.display_kind(seq),
                        "frame": frame_abs, "err_m": err, "thumb": f"assets/{fname}",
                        "seq_run_id": seq_rid})
    return gallery


def _render_gallery_html(ledger, gallery: list) -> str:
    if not gallery:
        return "<p>No gallery frames available yet.</p>"
    figs = []
    for g in gallery:
        seq_v = ledger.get(f"frozen-v1 {rpt.kind_of(g['seq'])}", "t_rel_pct", g["seq"])[1]
        seq_span = _span(g["seq_run_id"], _fmt_pct(seq_v)) if g["seq_run_id"] else "n/a"
        figs.append(
            f'<figure><img src="{g["thumb"]}" alt="worst-frame crop, sequence {g["seq"]}, '
            f'frame {g["frame"]}" width="400">'
            f'<figcaption>sequence {g["seq"]} ({g["kind"]}) overall distance error {seq_span}; '
            f'this frame ({g["frame"]}) had an unusually large step translation error of about '
            f'{g["err_m"] * 100:.0f} cm, one of a few sampled from distinct events, not logged '
            f'as its own row.</figcaption></figure>')
    return '<div class="gallery">' + "".join(figs) + "</div>"


def _nees_histogram(report_runs: dict, k_t_fit: dict, bins: int = NEES_HIST_BINS,
                    xmax: float = NEES_HIST_XMAX) -> dict:
    """Pooled per-window translation NEES after k_t, across report sequences EXCLUDING the
    highway failure (shown separately, not pooled in) -- a different rendering of the same
    already-saved per-window values `results/figures/nees_calibration.png` plots, drawn here on
    a canvas instead of embedding that PNG (which lives outside docs/ and is far wider than the
    400 px thumbnail budget); no new number is measured, so nothing here is logged."""
    recs = rpt.pooled_window_recs(report_runs, exclude=("01",))
    edges = np.linspace(0.0, xmax, bins + 1)
    xs = np.linspace(0.0, xmax, 200)
    out = {"n_windows": int(len(recs))}
    for m in MODELS:
        k = float((k_t_fit or {}).get(m, 1.0))
        vals = np.array([r[f"nees_t_{m}"] for r in recs], dtype=np.float64)
        scaled = np.clip(vals / k if k > 0 else vals, 0.0, xmax)
        density, _ = np.histogram(scaled, bins=edges, density=True) if len(scaled) else \
            (np.zeros(bins), edges)
        out[m] = {"edges": [float(x) for x in edges], "density": [float(c) for c in density]}
    out["chi2_3_pdf"] = {"x": [float(x) for x in xs], "y": [float(chi2(3).pdf(x)) for x in xs]}
    return out


def _render_technical(ledger) -> str:
    """"For the technical reader": the A1 2x2, the
    MAD/q90 deviation and the A3 window-scale rule, each number cited straight from the ledger
    the same way svo.report.build_readme_block cites README's copy of this story."""
    parts = []
    a_ = ledger.get("frozen-v1 model (a)", "k_t_model_a", "03+06+00")
    b_ = ledger.get("frozen-v1 model (b)", "k_t_model_b", "03+06+00")
    a2 = ledger.get("post-hoc A1 model (a2)", "k_t_model_a2", CONFOUND_SEQ_LABEL)
    b2 = ledger.get("post-hoc A1 model (b2)", "k_t_model_b2", CONFOUND_SEQ_LABEL)
    res = ledger.get("post-hoc A1 residual scale", "residual_scale_px_median", CONFOUND_SEQ_LABEL)
    if all(x[0] for x in (a_, b_, a2, b2)):
        rows = "".join(
            f"<tr><td>{label}</td><td>{_span(rid, '{:.1f}'.format(v))}</td></tr>"
            for label, (rid, v) in (
                ("(a) reprojection-only, own residual scale", a_),
                ("(a2) reprojection-only, at (b)'s asserted scale", a2),
                ("(b) landmark-aware, own (frozen) scale", b_),
                ("(b2) landmark-aware, at (a)'s own residual scale", b2)))
        res_html = (f" (model (a)'s own per-step residual scale, median "
                   f"{_span(res[0], '{:.3f} px'.format(res[1]))})" if res[0] else "")
        parts.append(
            "<h3>Is model (b) more honest once the noise-scale confound is removed?</h3>"
            "<table><thead><tr><th>model</th><th>k_t (tuning windows)</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>"
            f"<p>Model (b) was originally given a noise scale about 7x smaller than what model "
            f"(a) measures from its own residual{res_html}. Holding the scale fixed and only "
            "toggling whether the depth-noise (landmark) term is modelled flips the sign: "
            "modelling it makes the covariance MORE honest in both pairings, not less -- the "
            "opposite of the raw, confounded comparison's sign (post-hoc, 2026-06-12).</p>")

    bmad = ledger.get(f"frozen-v1 model ({MAD_MODEL})", f"k_t_model_{MAD_MODEL}", "03+06+00")
    if bmad[0] and b_[0]:
        parts.append(
            "<p>A pre-registered but since-superseded noise estimator (the MAD of the "
            "forward-backward LK residual) would have given model (b) a much larger correction "
            f"instead: k_t = {_span(bmad[0], '{:.1f}'.format(bmad[1]))}, against "
            f"{_span(b_[0], '{:.1f}'.format(b_[1]))} for the frozen (q90-based) estimator -- a "
            "sigma lower bound, so a k upper bound; never frozen, kept here only for "
            "context.</p>")

    strict = ledger.get("post-hoc A3 GT floor", "stationary_frames_strict", FLOOR_SEQ_LABEL)
    if strict[0]:
        parts.append(
            "<p>Ground truth itself is noisy: on the longest strictly-stationary stretch "
            f"pooled over sequences {FLOOR_SEQ_LABEL.replace('+', ' and ')} "
            f"({_span(strict[0], '{:.0f} frames'.format(strict[1]))}), translation NEES is "
            "testable against this floor at the same WINDOW scale the NEES test itself uses "
            "(post-hoc, 2026-06-12); under the original per-step rule it was not.</p>")

    parts.append(
        '<p>See the full write-up in <a href="https://github.com/farrellsid/kitti-stereo-vo-test/blob/main/README.md">README.md</a>, '
        '<a href="https://github.com/farrellsid/kitti-stereo-vo-test/blob/main/docs/HOW-IT-WORKS.md">how it was built</a>, '
        '<a href="https://github.com/farrellsid/kitti-stereo-vo-test/blob/main/docs/DESIGN.md">design decisions</a> and '
        '<a href="https://github.com/farrellsid/kitti-stereo-vo-test/blob/main/docs/derivations.md">the derivations</a>.</p>')
    return "\n".join(parts)


def _render_footer() -> str:
    return (
        "<footer>"
        '<p>KITTI odometry (Geiger, Lenz, Urtasun, CVPR 2012), released under '
        '<a href="https://creativecommons.org/licenses/by-nc-sa/3.0/">CC BY-NC-SA 3.0</a> '
        '(<a href="https://www.cvlibs.net/datasets/kitti/">dataset site</a>): non-commercial '
        "use with attribution, a link to the licence, a statement of changes, and share-alike "
        "for anything derived from it. Frame thumbnails on this page are downscaled and "
        "annotated (inlier dots); trajectories are plotted from KITTI ground truth and from "
        'this estimator\'s own output. These KITTI-derived thumbnails and trajectories, like '
        "the source dataset itself, are released under CC BY-NC-SA 3.0. See "
        '<a href="assets/LICENSE">assets/LICENSE</a>.</p>'
        "<p>This project's code is MIT licensed. Built with AI coding assistance (Claude). I "
        "chose the questions, made the design calls and checked the results. The page makes "
        "no external requests and does no tracking. Everything on it is inlined in this file "
        "or loaded from this same site.</p>"
        "</footer>")


_DEMO_SCRIPT = r"""
(function () {
  var DATA = window.DEMO_DATA;

  function bounds(lists) {
    var xs = [], zs = [];
    lists.forEach(function (pts) { pts.forEach(function (p) { xs.push(p[0]); zs.push(p[1]); }); });
    if (!xs.length) { xs = [0]; zs = [0]; }
    return { minX: Math.min.apply(null, xs), maxX: Math.max.apply(null, xs),
             minZ: Math.min.apply(null, zs), maxZ: Math.max.apply(null, zs) };
  }

  function makeTransform(b, w, h, pad) {
    var spanX = Math.max(b.maxX - b.minX, 1e-6), spanZ = Math.max(b.maxZ - b.minZ, 1e-6);
    var scale = Math.min((w - 2 * pad) / spanX, (h - 2 * pad) / spanZ);
    var cx = (b.minX + b.maxX) / 2, cz = (b.minZ + b.maxZ) / 2;
    return function (x, z) { return [w / 2 + (x - cx) * scale, h / 2 - (z - cz) * scale]; };
  }

  function drawPath(ctx, pts, tf, color) {
    if (!pts.length) return;
    ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.beginPath();
    pts.forEach(function (p, i) {
      var xy = tf(p[0], p[1]);
      if (i === 0) ctx.moveTo(xy[0], xy[1]); else ctx.lineTo(xy[0], xy[1]);
    });
    ctx.stroke();
  }

  function drawEllipse(ctx, tf, scalePx, cx, cz, a, b, angle, color) {
    var c = tf(cx, cz);
    ctx.save();
    ctx.translate(c[0], c[1]);
    ctx.rotate(-angle);
    ctx.strokeStyle = color; ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.ellipse(0, 0, Math.max(a * scalePx, 1), Math.max(b * scalePx, 1), 0, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.restore();
  }

  // ---- "Watch it drive" clip scrubber ----
  var clipSelect = document.getElementById('clip-select');
  var clipImg = document.getElementById('clip-frame');
  var clipCanvas = document.getElementById('clip-map');
  var clipSlider = document.getElementById('clip-slider');
  var clipPlay = document.getElementById('clip-play');
  var clipScaled = document.getElementById('clip-scaled');
  var clipModelB = document.getElementById('clip-model-b');
  var clipCaption = document.getElementById('clip-caption');
  var clipTimer = null;

  function currentClip() { return DATA.clips[clipSelect.value]; }

  function renderClip() {
    var clip = currentClip();
    if (!clip || !clip.frames.length) return;
    var frames = clip.frames;
    var i = Math.min(parseInt(clipSlider.value, 10) || 0, frames.length - 1);
    var f = frames[i];
    clipImg.src = f.thumb;
    var ctx = clipCanvas.getContext('2d');
    ctx.clearRect(0, 0, clipCanvas.width, clipCanvas.height);
    var gt = frames.map(function (fr) { return fr.gt; });
    var est = frames.slice(0, i + 1).map(function (fr) { return fr.est; });
    var b = bounds([gt, est]);
    var tf = makeTransform(b, clipCanvas.width, clipCanvas.height, 20);
    drawPath(ctx, gt, tf, '#333333');
    drawPath(ctx, est, tf, '#d6604d');
    var model = clipModelB.checked ? 'b' : 'a';
    var kind = clipScaled.checked ? 'scaled' : 'raw';
    var ell = f.ellipse && f.ellipse[model] ? f.ellipse[model][kind] : null;
    if (ell) {
      var scalePx = Math.min((clipCanvas.width - 40) / Math.max(b.maxX - b.minX, 1e-6),
                             (clipCanvas.height - 40) / Math.max(b.maxZ - b.minZ, 1e-6));
      drawEllipse(ctx, tf, scalePx, f.est[0], f.est[1], ell[0], ell[1], ell[2], '#4393c3');
    }
    clipCaption.textContent = 'frame ' + f.frame + ' (' + (i + 1) + ' of ' + frames.length +
      ' shown), model (' + model + '), ' +
      (clipScaled.checked ? 'x sqrt(k) scaled' : 'raw') + ' uncertainty ellipse.';
  }

  function stopPlay() {
    if (clipTimer) { clearInterval(clipTimer); clipTimer = null; clipPlay.textContent = 'Play'; }
  }

  function initClip() {
    stopPlay();
    var clip = currentClip();
    clipSlider.max = clip ? Math.max(clip.frames.length - 1, 0) : 0;
    clipSlider.value = 0;
    renderClip();
  }

  clipSelect.addEventListener('change', initClip);
  clipSlider.addEventListener('input', renderClip);
  [clipScaled, clipModelB].forEach(function (el) { el.addEventListener('change', renderClip); });
  clipPlay.addEventListener('click', function () {
    if (clipTimer) { stopPlay(); return; }
    clipPlay.textContent = 'Pause';
    clipTimer = setInterval(function () {
      var clip = currentClip();
      var next = (parseInt(clipSlider.value, 10) || 0) + 1;
      if (next >= clip.frames.length) { stopPlay(); return; }
      clipSlider.value = next;
      renderClip();
    }, 220);
  });

  // ---- "All drives" picker ----
  var driveSelect = document.getElementById('drive-select');
  var driveCanvas = document.getElementById('drive-map');

  function renderDrive() {
    var d = DATA.drives[driveSelect.value];
    if (!d) return;
    var ctx = driveCanvas.getContext('2d');
    ctx.clearRect(0, 0, driveCanvas.width, driveCanvas.height);
    var b = bounds([d.gt, d.est]);
    var tf = makeTransform(b, driveCanvas.width, driveCanvas.height, 24);
    drawPath(ctx, d.gt, tf, '#333333');
    drawPath(ctx, d.est, tf, '#d6604d');
  }
  driveSelect.addEventListener('change', renderDrive);

  // ---- NEES calibration histograms (pooled report sequences, excluding the highway failure) ----
  function renderHist(canvasId, hist) {
    var canvas = document.getElementById(canvasId);
    if (!canvas || !hist) return;
    var ctx = canvas.getContext('2d');
    var w = canvas.width, h = canvas.height, pad = 24;
    ctx.clearRect(0, 0, w, h);
    var edges = hist.edges, density = hist.density;
    var pdf = DATA.nees_hist.chi2_3_pdf;
    var ymax = Math.max.apply(null, density.concat(pdf.y)) * 1.1 || 1;
    var xmax = edges[edges.length - 1];
    function px(x) { return pad + (x / xmax) * (w - 2 * pad); }
    function py(y) { return h - pad - (y / ymax) * (h - 2 * pad); }
    ctx.fillStyle = '#4393c3';
    for (var i = 0; i < density.length; i++) {
      var x0 = px(edges[i]), x1 = px(edges[i + 1]);
      ctx.fillRect(x0, py(density[i]), Math.max(x1 - x0 - 1, 1), py(0) - py(density[i]));
    }
    ctx.strokeStyle = '#b2182b'; ctx.lineWidth = 1.5; ctx.beginPath();
    pdf.x.forEach(function (x, i) {
      var xy = [px(x), py(pdf.y[i])];
      if (i === 0) ctx.moveTo(xy[0], xy[1]); else ctx.lineTo(xy[0], xy[1]);
    });
    ctx.stroke();
  }

  initClip();
  renderDrive();
  if (DATA.nees_hist) {
    renderHist('nees-a', DATA.nees_hist.a);
    renderHist('nees-b', DATA.nees_hist.b);
  }
})();
"""


def render_demo_page(ctx: dict) -> str:
    """The real docs/index.html markup, in page order: title, the plain
    problem sentence (the page's first <p>, jargon-free), the headline result lines, the
    "Watch it drive" scrubber, the "All drives" picker, the worst-frame gallery, "for the
    technical reader" and the footer licence block. Only the data the client-side script
    actually manipulates (clips, drive trajectories, the NEES histogram bins) travels as an
    inlined JS object (no fetch, no external src); everything else is plain, pre-rendered HTML,
    exactly like the equivalent numbers in README.md.
    """
    payload = _json_inline(ctx["data"])
    clip_options = "".join(f'<option value="{c}">{c}</option>' for c in ctx["clip_ids"])
    drive_options = "".join(f'<option value="{s}">{s}</option>' for s in ctx["drive_options"])
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tracking a car's path from two cameras alone, no GPS</title>
<style>
body {{ font-family: system-ui, sans-serif; max-width: 920px; margin: 0 auto; padding: 1.5em;
       color: #1a1a1a; }}
h1, h2, h3 {{ line-height: 1.25; }}
table {{ border-collapse: collapse; margin: 1em 0; }}
td, th {{ border: 1px solid #ccc; padding: 0.3em 0.6em; text-align: left; }}
figure {{ display: inline-block; width: 220px; margin: 0.5em; vertical-align: top; }}
figure img {{ width: 100%; height: auto; display: block; }}
figcaption {{ font-size: 0.85em; color: #444; }}
.scrubber-row {{ display: flex; gap: 1em; flex-wrap: wrap; align-items: flex-start; }}
.scrubber-row img {{ max-width: 360px; height: auto; }}
canvas {{ border: 1px solid #ccc; background: #fff; max-width: 100%; height: auto; }}
footer {{ margin-top: 2em; font-size: 0.85em; color: #555; border-top: 1px solid #ccc;
         padding-top: 1em; }}
</style>
</head>
<body>
<h1>Tracking a car's path from two cameras alone, no GPS</h1>
<p>{PROBLEM_SENTENCE}</p>
{ctx['headline_html']}

<h2>Watch it drive</h2>
<p>Two short, precomputed clips (a fixed rule chosen before looking at the result): the city
drive's opening 150 frames, every third frame, and the highway drive's failure window, every
frame.</p>
<label>Clip: <select id="clip-select">{clip_options}</select></label>
<div class="scrubber-row">
  <img id="clip-frame" alt="clip frame" width="360">
  <canvas id="clip-map" width="320" height="320"></canvas>
</div>
<p>
  <button id="clip-play" type="button">Play</button>
  <input id="clip-slider" type="range" min="0" value="0" style="width:300px">
  <label><input type="checkbox" id="clip-scaled" checked> x sqrt(k) (vs raw)</label>
  <label><input type="checkbox" id="clip-model-b" checked> model (b) (vs model (a))</label>
</p>
<p id="clip-caption"></p>

<h2>All drives</h2>
<p>Every recorded drive, full ground truth against the estimate (the estimate re-anchored to
ground truth at the first frame only, so early heading error is not hidden).</p>
<label>Drive: <select id="drive-select">{drive_options}</select></label>
<canvas id="drive-map" width="420" height="420"></canvas>
{ctx['drives_table_html']}

<h2>Why the highway drive failed</h2>
{ctx['gallery_html']}

<details>
<summary>For the technical reader</summary>
{ctx['technical_html']}
<h3>NEES calibration (pooled report sequences, excluding the highway failure)</h3>
<p>Window translation NEES after the frozen k_t, model (a) left, model (b) right; the smooth
curve is the chi-squared distribution with three degrees of freedom, the target if the
covariance is honest. The highway failure is shown separately in the result lines above.</p>
<div class="scrubber-row">
  <canvas id="nees-a" width="320" height="220"></canvas>
  <canvas id="nees-b" width="320" height="220"></canvas>
</div>
</details>

{ctx['footer_html']}

<script>
window.DEMO_DATA = {payload};
{_DEMO_SCRIPT}
</script>
</body>
</html>
"""


def _apply_blur_boxes(assets_dir: Path, boxes_path) -> int:
    """Box-blur named regions of named thumbnails under `assets_dir` (for a by-eye privacy
    check, if a legible plate or face is ever found): {file: [[x0, y0, x1, y1], ...]}. Applied
    AFTER the page and thumbnails are written, so a blur never changes which files exist."""
    data = json.loads(Path(boxes_path).read_text(encoding="utf-8"))
    n = 0
    for fname, boxes in data.items():
        for p in sorted(Path(assets_dir).rglob(fname)):
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            for x0, y0, x1, y1 in boxes:
                x0, y0 = max(int(x0), 0), max(int(y0), 0)
                x1, y1 = min(int(x1), w), min(int(y1), h)
                if x1 > x0 and y1 > y0:
                    img[y0:y1, x0:x1] = cv2.GaussianBlur(img[y0:y1, x0:x1], (0, 0), sigmaX=15)
            _write_thumbnail(img, p, max_width=w)
            n += 1
    return n


def cmd_build(a) -> int:
    removed_legacy = False
    if getattr(a, "remove_legacy", False) and LEGACY_DEMO_DIR.exists():
        shutil.rmtree(LEGACY_DEMO_DIR)
        removed_legacy = True

    cfg = _load_frozen_config(a.frozen)
    k_t_fit = cfg.get("k_t_fit") or {}
    data_root = Path(a.data_root)
    out_root = Path(a.out)

    ledger = rpt.Ledger.load(LEDGER_PATH)
    report_runs = rpt.discover_report_runs(out_root)
    if not report_runs:
        raise SystemExit(f"no report run folders under {out_root}; run "
                         "`python -m svo.batch report`/`long-drive` first")
    if not CLIPS_JSON.is_file():
        raise SystemExit(f"{CLIPS_JSON} missing; run `python -m svo.demo clips` first")
    clips_data = json.loads(CLIPS_JSON.read_text(encoding="utf-8"))["clips"]

    head = headline(ledger)
    drives = _build_drives(ledger, report_runs, data_root)
    gallery = _build_gallery(ledger, report_runs, cfg, data_root)
    nees_hist = _nees_histogram(report_runs, k_t_fit)

    demo_data = {
        "clips": clips_data,
        "drives": {s: {"kind": d["kind"], "gt": d["gt"], "est": d["est"]}
                  for s, d in drives.items()},
        "nees_hist": nees_hist,
    }
    html = render_demo_page({
        "headline_html": _render_headline(ledger, head),
        "drives_table_html": _render_drives_table(drives),
        "drive_options": sorted(drives),
        "gallery_html": _render_gallery_html(ledger, gallery),
        "technical_html": _render_technical(ledger),
        "footer_html": _render_footer(),
        "clip_ids": list(clips_data),
        "data": demo_data,
    })

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / "index.html").write_text(html, encoding="utf-8")
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    (ASSETS_DIR / "LICENSE").write_text(DEMO_LICENSE_TEXT, encoding="utf-8")

    if getattr(a, "blur_boxes", None):
        n = _apply_blur_boxes(ASSETS_DIR, a.blur_boxes)
        print(f"blurred {n} thumbnail(s) named in {a.blur_boxes}")

    print(f"wrote {DOCS_DIR / 'index.html'}: {len(report_runs)} drive(s), {len(gallery)} "
         f"gallery thumbnail(s){' (legacy demo/ removed)' if removed_legacy else ''}")
    return 0


# ---------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m svo.demo")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("clips", help="replay the two demo clips through the frozen VO; write "
                                     "docs/assets/clips.json + thumbnails")
    c.add_argument("--data-root", default=str(runner.DEFAULT_DATA_ROOT))
    c.add_argument("--frozen", default=str(FROZEN_PATH))
    c.add_argument("--out", default=str(runner.DEFAULT_OUT))

    b = sub.add_parser("build", help="assemble docs/index.html from the ledger, the saved "
                                     "report runs and docs/assets/clips.json")
    b.add_argument("--data-root", default=str(runner.DEFAULT_DATA_ROOT))
    b.add_argument("--frozen", default=str(FROZEN_PATH))
    b.add_argument("--out", default=str(runner.DEFAULT_OUT))
    b.add_argument("--remove-legacy", action="store_true",
                   help="delete the legacy demo/index.html, demo/assets/* and the empty demo/ "
                        "folder")
    b.add_argument("--blur-boxes", default=None,
                   help="JSON {filename: [[x0,y0,x1,y1], ...]} of boxes to blur on named "
                        "thumbnails under docs/assets, applied after the page is built")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    return {"clips": cmd_clips, "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
