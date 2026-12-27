"""The pure functions of the demo page, svo/demo.py.

Interface (svo.demo):
- ellipse_xz(S6, R_w, conf=0.95) -> (a, b, angle): the 2D x-z translation ellipse in the world
  frame. Rotate the 3x3 translation block S6[3:, 3:] by R_w (R_w S R_w^T), keep rows/cols x and
  z, semi-axes sqrt(chi2(2).ppf(conf) * eigenvalue). `angle` (rad) is the direction of axis `a`
  measured from the world x axis in the x-z plane (either sense of rotation).
- decimate(xy, max_points) -> (M, 2) with M <= max_points, first and last point kept.
- thumbnail(img, max_width=400) -> image array (or encoded JPEG/PNG bytes), at most max_width
  wide, aspect ratio kept to within 1 px.
- headline(ledger) -> {name: {"run_ids": [...], ...}}: ledger is an svo.report.Ledger; every
  value carries a non-empty list of run ids that exist in that ledger; nothing without one.
- render_html(data) -> str for ANY JSON-serialisable dict: the data inlined in the page as a JS
  object (no fetch), no external src, so the page works from file://.
"""
import math
import re

import numpy as np
import pytest

demo = pytest.importorskip("svo.demo")
report = pytest.importorskip("svo.report")

import cv2  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from scipy.stats import chi2  # noqa: E402

Q = chi2(2).ppf(0.95)       # 5.991...


def extents(a, b, th):
    """Half-widths of the ellipse's bounding box along world x and world z."""
    return (math.sqrt((a * math.cos(th)) ** 2 + (b * math.sin(th)) ** 2),
            math.sqrt((a * math.sin(th)) ** 2 + (b * math.cos(th)) ** 2))


def test_ellipse_semi_axes_and_yaw_swap():
    sx, sy, sz = 0.3, 5.0, 0.1                     # y must not leak into the x-z ellipse
    S6 = np.diag([1e-4, 1e-4, 1e-4, sx ** 2, sy ** 2, sz ** 2])
    a, b, th = demo.ellipse_xz(S6, np.eye(3))
    assert sorted([a, b]) == pytest.approx(sorted([math.sqrt(Q) * sx, math.sqrt(Q) * sz]),
                                           rel=1e-9)
    ex, ez = extents(a, b, th)
    assert ex == pytest.approx(math.sqrt(Q) * sx, rel=1e-6)
    assert ez == pytest.approx(math.sqrt(Q) * sz, rel=1e-6)
    R = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    a2, b2, th2 = demo.ellipse_xz(S6, R)
    ex2, ez2 = extents(a2, b2, th2)
    assert ex2 == pytest.approx(math.sqrt(Q) * sz, rel=1e-6)
    assert ez2 == pytest.approx(math.sqrt(Q) * sx, rel=1e-6)


def test_decimate_keeps_endpoints_and_budget():
    rng = np.random.default_rng(0)
    xy = np.cumsum(rng.normal(0, 1, (4661, 2)), axis=0)
    for mp in (1000, 37, 2):
        out = np.asarray(demo.decimate(xy, mp))
        assert 2 <= len(out) <= mp
        assert np.array_equal(out[0], xy[0]) and np.array_equal(out[-1], xy[-1])
    short = np.asarray(demo.decimate(xy[:10], 1000))
    assert np.array_equal(short[0], xy[0]) and np.array_equal(short[-1], xy[9])


def _shape(t):
    if isinstance(t, (bytes, bytearray)):
        t = cv2.imdecode(np.frombuffer(bytes(t), np.uint8), cv2.IMREAD_UNCHANGED)
    return np.asarray(t).shape[:2]


def test_thumbnail_keeps_aspect():
    img = np.zeros((376, 1241, 3), np.uint8)
    img[100:200, 300:700] = 255
    h, w = _shape(demo.thumbnail(img, max_width=400))
    assert w == 400
    assert abs(h - 376 * 400 / 1241) <= 1.0
    h, w = _shape(demo.thumbnail(img))
    assert w <= 400 and abs(h / w - 376 / 1241) * w <= 1.0


def test_headline_only_cited_values():
    full = report.Ledger.load(report.CSV_PATH)
    ids = {r["run_id"] for r in full.rows}
    got = demo.headline(full)
    assert isinstance(got, dict) and got
    for name, item in got.items():
        assert isinstance(item, dict) and item.get("run_ids"), name
        assert set(item["run_ids"]) <= ids, name
    assert demo.headline(report.Ledger([])) == {}


def test_render_html_is_self_contained():
    data = {"marker": "zz-unique-1234", "series": [[0.0, 1.5], [2.0, 3.25]], "nested": {"k": 7}}
    html = demo.render_html(data)
    assert isinstance(html, str)
    assert "zz-unique-1234" in html and "3.25" in html
    assert "fetch(" not in html and "XMLHttpRequest" not in html
    low = html.lower()
    assert not re.search(r"\bsrc\s*=\s*[\"']?\s*(https?:)?//", low)
    assert not re.search(r"<link\b[^>]*href\s*=\s*[\"']?\s*(https?:)?//", low)
