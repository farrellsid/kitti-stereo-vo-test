"""Report builder behaviour in svo/report.py.

Interface (svo.report):
- display_kind(seq) -> "city" (05, 07, 09, 10), "highway" (01), "long drive" (02, 08).
- worst_frames(report_runs, n) keeps its return format, a list of (err, seq, info, step_i)
  sorted worst first, and returns at most one frame per 100-frame span per sequence: worst
  remaining frame first, and no two returned frames of one sequence share a span step_i // 100
  (a "at least 100 steps apart" rule also satisfies this). It gets per-step errors through the
  module-level per_frame_translation_errors(seq, info), which the test replaces.
- pooled_window_recs(report_runs, exclude=()) -> windows of every run except those in exclude,
  read through the module-level load_window_recs(dir), which the test replaces.
- build_demo is gone, or at least build() no longer calls it (the demo moved to svo/demo.py).
"""
import inspect

import numpy as np
import pytest

report = pytest.importorskip("svo.report")
if not hasattr(report, "display_kind"):
    pytest.skip("svo.report.display_kind not built yet", allow_module_level=True)


def test_display_kind_labels():
    for s in ("05", "07", "09", "10"):
        assert report.display_kind(s) == "city"
    assert report.display_kind("01") == "highway"
    for s in ("02", "08"):
        assert report.display_kind(s) == "long drive"


def test_worst_frames_one_per_event(monkeypatch):
    # seq 01: one event at steps 453-468 (worst 461), a second, smaller one at 700;
    # seq 05: one bad step at 10. Everything else is tiny. The old rule returned 6 frames from
    # the 01 event alone.
    e01 = np.full(1100, 0.01)
    e01[453:469] = 5.0
    e01[461] = 9.0
    e01[700] = 3.0
    e05 = np.full(2760, 0.01)
    e05[10] = 2.0
    errs = {"01": e01, "05": e05}
    monkeypatch.setattr(report, "per_frame_translation_errors", lambda seq, info: errs[seq])
    runs = {"01": {"dir": "d01", "start": 0, "stop": 1101},
            "05": {"dir": "d05", "start": 0, "stop": 2761}}
    got = report.worst_frames(runs, 3)
    assert [(g[1], int(g[3])) for g in got] == [("01", 461), ("01", 700), ("05", 10)]
    many = report.worst_frames(runs, 40)
    for seq in ("01", "05"):
        idx = sorted(int(g[3]) for g in many if g[1] == seq)
        spans = [i // 100 for i in idx]
        assert len(spans) == len(set(spans)), (seq, idx)


def test_pooled_window_recs_excludes(monkeypatch):
    monkeypatch.setattr(report, "load_window_recs", lambda d: [{"src": str(d)}])
    runs = {"01": {"dir": "d01"}, "05": {"dir": "d05"}, "07": {"dir": "d07"}}
    got = report.pooled_window_recs(runs, exclude=("01",))
    assert sorted(r["src"] for r in got) == ["d05", "d07"]
    assert sorted(r["src"] for r in report.pooled_window_recs(runs)) == ["d01", "d05", "d07"]


def test_build_no_longer_builds_the_legacy_demo():
    if hasattr(report, "build_demo"):
        assert "build_demo(" not in inspect.getsource(report.build)
