"""Unit tests for svo.experiments.log_run: run_id sequencing, headers, commit/dirty suffix."""
import csv

import pytest

exp = pytest.importorskip("svo.experiments")


def _row(**kw):
    base = {"arm": "classical tuned", "metric": "t_rel_pct", "value": 4.2,
            "baseline_run_id": "", "outcome": "baseline", "notes": "", "config_hash": "",
            "sequence": "03", "frames": "0-100"}
    base.update(kw)
    return base


def test_log_run_assigns_sequential_ids_and_keeps_header_once(tmp_path, monkeypatch):
    monkeypatch.setattr(exp, "_git_commit", lambda: "abc1234")
    path = tmp_path / "experiments.csv"

    ids1 = exp.log_run([_row(metric="t_rel_pct"), _row(metric="r_rel")], path=path)
    assert ids1 == ["r001", "r002"]

    ids2 = exp.log_run([_row(metric="ate_rmse")], path=path)
    assert ids2 == ["r003"]

    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["run_id"] for r in rows] == ["r001", "r002", "r003"]
    assert list(rows[0].keys()) == exp.COLUMNS
    assert all(r["commit"] == "abc1234" for r in rows)
    text = path.read_text(encoding="utf-8")
    assert text.count(",".join(exp.COLUMNS)) == 1  # header written exactly once


def test_log_run_continues_numbering_from_existing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(exp, "_git_commit", lambda: "abc1234")
    path = tmp_path / "experiments.csv"
    path.write_text(",".join(exp.COLUMNS) + "\n"
                     "r005,2026-12-20,abc,classical tuned,t_rel_pct,4.0,,baseline,,,03,0-100\n",
                     encoding="utf-8")
    ids = exp.log_run([_row()], path=path)
    assert ids == ["r006"]


def test_git_commit_suffixes_dirty(monkeypatch):
    import subprocess

    class FakeCompleted:
        def __init__(self, out):
            self.stdout = out

    def fake_run(cmd, **kw):
        if "rev-parse" in cmd:
            return FakeCompleted("deadbee\n")
        return FakeCompleted(" M svo/data.py\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert exp._git_commit() == "deadbee-dirty"


def test_git_commit_clean_has_no_suffix(monkeypatch):
    import subprocess

    class FakeCompleted:
        def __init__(self, out):
            self.stdout = out

    def fake_run(cmd, **kw):
        if "rev-parse" in cmd:
            return FakeCompleted("deadbee\n")
        return FakeCompleted("")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert exp._git_commit() == "deadbee"
