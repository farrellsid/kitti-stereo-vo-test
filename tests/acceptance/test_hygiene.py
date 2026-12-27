"""The ledger's dirty flag and requirements.txt.

- svo.experiments._git_commit() keeps its name and return format ("<short>" or
  "<short>-dirty"), but changes under results/ no longer make the tree dirty: the run's own
  write to results/experiments.csv was what marked 969 of 1002 rows dirty. Any other change
  still does. (Tests replace git through subprocess.run / subprocess.check_output.)
- requirements.txt at the repo root pins exactly the six allowed deps, each `name==version`
  with the version installed in this venv.

The module skips if requirements.txt does not exist.
"""
import importlib.metadata as md
import re
import subprocess
import types
from pathlib import Path

import pytest

exp = pytest.importorskip("svo.experiments")
REQ = Path(__file__).resolve().parents[2] / "requirements.txt"
if not REQ.is_file():
    pytest.skip("requirements.txt not written yet", allow_module_level=True)

APPROVED = {"numpy", "scipy", "opencv-python", "matplotlib", "plotly", "pytest"}


def fake_git(monkeypatch, porcelain_lines):
    def _out(args):
        args = [str(a) for a in args]
        if "rev-parse" in args:
            return "abc1234\n"
        if "status" in args:
            lines = porcelain_lines
            # tolerate an implementation that excludes results/ with a git pathspec
            if any(a.startswith(":") and "results" in a for a in args):
                lines = [ln for ln in lines if not re.sub(r'^.. "?', "", ln)
                         .startswith("results/")]
            return "".join(ln + "\n" for ln in lines)
        raise AssertionError(f"unexpected git call {args}")

    def run(args, *a, **kw):
        out = _out(args)
        text = kw.get("text") or kw.get("universal_newlines") or kw.get("encoding")
        return types.SimpleNamespace(stdout=out if text else out.encode(), stderr="" if text
                                     else b"", returncode=0)

    def check_output(args, *a, **kw):
        out = _out(args)
        text = kw.get("text") or kw.get("universal_newlines") or kw.get("encoding")
        return out if text else out.encode()

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "check_output", check_output)


@pytest.mark.parametrize("lines,want", [
    ([], "abc1234"),
    ([" M results/experiments.csv"], "abc1234"),
    ([" M results/experiments.csv", "?? results/runs/03_0-801_x/", " M results/summary.md"],
     "abc1234"),
    ([" M results/experiments.csv", " M svo/batch.py"], "abc1234-dirty"),
    (["?? scratch.txt"], "abc1234-dirty"),
    ([" M results_old.csv"], "abc1234-dirty"),
    ([" M README.md"], "abc1234-dirty"),
])
def test_git_commit_ignores_results_only(monkeypatch, lines, want):
    fake_git(monkeypatch, lines)
    assert exp._git_commit() == want


def test_requirements_pin_exactly_the_approved_deps():
    pins = {}
    for raw in REQ.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.fullmatch(r"([A-Za-z0-9_.\-]+)\s*==\s*([A-Za-z0-9_.+\-]+)", line)
        assert m, f"not a name==version pin: {raw!r}"
        name = re.sub(r"[-_.]+", "-", m.group(1)).lower()
        assert name not in pins, f"{name} pinned twice"
        pins[name] = m.group(2)
    assert set(pins) == APPROVED
    for name, version in pins.items():
        assert version == md.version(name), f"{name}=={version} but {md.version(name)} installed"
