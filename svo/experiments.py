"""Run logger: appends to results/experiments.csv (the project's run ledger, one row per number).

The header is committed up front and is never rewritten. Every call to log_run assigns
each row the next unique run_id (r001, r002, ...), today's date, and the current commit
(suffixed "-dirty" if the worktree has uncommitted changes).
"""
import csv
import re
import subprocess
from datetime import date
from pathlib import Path

COLUMNS = ["run_id", "date", "commit", "arm", "metric", "value", "baseline_run_id",
           "outcome", "notes", "config_hash", "sequence", "frames"]

CSV_PATH = Path("results/experiments.csv")


def _git_commit() -> str:
    short = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True, check=True).stdout.strip()
    porcelain = subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                                text=True, check=True).stdout
    lines = [ln for ln in porcelain.splitlines() if ln]
    dirty = any(not re.sub(r'^.. "?', "", ln).startswith("results/") for ln in lines)
    return short + ("-dirty" if dirty else "")


def _next_run_number(path: Path) -> int:
    n = 0
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rid = row.get("run_id") or ""
                if rid.startswith("r") and rid[1:].isdigit():
                    n = max(n, int(rid[1:]))
    return n


def log_run(rows, path: Path = CSV_PATH):
    """Append one row per number in `rows` (each a dict with the non-identity COLUMNS).

    Returns the list of assigned run_ids, in the same order as `rows`.
    """
    path = Path(path)
    n = _next_run_number(path)
    today = date.today().isoformat()
    commit = _git_commit()
    is_new = not path.is_file()

    out_rows = []
    for row in rows:
        n += 1
        full = {c: row.get(c, "") for c in COLUMNS}
        full["run_id"] = f"r{n:03d}"
        full["date"] = today
        full["commit"] = commit
        out_rows.append(full)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if is_new:
            w.writeheader()
        for row in out_rows:
            w.writerow(row)

    return [r["run_id"] for r in out_rows]
