"""Ledger check for compute runs.

Reads results/experiments.csv (fixed columns:
run_id,date,commit,arm,metric,value,baseline_run_id,outcome,notes plus config_hash,sequence,frames;
one unique run_id per row) and checks
that, for every --seq given, at least one row exists with that --metric. With --frozen, only
rows whose config_hash equals the hash in that frozen file count. With --max, the LATEST
counting row's value must be strictly below it (the tuning gate: t_rel_pct < 5 on 03).

Usage: python tools/check_runs.py --seq 03 [--seq 06 ...] --metric t_rel_pct
                                  [--frozen configs/frozen-v1.json] [--max 5.0]
                                  [--exists FILE ...]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

COLS = ["run_id", "date", "commit", "arm", "metric", "value", "baseline_run_id", "outcome",
        "notes", "config_hash", "sequence", "frames"]


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", action="append", default=[])
    ap.add_argument("--metric")
    ap.add_argument("--frozen")
    ap.add_argument("--max", type=float)
    ap.add_argument("--exists", action="append", default=[])
    a = ap.parse_args(argv)
    bad = [f for f in a.exists if not Path(f).is_file()]
    if bad:
        print(f"CHECK FAIL: missing files {bad}")
        return 1
    if not a.seq:
        print("CHECK OK (files only)")
        return 0
    p = Path("results/experiments.csv")
    if not p.is_file():
        print("CHECK FAIL: results/experiments.csv missing")
        return 1
    with p.open(newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        if r.fieldnames != COLS:
            print(f"CHECK FAIL: columns {r.fieldnames} != {COLS}")
            return 1
        rows = list(r)
    want_hash = None
    if a.frozen:
        fp = Path(a.frozen)
        if not fp.is_file():
            print(f"CHECK FAIL: {a.frozen} missing")
            return 1
        want_hash = json.loads(fp.read_text(encoding="utf-8"))["hash"]
    for seq in a.seq:
        hits = [x for x in rows if x["sequence"] == seq and x["metric"] == a.metric
                and (want_hash is None or x["config_hash"] == want_hash)]
        if not hits:
            print(f"CHECK FAIL: no {a.metric} row for sequence {seq}"
                  + (" with the frozen config hash" if want_hash else ""))
            return 1
        if a.max is not None:
            v = float(hits[-1]["value"])
            if not v < a.max:
                print(f"CHECK FAIL: {seq} {a.metric} = {v} (latest, run {hits[-1]['run_id']}), "
                      f"gate requires < {a.max}")
                return 1
    print(f"CHECK OK: {a.metric} for {a.seq}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
