"""Paired comparison of two (or more) tools/run_baselines.py reports over the same seed set.

    python -m tools.compare_baselines A.json B.json [--labels new old] [--out cmp.json]

For every planner present in both reports and every metric (found fraction, all-found rate, time-to-all and
time-to-first censored at the time budget): paired bootstrap CI of A - B over the common seeds
(dn_core.stats.paired_difference_ci), plus classical - random within each report. Note: with changed scene
generators the same seed gives a different scene - the pairing is then by seed only (weaker).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dn_core.stats import paired_difference_ci

METRICS = ("found_fraction", "all_found", "time_to_all", "time_to_first")


def metric(r: dict, m: str, budget: float) -> float:
    if m == "all_found":
        return 1.0 if r["time_to_all"] is not None else 0.0
    if m in ("time_to_all", "time_to_first"):
        return r[m] if r[m] is not None else budget
    return float(r[m])


def _rows(rep: dict, planner: str) -> dict:
    return {r["seed"]: r for r in rep["rows"] if r["planner"] == planner}


def compare(a: dict, b: dict, budget: float = 300.0) -> dict:
    out = {}
    planners = sorted({r["planner"] for r in a["rows"]} & {r["planner"] for r in b["rows"]})
    for pl in planners:
        ra, rb = _rows(a, pl), _rows(b, pl)
        seeds = sorted(set(ra) & set(rb))
        out[pl] = {"n": len(seeds), **{m: list(paired_difference_ci([metric(ra[s], m, budget) for s in seeds],
                                                                    [metric(rb[s], m, budget) for s in seeds]))
                                       for m in METRICS}}
    return out


def within(rep: dict, p1: str = "classical", p2: str = "random", budget: float = 300.0) -> dict:
    ra, rb = _rows(rep, p1), _rows(rep, p2)
    seeds = sorted(set(ra) & set(rb))
    return {m: list(paired_difference_ci([metric(ra[s], m, budget) for s in seeds],
                                         [metric(rb[s], m, budget) for s in seeds])) for m in METRICS}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--labels", nargs=2, default=["A", "B"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    a, b = (json.loads(Path(p).read_text()) for p in (args.a, args.b))
    budget = float(a.get("config", {}).get("time_budget", 300.0))
    res = {"a": args.a, "b": args.b, "labels": args.labels, "same_seeds": a.get("seeds") == b.get("seeds"),
           "paired": compare(a, b, budget), "classical_minus_random": {args.labels[0]: within(a, budget=budget),
                                                                       args.labels[1]: within(b, budget=budget)}}
    la, lb = args.labels
    for pl, d in res["paired"].items():
        print(f"{la} - {lb} | {pl:9s} n={d['n']:3d} " + "  ".join(
            f"{m}={d[m][0]:+.3f} [{d[m][1]:+.3f}, {d[m][2]:+.3f}]" for m in METRICS))
    for lab, d in res["classical_minus_random"].items():
        print(f"{lab}: classical - random  " + "  ".join(
            f"{m}={d[m][0]:+.3f} [{d[m][1]:+.3f}, {d[m][2]:+.3f}]" for m in METRICS))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
