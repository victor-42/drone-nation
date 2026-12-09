"""Evaluate search planners on the abstract env with fixed seed sets and confidence intervals.

    python -m tools.run_baselines --planners oracle classical random --split val --episodes 40 --workers 4

Lesson #4/#5: run oracle + random + classical before training anything; report
every number with a 95% CI on a fixed seed set (val for development, test only
for final numbers).
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from dn_core.config import load_config, to_dict
from dn_core.stats import bootstrap_ci
from dn_sim.scenes.indoor import seeds_for_split


def _make_planner(name: str):
    from dn_core.planning.planners import ClassicalPlanner, OraclePlanner, RandomPlanner
    return {"oracle": OraclePlanner, "classical": ClassicalPlanner, "random": RandomPlanner}[name]()


def _worker(args):
    planner_name, seed, cfg_path, overrides = args
    from dn_sim.tasks.search_abstract import AbstractSearchEnv, SearchEnvConfig, run_episode
    cfg = load_config(SearchEnvConfig, cfg_path, overrides)
    env = AbstractSearchEnv(cfg)
    t = time.time()
    m = run_episode(env, _make_planner(planner_name), seed)
    m["wall_s"] = time.time() - t
    return m


def summarize(rows: list[dict], time_budget: float) -> dict:
    out = {}
    for planner in sorted({r["planner"] for r in rows}):
        rs = [r for r in rows if r["planner"] == planner]
        # time-to-all with censoring at the budget (unfinished episodes count as the full budget)
        tta = [r["time_to_all"] if r["time_to_all"] is not None else time_budget for r in rs]
        out[planner] = {
            "episodes": len(rs),
            "found_fraction": bootstrap_ci([r["found_fraction"] for r in rs]),
            "all_found_rate": bootstrap_ci([1.0 if r["time_to_all"] is not None else 0.0 for r in rs]),
            "time_to_all_censored": bootstrap_ci(tta),
            "time_to_first_censored": bootstrap_ci([r["time_to_first"] if r["time_to_first"] is not None
                                                    else time_budget for r in rs]),
            "false_confirms": bootstrap_ci([r["false_confirms"] for r in rs]),
            "path_length": bootstrap_ci([r["path_length"] for r in rs]),
            "done_reasons": {k: sum(1 for r in rs if r["done_reason"] == k) for k in {r["done_reason"] for r in rs}},
            "wall_s_mean": float(np.mean([r["wall_s"] for r in rs])),
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--planners", nargs="+", default=["oracle", "classical", "random"])
    ap.add_argument("--split", default="val")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None, help="write per-episode rows + summary as JSON")
    ap.add_argument("overrides", nargs="*", help="dotted config overrides, e.g. time_budget=200")
    args = ap.parse_args(argv)
    from dn_sim.tasks.search_abstract import SearchEnvConfig
    cfg = load_config(SearchEnvConfig, args.config, args.overrides)
    seeds = seeds_for_split(args.split, args.episodes)
    jobs = [(p, s, args.config, args.overrides) for p in args.planners for s in seeds]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(_worker, jobs))
    summary = summarize(rows, cfg.time_budget)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"config": to_dict(cfg), "split": args.split, "seeds": seeds,
                                              "rows": rows, "summary": summary}, indent=1, default=str))
    for planner, s in summary.items():
        def fmt(ci):
            return "n/a" if ci[0] is None else f"{ci[0]:.3f} [{ci[1]:.3f}, {ci[2]:.3f}]"
        print(f"{planner:10s} n={s['episodes']:3d}  found={fmt(s['found_fraction'])}  all={fmt(s['all_found_rate'])}  "
              f"T_all={fmt(s['time_to_all_censored'])}  T_first={fmt(s['time_to_first_censored'])}  "
              f"false={fmt(s['false_confirms'])}  reasons={s['done_reasons']}")
    print(f"total wall time {time.time() - t0:.0f}s")
    return summary


if __name__ == "__main__":
    main()
