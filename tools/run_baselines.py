"""Evaluate search planners on the abstract env with fixed seed sets and confidence intervals.

    python -m tools.run_baselines --planners oracle classical random --split val --episodes 40 --workers 4
    python -m tools.run_baselines --stage large --split test --episodes 200 --workers 14 \
        --planners oracle teacher classical classical_belief random learned=<run>/exports/best.onnx \
        --gate learned --out runs/search_v2/test_large.json

Planners: oracle, teacher (both privileged), classical, classical_belief, random, and learned planners
`<name>=<path>` where path is a search-v2 checkpoint (.pt) or ONNX export (.onnx). Every planner flies the
same seeds; the report has per-planner CIs, paired differences against classical (time-to-all, found
fraction, false confirms) and, with --gate <name>, the phase-5 gate (ADR 0012).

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
from dn_core.stats import bootstrap_ci, paired_difference_ci
from dn_sim.scenes.indoor import seeds_for_split

_LEARNED_CACHE: dict = {}


def _make_planner(name: str):
    from dn_core.planning.planners import (
        BeliefClassicalPlanner,
        ClassicalPlanner,
        OraclePlanner,
        RandomPlanner,
        ScorerPlanner,
        TeacherPlanner,
    )
    if "=" in name:
        label, path = name.split("=", 1)
        if path not in _LEARNED_CACHE:
            if path.endswith(".onnx"):
                from dn_core.search.runtime import OnnxScorerRuntime
                _LEARNED_CACHE[path] = OnnxScorerRuntime(path).scores
            else:
                import torch
                torch.set_num_threads(1)
                from dn_learning.train_search import load_scorer, torch_score_fn
                _LEARNED_CACHE[path] = torch_score_fn(load_scorer(path)[0])
        return ScorerPlanner(_LEARNED_CACHE[path], name=label)
    return {"oracle": OraclePlanner, "classical": ClassicalPlanner, "random": RandomPlanner,
            "classical_belief": BeliefClassicalPlanner, "teacher": TeacherPlanner}[name]()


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
            "median_time_to_all_censored": float(np.median(tta)),
            "time_to_first_censored": bootstrap_ci([r["time_to_first"] if r["time_to_first"] is not None
                                                    else time_budget for r in rs]),
            "false_confirms": bootstrap_ci([r["false_confirms"] for r in rs]),
            "path_length": bootstrap_ci([r["path_length"] for r in rs]),
            "nav_aborts": bootstrap_ci([r.get("nav_aborts", 0) for r in rs]),
            "done_reasons": {k: sum(1 for r in rs if r["done_reason"] == k) for k in {r["done_reason"] for r in rs}},
            "wall_s_mean": float(np.mean([r["wall_s"] for r in rs])),
        }
    return out


def paired(rows: list[dict], time_budget: float, base: str = "classical") -> dict:
    """Paired differences (planner - base) over the same seeds."""
    from dn_core.search.evaluation import censored, paired_median_reduction
    out = {}
    by = {p: {r["seed"]: r for r in rows if r["planner"] == p} for p in {r["planner"] for r in rows}}
    if base not in by:
        return out
    for p, rs in sorted(by.items()):
        if p == base:
            continue
        seeds = sorted(set(rs) & set(by[base]))
        if not seeds:
            continue
        a = [rs[s] for s in seeds]
        b = [by[base][s] for s in seeds]
        ta = censored([r["time_to_all"] for r in a], time_budget)
        tb = censored([r["time_to_all"] for r in b], time_budget)
        out[f"{p} - {base}"] = {
            "episodes": len(seeds),
            "time_to_all_censored": paired_difference_ci(ta, tb),
            "median_reduction_time_to_all": paired_median_reduction(tb, ta),
            "time_to_first_censored": paired_difference_ci(
                censored([r["time_to_first"] for r in a], time_budget),
                censored([r["time_to_first"] for r in b], time_budget)),
            "found_fraction": paired_difference_ci([r["found_fraction"] for r in a], [r["found_fraction"] for r in b]),
            "false_confirms": paired_difference_ci([r["false_confirms"] for r in a], [r["false_confirms"] for r in b]),
            "path_length": paired_difference_ci([r["path_length"] for r in a], [r["path_length"] for r in b]),
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--planners", nargs="+", default=["oracle", "classical", "random"])
    ap.add_argument("--split", default="val")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed_start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--config", default=None)
    ap.add_argument("--stage", default=None, help="curriculum stage preset: room | flat | large")
    ap.add_argument("--gate", default=None, help="learned planner name to check against the phase-5 gate")
    ap.add_argument("--out", default=None, help="write per-episode rows + summary as JSON")
    ap.add_argument("--merge", nargs="+", default=None,
                    help="instead of running: merge the rows of earlier --out reports (same stage/split/seeds)")
    ap.add_argument("overrides", nargs="*", help="dotted config overrides, e.g. time_budget=200")
    args = ap.parse_args(argv)
    from dn_sim.tasks.search_abstract import SearchEnvConfig, stage_overrides
    overrides = (stage_overrides(args.stage) if args.stage else []) + list(args.overrides)
    cfg = load_config(SearchEnvConfig, args.config, overrides)
    seeds = seeds_for_split(args.split, args.episodes, start=args.seed_start)
    jobs = [(p, s, args.config, overrides) for s in seeds for p in args.planners]
    t0 = time.time()
    if args.merge:
        reports = [json.loads(Path(m).read_text()) for m in args.merge]
        seed_set = set(seeds)
        rows = [r for rep in reports for r in rep["rows"] if r["seed"] in seed_set]
        args.planners = sorted({r["planner"] for r in rows})
    elif args.workers <= 1:
        rows = [_worker(j) for j in jobs]
    else:
        import multiprocessing as mp
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
            rows = list(ex.map(_worker, jobs, chunksize=1))
    summary = summarize(rows, cfg.time_budget)
    pairs = paired(rows, cfg.time_budget)
    gate = None
    if args.gate:
        from dn_core.search.evaluation import search_gate
        gate = search_gate([r for r in rows if r["planner"] == args.gate],
                           [r for r in rows if r["planner"] == "classical"], cfg.time_budget)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"config": to_dict(cfg), "split": args.split, "stage": args.stage,
                                              "planners": args.planners, "seeds": seeds, "rows": rows,
                                              "summary": summary, "paired": pairs, "gate": gate,
                                              "wall_s": time.time() - t0}, indent=1, default=str))

    def fmt(ci):
        return "n/a" if ci[0] is None else f"{ci[0]:.3f} [{ci[1]:.3f}, {ci[2]:.3f}]"
    for planner, s in summary.items():
        print(f"{planner:16s} n={s['episodes']:3d}  found={fmt(s['found_fraction'])}  all={fmt(s['all_found_rate'])}  "
              f"T_all={fmt(s['time_to_all_censored'])} med={s['median_time_to_all_censored']:.1f}  "
              f"T_first={fmt(s['time_to_first_censored'])}  false={fmt(s['false_confirms'])}  "
              f"path={fmt(s['path_length'])}  reasons={s['done_reasons']}", flush=True)
    for k, v in pairs.items():
        print(f"{k:28s} dT_all={fmt(v['time_to_all_censored'])}  median_red={fmt(v['median_reduction_time_to_all'])}  "
              f"dfound={fmt(v['found_fraction'])}  dfalse={fmt(v['false_confirms'])}", flush=True)
    if gate:
        print("GATE", json.dumps(gate), flush=True)
    print(f"total wall time {time.time() - t0:.0f}s", flush=True)
    return summary


if __name__ == "__main__":
    main()
