"""List / inspect / compare training runs from the run registry ($DN_RUNS_DIR).

    python -m tools.runs list [--task local_nav] [--all]
    python -m tools.runs show <run id | name | latest>
    python -m tools.runs compare <run> <run> [...]

`list`: state, current stage, iteration, best validation metric, number of checkpoints, exports.
`show`: stages as run, status, best, latest validation per condition, held-out / Tier-2 evals.
`compare`: side-by-side best validation and the latest test-split evaluation of each run.
Read-only: never modifies a run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dn_learning.registry import RunInfo, list_runs, runs_root


def _fmt(v, nd=3):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def _find(spec: str, task: str) -> RunInfo:
    runs = list_runs(task)
    if spec == "latest" and runs:
        return runs[0]
    for r in runs:
        if spec in (r.id, r.name) or r.id.startswith(spec):
            return r
    raise SystemExit(f"no run {spec!r} under {runs_root() / task}")


def _latest_val(r: RunInfo) -> dict | None:
    ev = r.evals("val_")
    return json.loads(ev[-1].read_text()) if ev else None


def _table(rows: list[list[str]]) -> str:
    w = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w[i]) for i, c in enumerate(row)) for row in rows)


def cmd_list(args):
    runs = list_runs(args.task)
    if not args.all:
        runs = runs[:args.limit]
    rows = [["run", "state", "stage", "iter", "best", "@iter", "ckpts", "exports"]]
    for r in runs:
        st, best = r.status, r.status.get("best") or {}
        it = st.get("iteration")
        tot = st.get("total_iterations")
        rows.append([r.id, r.state, str(st.get("stage", "-")), f"{it}/{tot}" if tot else _fmt(it),
                     f"{best.get('metric', '')}={_fmt(best.get('value'))}" if best.get("value") is not None else "-",
                     _fmt(best.get("iteration")), str(len(r.checkpoints())),
                     ",".join(p.name for p in r.exports()) or "-"])
    print(_table(rows))


def cmd_show(args):
    r = _find(args.run, args.task)
    print(f"run      {r.id}\ndir      {r.dir}\nstate    {r.state}  (updated {r.status.get('updated')})")
    print(f"git      {r.meta.get('git')}  host {r.meta.get('host')}")
    for k in ("stage", "iteration", "total_iterations", "reason"):
        if k in r.status:
            print(f"{k:8s} {r.status[k]}")
    if r.stages():
        rows = [["#", "stage", "iters", "rebuild", "env_seed", "started", "finished", "overrides"]]
        for s in r.stages():
            rows.append([str(s["index"]), s["name"], f"{s['start_iter']}-{s['end_iter']}", str(s.get("rebuild")),
                         str(s.get("env_seed")), str(s.get("started") or "-"), str(s.get("finished") or "-"),
                         json.dumps(s.get("overrides"))])
        print("\n" + _table(rows))
    best = r.status.get("best")
    if best:
        print(f"\nbest     {json.dumps(best)}")
    val = _latest_val(r)
    if val:
        print(f"\nlatest validation (it {val.get('iteration')}, stage {val.get('stage')}, score {_fmt(val.get('score'))}):")
        for c, res in val.items():
            if isinstance(res, dict) and "success" in res:
                print(f"  {c:8s} success {_fmt(res['success'][0])} [{_fmt(res['success'][1])}, {_fmt(res['success'][2])}]"
                      f"  collision {_fmt(res['collision'][0])}  speed(succ) {_fmt(res['avg_speed_success'][0], 2)} m/s")
    others = [p for p in r.evals() if not p.name.startswith("val_")]
    if others:
        print("\nevaluations: " + ", ".join(p.name for p in others))
    print("\ncheckpoints: " + ", ".join(c.path.name for c in r.checkpoints()))
    print("exports:     " + (", ".join(p.name for p in r.exports()) or "-"))
    last = [m for m in r.metrics(last=50) if "loss/value" in m]
    if last:
        m = last[-1]
        print(f"\nlast iteration {m['step']}: " + "  ".join(
            f"{k} {_fmt(m.get(k))}" for k in ("ep/success", "ep/collision", "ep/timeout", "explained_variance",
                                               "log_std_mean", "lr", "fps") if k in m))


def cmd_compare(args):
    runs = [_find(s, args.task) for s in args.runs]
    rows = [["run", "state", "iter", "best val", "@iter"]]
    conds: list[str] = []
    for r in runs:
        b = r.status.get("best") or {}
        rows.append([r.id, r.state, _fmt(r.status.get("iteration")), _fmt(b.get("value")), _fmt(b.get("iteration"))])
        if b.get("eval") and (r.dir / b["eval"]).exists():
            ev = json.loads((r.dir / b["eval"]).read_text())
            for c, res in ev.items():
                if isinstance(res, dict) and "success" in res:
                    if c not in conds:
                        conds.append(c)
    print(_table(rows))
    for c in conds:
        rows = [["run", f"{c}: success [95% CI]", "collision", "speed(succ)"]]
        for r in runs:
            b = r.status.get("best") or {}
            p = r.dir / b.get("eval", "missing")
            res = json.loads(p.read_text()).get(c) if p.exists() else None
            if res:
                rows.append([r.id, f"{_fmt(res['success'][0])} [{_fmt(res['success'][1])}, {_fmt(res['success'][2])}]",
                             _fmt(res["collision"][0]), _fmt(res["avg_speed_success"][0], 2)])
        print("\n" + _table(rows))
    for r in runs:
        tests = r.evals("test_")
        if tests:
            rep = json.loads(Path(tests[-1]).read_text())
            print(f"\n{r.id}: {tests[-1].name}")
            for c, block in rep.get("conditions", {}).items():
                for name, s in block["summary"].items():
                    print(f"  {c:8s} {name:40s} success {_fmt(s['success'][0])} [{_fmt(s['success'][1])}, "
                          f"{_fmt(s['success'][2])}]  collision {_fmt(s['collision'][0])}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="local_nav")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list")
    p.add_argument("--all", action="store_true")
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(fn=cmd_list)
    p = sub.add_parser("show")
    p.add_argument("run")
    p.set_defaults(fn=cmd_show)
    p = sub.add_parser("compare")
    p.add_argument("runs", nargs="+")
    p.set_defaults(fn=cmd_compare)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
