"""Summarise search-v2 evaluation reports (tools/run_baselines --out JSONs) as markdown for docs/STATUS.md.

    python -m tools.search_v2_report docs/results/search_v2/test_flat.json [more.json ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _ci(c, nd=1):
    if c is None or c[0] is None:
        return "n/a"
    return f"{c[0]:.{nd}f} [{c[1]:.{nd}f}, {c[2]:.{nd}f}]"


def report(path: str) -> str:
    d = json.loads(Path(path).read_text())
    s, p, g = d["summary"], d.get("paired", {}), d.get("gate")
    lines = [f"**{Path(path).name}** - stage {d.get('stage') or 'flat'}, split {d['split']}, "
             f"{len(d['seeds'])} episodes, budget {d['config']['time_budget']:.0f} s", "",
             "| planner | found fraction | all found | median T_all (s) | mean T_all (s, censored) | T_first (s) "
             "| false confirms | path (m) |", "|---|---|---|---|---|---|---|---|"]
    for name, v in s.items():
        lines.append(f"| {name} | {_ci(v['found_fraction'], 3)} | {_ci(v['all_found_rate'], 2)} | "
                     f"{v['median_time_to_all_censored']:.1f} | {_ci(v['time_to_all_censored'])} | "
                     f"{_ci(v['time_to_first_censored'])} | {_ci(v['false_confirms'], 3)} | {_ci(v['path_length'])} |")
    if p:
        lines += ["", "| paired vs classical | median T_all reduction | mean dT_all (s) | d found | d false |",
                  "|---|---|---|---|---|"]
        for k, v in p.items():
            lines.append(f"| {k} | {_ci(v['median_reduction_time_to_all'], 3)} | {_ci(v['time_to_all_censored'])} | "
                         f"{_ci(v['found_fraction'], 3)} | {_ci(v['false_confirms'], 3)} |")
    if g:
        lines += ["", f"Gate ({g['episodes']} paired episodes): median T_all learned {g['median_time_to_all_learned']:.1f} s"
                  f" vs classical {g['median_time_to_all_classical']:.1f} s, reduction {_ci(g['median_reduction'], 3)}"
                  f" (target >= {g['min_reduction']:.2f}, CI > 0) -> time {'PASS' if g['passed_time'] else 'FAIL'};"
                  f" false confirms diff {_ci(g['false_confirm_diff'], 3)} -> "
                  f"{'PASS' if g['passed_false_confirms'] else 'FAIL'}; overall {'PASS' if g['passed'] else 'FAIL'}."]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+")
    args = ap.parse_args(argv)
    out = "\n\n".join(report(r) for r in args.reports)
    print(out)
    return out


if __name__ == "__main__":
    main()
