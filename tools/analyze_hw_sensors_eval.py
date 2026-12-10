"""Paired analysis of two dn_learning.eval_local_nav reports flown on the same episode plan
(e.g. AOS 7 rig vs. the x500_d435 camera ablation) plus VFH+ variants vs. the default VFH+.

    python -m tools.analyze_hw_sensors_eval RIG.json[.gz] CAM.json[.gz]

Prints per condition: summaries, A - B paired success (all / door episodes), every vfh_c* variant -
vfh (all / door / narrow), door-episode failure modes and route-width quantiles (ADR 0010, STATUS).
"""
from __future__ import annotations

import gzip
import json
import sys

import numpy as np

from dn_core.stats import paired_difference_ci


def _load(p: str) -> dict:
    op = gzip.open if p.endswith(".gz") else open
    with op(p, "rt") as fh:
        return json.load(fh)


def f(c):
    return f"{c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}]"


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    rig, cam = _load(argv[0]), _load(argv[1])
    for cond, rc in rig["conditions"].items():
        cc = cam["conditions"].get(cond)
        tags = {k: np.array(v) for k, v in rc["tags"].items()}
        print(f"== {cond}  n={len(tags['door'])} door={tags['door'].sum()} narrow={tags['narrow'].sum()}")
        for a, s in rc["summary"].items():
            print(f"  A {a:16s} succ {f(s['success'])} coll {f(s['collision'])} tout {s['timeout'][0]:.3f}")
        raw_r = {a: {k: np.array(v) for k, v in e.items()} for a, e in rc["episodes_raw"].items()}
        if cc is not None:
            assert rc["tags"] == cc["tags"], "the two reports did not fly the same plan"
            for a, s in cc["summary"].items():
                print(f"  B {a:16s} succ {f(s['success'])} coll {f(s['collision'])}")
            raw_c = {a: {k: np.array(v) for k, v in e.items()} for a, e in cc["episodes_raw"].items()}
            for a in sorted(set(raw_r) & set(raw_c)):
                x, y = raw_r[a]["success"], raw_c[a]["success"]
                print(f"  A-B {a}: all {f(paired_difference_ci(x, y))} "
                      f"door {f(paired_difference_ci(x[tags['door']], y[tags['door']]))}")
        if "vfh" in raw_r:
            base = raw_r["vfh"]["success"]
            for a in raw_r:
                if a.startswith("vfh_c"):
                    x = raw_r[a]["success"]
                    print(f"  {a} - vfh: all {f(paired_difference_ci(x, base))} door "
                          f"{f(paired_difference_ci(x[tags['door']], base[tags['door']]))} narrow "
                          f"{f(paired_difference_ci(x[tags['narrow']], base[tags['narrow']]))}")
        for a, e in raw_r.items():
            m = tags["door"]
            print(f"  door episodes {a}: success {e['success'][m].mean():.3f} collision {e['collision'][m].mean():.3f} "
                  f"timeout {e['timeout'][m].mean():.3f}; non-narrow routes: success "
                  f"{e['success'][~tags['narrow']].mean():.3f}")
        w = tags["width_m"]
        print("  route width_m quantiles (0/10/25/50/75/100 %)", np.quantile(w, [0, .1, .25, .5, .75, 1]).round(2).tolist())


if __name__ == "__main__":
    main()
