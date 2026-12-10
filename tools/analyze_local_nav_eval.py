"""Subset + paired analysis of dn_learning.eval_local_nav reports (phase3-aos7, ADR 0016).

    python -m tools.analyze_local_nav_eval A.json[.gz] [--ref B.json[.gz]] [--vs vfh] [--json out.json]

Per condition and actor of A: success / collision / timeout with 95 % CIs on all / door / narrow / wide
episodes and the mean speed of successful episodes. `--vs X`: paired difference of every other actor of A
minus actor X (same plan) on all / door / narrow / wide. `--ref B`: a second report flown on the same plan
(asserted via the episode tags), paired A - B per common actor on all / door / narrow / wide.
"""
from __future__ import annotations

import argparse
import gzip
import json

import numpy as np

from dn_core.stats import bootstrap_ci, paired_difference_ci

SUBSETS = ("all", "door", "narrow", "wide")


def load(p: str) -> dict:
    op = gzip.open if p.endswith(".gz") else open
    with op(p, "rt") as fh:
        return json.load(fh)


def load_many(paths: list[str]) -> dict:
    """Several reports (e.g. one per condition) merged into one {conditions: ...}."""
    reps = [load(p) for p in paths]
    out = dict(reps[0])
    out["conditions"] = {}
    for r in reps:
        out["conditions"].update(r["conditions"])
    return out


def _masks(tags: dict) -> dict[str, np.ndarray]:
    door, narrow = np.array(tags["door"], bool), np.array(tags["narrow"], bool)
    return {"all": np.ones_like(door), "door": door, "narrow": narrow, "wide": ~narrow}


def _ci(x) -> list[float]:
    x = np.asarray(x, float)
    if len(x) == 0:
        return [float("nan")] * 3
    return [float(v) for v in bootstrap_ci(x)]


def _pci(a, b) -> list[float]:
    if len(a) == 0:
        return [float("nan")] * 3
    return [float(v) for v in paired_difference_ci(a, b)]


def fmt(c) -> str:
    return f"{c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}]"


def analyze(a: dict, ref: dict | None = None, vs: str | None = None) -> dict:
    out = {}
    for cond, ca in a["conditions"].items():
        m = _masks(ca["tags"])
        raw = {k: {f: np.asarray(v, float) for f, v in e.items()} for k, e in ca["episodes_raw"].items()}
        oc = {"n": {s: int(m[s].sum()) for s in SUBSETS}, "actors": {}, "vs": {}, "ref": {}}
        for actor, e in raw.items():
            r = {}
            for s in SUBSETS:
                r[s] = {k: _ci(e[k][m[s]]) for k in ("success", "collision", "timeout")}
            ok = e["success"] > 0.5
            if "path_m" in e and "length_s" in e and ok.any():
                r["speed_success"] = _ci(e["path_m"][ok] / np.maximum(e["length_s"][ok], 1e-6))
            oc["actors"][actor] = r
        if vs and vs in raw:
            for actor in raw:
                if actor != vs:
                    oc["vs"][f"{actor} - {vs}"] = {s: _pci(raw[actor]["success"][m[s]], raw[vs]["success"][m[s]])
                                                   for s in SUBSETS}
        if ref is not None and cond in ref["conditions"]:
            cb = ref["conditions"][cond]
            assert cb["tags"]["door"] == ca["tags"]["door"] and cb["tags"]["width_m"] == ca["tags"]["width_m"], \
                f"{cond}: the two reports did not fly the same plan"
            rb = {k: {f: np.asarray(v, float) for f, v in e.items()} for k, e in cb["episodes_raw"].items()}
            for actor in sorted(set(raw) & set(rb)):
                oc["ref"][actor] = {s: _pci(raw[actor]["success"][m[s]], rb[actor]["success"][m[s]]) for s in SUBSETS}
                oc["ref"][actor]["ref_success_all"] = _ci(rb[actor]["success"])
        out[cond] = oc
    return out


def print_report(res: dict):
    for cond, oc in res.items():
        n = oc["n"]
        print(f"== {cond}  n={n['all']} door={n['door']} narrow={n['narrow']} wide={n['wide']}")
        for actor, r in oc["actors"].items():
            sp = f" speed(succ) {r['speed_success'][0]:.2f} m/s" if "speed_success" in r else ""
            print(f"  {actor:28s} succ {fmt(r['all']['success'])} coll {fmt(r['all']['collision'])} "
                  f"tout {r['all']['timeout'][0]:.3f}{sp}")
            print(f"  {'':28s} door {fmt(r['door']['success'])} narrow {fmt(r['narrow']['success'])} "
                  f"wide {fmt(r['wide']['success'])}")
        for k, d in oc["vs"].items():
            print(f"  {k}: " + " ".join(f"{s} {fmt(d[s])}" for s in SUBSETS))
        for actor, d in oc["ref"].items():
            print(f"  A-ref {actor} (ref all {fmt(d['ref_success_all'])}): " + " ".join(f"{s} {fmt(d[s])}" for s in SUBSETS))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("report", nargs="+", help="one or more reports (merged by condition)")
    ap.add_argument("--ref", default=None)
    ap.add_argument("--vs", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    res = analyze(load_many(args.report), load(args.ref) if args.ref else None, args.vs)
    print_report(res)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(res, fh, indent=1)
    return res


if __name__ == "__main__":
    main()
