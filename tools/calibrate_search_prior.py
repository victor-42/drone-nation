"""Measure the runtime-prior densities (bears per m^2 per observed cell class) on generated scenes placed
with ScenePriorSpec (ADR 0012 §2). The classes are computed from the ground-truth height field the same
way the drone computes them from its observed surface heights (fully observed map = upper bound).

    python -m tools.calibrate_search_prior --scenes 300 --out runs/search_v2/prior_calibration.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dn_core.config import load_config
from dn_core.grid import max_pool
from dn_core.search.priors import CELL_CLASSES, RuntimePrior


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=300)
    ap.add_argument("--stage", default="flat")
    ap.add_argument("--out", default=None)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args(argv)
    from dn_sim.scenes.indoor import IndoorSceneGenerator, seeds_for_split
    from dn_sim.tasks.search_abstract import SearchEnvConfig, place_objects_with_prior, stage_overrides
    cfg = load_config(SearchEnvConfig, None, stage_overrides(args.stage) + list(args.overrides))
    gen = IndoorSceneGenerator(cfg.scene)
    rp = RuntimePrior(cfg.belief.prior)
    res = 0.2
    area = np.zeros(len(CELL_CLASSES))
    bears = np.zeros(len(CELL_CLASSES))
    modes: dict[str, int] = {}
    n_scenes = 0
    for seed in seeds_for_split("train", args.scenes):
        sc = gen.generate(seed)
        objs = place_objects_with_prior(sc, cfg.placement, np.random.default_rng(seed + 31337), cfg.scene)
        if objs is None:
            continue
        n_scenes += 1
        f = int(round(res / sc.spec.resolution))
        z = max_pool(sc.height, f, fill=sc.ceiling).astype(np.float32)
        z[z >= sc.ceiling - 1e-3] = 2.6                       # walls -> tall
        cls = rp.classify(z, res)
        spec = sc.spec.coarsen(f)
        inside = np.ones_like(cls, dtype=bool)
        for k in range(len(CELL_CLASSES)):
            area[k] += float(((cls == k) & inside).sum()) * res * res
        for o in objs:
            ij = spec.world_to_cell(o.position[:2])
            bears[cls[ij[0], ij[1]]] += 1
            modes[o.placement] = modes.get(o.placement, 0) + 1
    dens = {c: (bears[k] / area[k] if area[k] > 0 else 0.0) for k, c in enumerate(CELL_CLASSES)}
    total_free = area[1] + area[2] + area[3]
    out = {"scenes": n_scenes, "stage": args.stage, "area_m2": dict(zip(CELL_CLASSES, area.tolist())),
           "bears": dict(zip(CELL_CLASSES, bears.tolist())), "density_per_m2": dens,
           "mean_density_non_tall": float(bears[1:4].sum() / max(total_free, 1e-9)), "placement_modes": modes}
    print(json.dumps(out, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
