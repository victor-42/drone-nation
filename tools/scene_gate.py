"""Phase-2 scene gate: N procedurally generated scenes, every one solvable (PLAN §5, lesson #4).

    python -m tools.scene_gate --n 1000 --workers 4

Uses generate_solvable (deterministic sub-seeds when a draw is unsolvable) and re-checks each final
scene independently. Reports how many draws were needed, why draws were rejected, scene statistics per
split, and writes $DN_RUNS_DIR/scenes/scene_gate_<n>.json.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from dn_core.config import REPO_ROOT
from dn_core.planning.envelope import FlightEnvelope
from dn_sim.scenes.indoor import IndoorSceneGenerator, split_of_seed
from dn_sim.scenes.solvability import check_solvability


def _one(seed: int, generator: str = "indoor_v1") -> dict:
    env = FlightEnvelope()
    if generator == "flat_v2":
        from dn_sim.scenes.flat_v2 import FlatSceneGenerator, flat_summary
        from dn_sim.scenes.solvability_v2 import check_solvability_3d
        gen, check = FlatSceneGenerator(), check_solvability_3d
    else:
        gen, check = IndoorSceneGenerator(), check_solvability
    rejected = []
    t0 = time.perf_counter()
    for k in range(20):
        sub = seed if k == 0 else seed * 1000003 + k
        try:
            scene = gen.generate(sub, split=split_of_seed(seed))
        except Exception as err:  # noqa: BLE001 - count generator failures as rejections
            rejected.append(f"generator: {type(err).__name__}")
            continue
        rep = check(scene, env)
        if rep.solvable:
            again = check(scene, env)          # independent re-check (determinism)
            s = flat_summary(scene) if generator == "flat_v2" else scene.summary()
            row = {"seed": seed, "split": split_of_seed(seed), "draws": k + 1, "rejected": rejected,
                   "solvable": bool(again.solvable), "reachable_fraction": rep.reachable_fraction,
                   "rooms": s.get("rooms"), "objects": len(scene.objects), "furniture": s.get("furniture"),
                   "area": float(np.prod(scene.spec.shape) * scene.spec.resolution ** 2),
                   "seconds": time.perf_counter() - t0}
            if generator == "flat_v2":
                row.update({k2: s[k2] for k2 in ("floor_area_m2", "doors", "doors_closed", "doors_half",
                                                  "sealed_rooms", "door_widths", "placements", "room_types")})
                row["distractors"] = len(scene.distractors)
                row["best_view_m"] = [round(b, 2) for b in rep.best_view_distance]
            return row
        rejected.append(rep.reason.split(":")[0])
    return {"seed": seed, "split": split_of_seed(seed), "draws": 20, "rejected": rejected, "solvable": False,
            "seconds": time.perf_counter() - t0}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--generator", choices=["indoor_v1", "flat_v2"], default="indoor_v1")
    args = ap.parse_args(argv)
    t0 = time.time()
    seeds = list(range(args.start, args.start + args.n))
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(_one, seeds, [args.generator] * len(seeds), chunksize=8))
    ok = [r for r in rows if r["solvable"]]
    draws = collections.Counter(r["draws"] for r in rows)
    reasons = collections.Counter(x for r in rows for x in r["rejected"])
    per_split = collections.Counter(r["split"] for r in ok)
    summary = {"n": args.n, "solvable": len(ok), "gate_all_solvable": len(ok) == args.n,
               "first_draw_solvable": draws.get(1, 0), "draws_histogram": dict(sorted(draws.items())),
               "rejection_reasons": dict(reasons.most_common()), "per_split": dict(per_split),
               "objects_mean": float(np.mean([r["objects"] for r in ok])) if ok else None,
               "rooms_mean": float(np.mean([r["rooms"] for r in ok if r["rooms"] is not None])) if ok else None,
               "seconds_per_scene_mean": float(np.mean([r["seconds"] for r in rows])),
               "wall_s": time.time() - t0, "generator": args.generator}
    if args.generator == "flat_v2" and ok:
        pl = collections.Counter(p for r in ok for p in r["placements"])
        rt = collections.Counter(t for r in ok for t in r["room_types"])
        widths = [w for r in ok for w in r["door_widths"]]
        summary.update({
            "rooms_without_corridor_min_max": [min(r["rooms"] - 1 for r in ok), max(r["rooms"] - 1 for r in ok)],
            "floor_area_m2_min_mean_max": [min(r["floor_area_m2"] for r in ok),
                                           float(np.mean([r["floor_area_m2"] for r in ok])),
                                           max(r["floor_area_m2"] for r in ok)],
            "outline_area_m2_min_max": [min(r["area"] for r in ok), max(r["area"] for r in ok)],
            "doors_total": len(widths), "door_width_min_max": [min(widths), max(widths)],
            "doors_closed": sum(r["doors_closed"] for r in ok), "doors_half": sum(r["doors_half"] for r in ok),
            "scenes_with_sealed_room": sum(1 for r in ok if r["sealed_rooms"]),
            "placements": dict(pl.most_common()), "room_types": dict(rt.most_common()),
            "distractors_mean": float(np.mean([r["distractors"] for r in ok])),
        })
    print(json.dumps(summary, indent=1))
    name = f"scene_gate_{args.n}.json" if args.generator == "indoor_v1" else f"scene_gate_{args.generator}_{args.n}.json"
    out = Path(os.environ.get("DN_RUNS_DIR", REPO_ROOT / "runs")) / "scenes" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print("written", out)
    return summary


if __name__ == "__main__":
    main()
