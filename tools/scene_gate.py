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


def _one(seed: int) -> dict:
    gen, env = IndoorSceneGenerator(), FlightEnvelope()
    rejected = []
    t0 = time.perf_counter()
    for k in range(20):
        sub = seed if k == 0 else seed * 1000003 + k
        try:
            scene = gen.generate(sub, split=split_of_seed(seed))
        except Exception as err:  # noqa: BLE001 - count generator failures as rejections
            rejected.append(f"generator: {type(err).__name__}")
            continue
        rep = check_solvability(scene, env)
        if rep.solvable:
            again = check_solvability(scene, env)          # independent re-check (determinism)
            s = scene.summary()
            return {"seed": seed, "split": split_of_seed(seed), "draws": k + 1, "rejected": rejected,
                    "solvable": bool(again.solvable), "reachable_fraction": rep.reachable_fraction,
                    "rooms": s.get("rooms"), "objects": len(scene.objects), "furniture": s.get("furniture"),
                    "area": float(np.prod(scene.spec.shape) * scene.spec.resolution ** 2),
                    "seconds": time.perf_counter() - t0}
        rejected.append(rep.reason.split(":")[0])
    return {"seed": seed, "split": split_of_seed(seed), "draws": 20, "rejected": rejected, "solvable": False,
            "seconds": time.perf_counter() - t0}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args(argv)
    t0 = time.time()
    seeds = list(range(args.start, args.start + args.n))
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(_one, seeds, chunksize=8))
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
               "wall_s": time.time() - t0}
    print(json.dumps(summary, indent=1))
    out = Path(os.environ.get("DN_RUNS_DIR", REPO_ROOT / "runs")) / "scenes" / f"scene_gate_{args.n}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print("written", out)
    return summary


if __name__ == "__main__":
    main()
