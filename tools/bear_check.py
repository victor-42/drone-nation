"""Check that the target objects (teddy bears) of a generated scene are in its USD stage, where the
scene says they are: visible geometry, semantic label, size, resting on the floor / furniture top.

    python -m tools.bear_check --seed 3                     # pxr only (usd-core or Isaac's python), no Kit
    python -m tools.bear_check --seed 3 --usd runs/scenes/usd/scene_3_train_v3.usda   # an existing file
    $ISAACSIM_PYTHON -m tools.bear_check --seed 3 --kit     # inside Kit, live stage loaded like the demo
                                                            # (dn_sim.tier2.pegasus_world.add_scene)
    $ISAACSIM_PYTHON -m tools.render_bears --seed 3         # live check + RTX images (tools/render_bears.py)

Exit code 0 = all bears OK, 1 = problems (listed), 2 = pxr / Kit not available.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--split", default=None)
    ap.add_argument("--usd", default=None, help="check this USD file instead of building one")
    ap.add_argument("--kit", action="store_true", help="start Isaac Sim (headless) and check the Kit stage")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    app = None
    if a.kit:
        from isaacsim import SimulationApp
        app = SimulationApp({"headless": True})
    try:
        from pxr import Usd, UsdGeom
    except ImportError as err:
        print(f"bear_check: pxr not importable ({err}); pip install usd-core or use $ISAACSIM_PYTHON")
        return 2

    from dn_sim.scenes.export import build_usd_stage, scene_to_dict
    from dn_sim.scenes.indoor import IndoorSceneGenerator
    from dn_sim.scenes.usd_check import check_usd_bears

    sc = IndoorSceneGenerator().generate(a.seed, a.split)
    if app is not None and not a.usd:
        # the demo's code path: dn_sim.tier2.pegasus_world.add_scene (used by make_world) regenerates the
        # cached scene USD under $DN_RUNS_DIR/scenes/usd and references it at /World/DNScene
        import omni.usd

        from dn_sim.tier2.pegasus_world import add_scene
        omni.usd.get_context().new_stage()
        path = add_scene(sc)
        app.update()
        stage = omni.usd.get_context().get_stage()
        root = "/World/DNScene/Objects"
        problems, rows = check_usd_bears(sc, stage, root=root)
        return _report(a, sc, path, root, problems, rows, app)
    path = Path(a.usd) if a.usd else Path(tempfile.mkdtemp()) / f"scene_{sc.seed}_{sc.split}.usda"
    if not a.usd:
        build_usd_stage(scene_to_dict(sc), path)
    if app is not None:
        import omni.usd
        from isaacsim.core.utils.stage import add_reference_to_stage

        omni.usd.get_context().new_stage()
        stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        add_reference_to_stage(str(path), "/World/DNScene")
        app.update()
        root = "/World/DNScene/Objects"
    else:
        stage = Usd.Stage.Open(str(path))
        root = "/World/Objects"
    problems, rows = check_usd_bears(sc, stage, root=root)
    return _report(a, sc, path, root, problems, rows, app)


def _report(a, sc, path, root, problems, rows, app) -> int:
    if a.json:
        print(json.dumps({"seed": sc.seed, "split": sc.split, "usd": str(path), "root": root,
                          "problems": problems, "bears": rows}, indent=1))
    else:
        print(f"scene seed {sc.seed} ({sc.split}): {len(sc.objects)} objects, USD {path} ({root})")
        for r in rows:
            print(f"  {r['id']} {r['path']:<36} room {r['room']} {r['placement']:<16} size {r['size']:.3f} "
                  f"pos err {r['origin_err']:.4f} m  bottom {r['bottom']:.3f} / support {r['support']:.3f}  "
                  f"extent {r['extent']}  visible {r['visible']}  label {r['label']}  collider {r['collider']}")
        print("OK" if not problems else "PROBLEMS:\n  " + "\n  ".join(problems))
    rc = 0 if not problems else 1
    if app is not None:
        # SimulationApp.close() ends the process itself: buffered stdout was lost and the exit code was always
        # 0. Flush and leave with our code (images / reports are already written).
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(rc)
    return rc


if __name__ == "__main__":
    sys.exit(main())
