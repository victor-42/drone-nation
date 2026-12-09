"""Render a generated indoor scene in Isaac Sim (Tier 2 visual check, PLAN phase 2 "RGB in Tier 2").

    $ISAACSIM_PYTHON -m tools.isaac_scene_view --seed 3 --headless

Exports the scene (dn_sim.scenes.export) to USD, opens it with a dome light, and saves two RGB images to
$DN_RUNS_DIR/scenes/render/: the drone camera at the start pose (cruise height 1.3 m, 15 deg down,
D435 colour FOV 69 deg) and an overview from above.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=3)
parser.add_argument("--headless", action="store_true")
args = parser.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.headless, "width": 1280, "height": 720})

import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.utils.rotations import euler_angles_to_quat  # noqa: E402
from isaacsim.sensors.camera import Camera  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import UsdLux  # noqa: E402

from dn_core.config import REPO_ROOT  # noqa: E402
from dn_sim.scenes.export import build_usd_stage, scene_to_dict  # noqa: E402
from dn_sim.scenes.indoor import IndoorSceneGenerator  # noqa: E402


def main():
    out = Path(os.environ.get("DN_RUNS_DIR", REPO_ROOT / "runs")) / "scenes" / "render"
    out.mkdir(parents=True, exist_ok=True)
    scene = IndoorSceneGenerator().generate(args.seed)
    d = scene_to_dict(scene)
    usd = out / f"scene_{args.seed}.usda"
    if usd.exists():
        usd.unlink()
    build_usd_stage(d, usd)
    omni.usd.get_context().open_stage(str(usd))
    world = World(stage_units_in_meters=1.0)
    stage = omni.usd.get_context().get_stage()
    light = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    light.CreateIntensityAttr(1500.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateIntensityAttr(1500.0)

    sx, sy = scene.start_position[:2]
    yaw = float(scene.start_yaw) if hasattr(scene, "start_yaw") else 0.0
    # aim the drone view at the scene centre so the image shows the room
    cx = max(b["x1"] for b in d["walls"]) / 2
    cy = max(b["y1"] for b in d["walls"]) / 2
    yaw = math.atan2(cy - sy, cx - sx)
    cams = {
        "drone": Camera("/World/cam_drone", position=np.array([sx, sy, 1.3]), resolution=(848, 480),
                        orientation=euler_angles_to_quat(np.array([0.0, 15.0, math.degrees(yaw)]), degrees=True)),
        "overview": Camera("/World/cam_top", position=np.array([cx, cy, 3.0 + 1.6 * max(cx, cy)]),
                           resolution=(1024, 1024),
                           orientation=euler_angles_to_quat(np.array([0.0, 90.0, 0.0]), degrees=True)),
    }
    # D435 colour stream: 69 deg horizontal FOV
    w_ap = cams["drone"].get_horizontal_aperture()
    cams["drone"].set_focal_length(w_ap / (2 * math.tan(math.radians(69) / 2)))
    world.reset()
    for c in cams.values():
        c.initialize()
    for _ in range(60):
        world.step(render=True)
    for name, c in cams.items():
        rgba = c.get_rgba()
        if rgba is None or np.asarray(rgba).size == 0:
            print(f"[isaac_scene_view] {name}: no image", flush=True)
            continue
        img = Image.fromarray(np.asarray(rgba)[..., :3].astype(np.uint8))
        path = out / f"scene_{args.seed}_{name}.png"
        img.save(path)
        print(f"[isaac_scene_view] {name}: {path} mean={np.asarray(rgba)[..., :3].mean():.1f}", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
