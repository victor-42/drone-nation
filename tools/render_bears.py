"""Live Isaac Sim check + RTX renders of the target objects (teddy bears) of a generated scene.

    source ~/dn_stack/env.sh
    DN_RUNS_DIR=~/dn_runs/gcs/bears $ISAACSIM_PYTHON -m tools.render_bears --seed 3 [--vehicle]

Loads the scene exactly like the demo (dn_sim.tier2.pegasus_world.add_scene, used by make_world: scene USD
regenerated from dn_sim.scenes.export, referenced at /World/DNScene, dome + sun light), runs
dn_sim.scenes.usd_check.check_usd_bears on the LIVE Kit stage (/World/DNScene/Objects), then renders with
RTX into $DN_RUNS_DIR/bears/ (or --out):
  bear_<id>.png   close-up per bear: camera 1.3 m high, 1.5-2.5 m away, free line of sight in the scene
                  height field, yaw looking at the bear, as much furniture in view as possible
  drone_start.png the demo's drone camera at the take-off spot (1.3 m, D435 colour FOV 69 deg, start yaw)
  drone_best.png  same position, the yaw that sees most bears
  overview.png    top-down view
  bears.json      live check rows + camera poses
--vehicle additionally spawns the X500 through make_world (PX4 not launched, vehicle id 9 / TCP 4569).
Exit code 0 = check OK and all images rendered, 1 = problems.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=3)
parser.add_argument("--split", default=None)
parser.add_argument("--out", default=None)
parser.add_argument("--warmup", type=int, default=120, help="rendered frames before the first capture")
parser.add_argument("--vehicle", action="store_true", help="spawn the X500 via make_world (no PX4)")
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
args = parser.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "width": args.width, "height": args.height,
                     "renderer": "RayTracedLighting"})

import numpy as np  # noqa: E402
import omni.usd  # noqa: E402

from dn_core.config import REPO_ROOT  # noqa: E402
from dn_core.raycast import line_of_sight  # noqa: E402
from dn_sim.scenes.indoor import IndoorSceneGenerator  # noqa: E402
from dn_sim.scenes.spawn import takeoff_position  # noqa: E402
from dn_sim.scenes.usd_check import check_usd_bears  # noqa: E402

CAM_Z = 1.3
HFOV = 69.0


def _free(scene, p, clearance: float = 0.3) -> bool:
    """Camera point p is in free space with `clearance` around it (scene height field + ceiling)."""
    if p[2] > scene.ceiling - 0.1:
        return False
    sp = scene.spec
    for dx in (-clearance, 0.0, clearance):
        for dy in (-clearance, 0.0, clearance):
            ij = sp.world_to_cell(np.array([p[0] + dx, p[1] + dy]))
            if not sp.in_bounds(ij) or scene.height[ij[0], ij[1]] > p[2] - 0.2:
                return False
    return True


def _in_view(scene, cam, yaw, targets, hfov=HFOV, max_dist=5.0):
    n = 0
    for t in targets:
        d = t[:2] - cam[:2]
        dist = float(np.linalg.norm(d))
        ang = abs((math.atan2(d[1], d[0]) - yaw + math.pi) % (2 * math.pi) - math.pi)
        if 0.5 <= dist <= max_dist and ang <= math.radians(hfov / 2 - 5) and \
                bool(line_of_sight(scene.height, scene.spec, cam, t, end_tolerance=0.4)[0]):
            n += 1
    return n


def bear_camera(scene, o):
    """Best close-up pose for object o: (position, yaw, pitch_deg, score) or None."""
    b = np.asarray(o.position, dtype=float)
    top = b + np.array([0.0, 0.0, 0.45 * o.size])
    furn = [np.array([(x.x0 + x.x1) / 2, (x.y0 + x.y1) / 2, min(x.z1, 1.0)]) for x in scene.boxes
            if x.kind != "wall"]
    best = None
    for dist in (1.6, 2.0, 2.4):
        for a in np.linspace(-math.pi, math.pi, 48, endpoint=False):
            cam = np.array([b[0] + dist * math.cos(a), b[1] + dist * math.sin(a), CAM_Z])
            if not _free(scene, cam):
                continue
            # the bear's centre and top must be visible (end tolerance: the bear's own support surface)
            los = line_of_sight(scene.height, scene.spec, np.stack([cam, cam]), np.stack([b, top]),
                                end_tolerance=max(0.25, o.size))
            if not los.all():
                continue
            yaw = math.atan2(b[1] - cam[1], b[0] - cam[0])
            score = _in_view(scene, cam, yaw, furn) + 2.0 * (scene.room_at(cam[:2]) == o.room) - 0.3 * abs(dist - 2.0)
            if best is None or score > best[3]:
                pitch = math.degrees(math.atan2(CAM_Z - b[2], dist))
                best = (cam, yaw, pitch, score)
    return best


def best_bear_yaw(scene, p0):
    """Yaw from p0 that sees most bears 1-8 m away, and a pitch that puts them in the image."""
    bears = [np.asarray(o.position, dtype=float) for o in scene.objects
             if np.linalg.norm(np.asarray(o.position[:2]) - p0[:2]) >= 1.0]
    yaws = np.linspace(-math.pi, math.pi, 72, endpoint=False)
    scores = [_in_view(scene, p0, y, bears, max_dist=8.0) for y in yaws]
    k = int(np.argmax(scores))
    seen = [b for b in bears if _in_view(scene, p0, float(yaws[k]), [b], max_dist=8.0)]
    dep = [math.degrees(math.atan2(p0[2] - b[2], np.linalg.norm(b[:2] - p0[:2]))) for b in seen]
    pitch = float(np.clip(np.mean(dep), 15.0, 35.0)) if dep else 15.0
    return float(yaws[k]), int(scores[k]), pitch


def main() -> int:
    out = Path(args.out) if args.out else Path(os.environ.get("DN_RUNS_DIR", REPO_ROOT / "runs")) / "bears"
    out.mkdir(parents=True, exist_ok=True)
    scene = IndoorSceneGenerator().generate(args.seed, args.split)
    omni.usd.get_context().new_stage()
    if args.vehicle:
        from dn_sim.tier2.pegasus_world import make_world, scene_usd
        world, _ = make_world(scene, "x500", vehicle_id=9, px4_autolaunch=False)
        usd = scene_usd(scene)
    else:
        from isaacsim.core.api.world import World
        from pegasus.simulator.logic.interface.pegasus_interface import PegasusInterface

        from dn_sim.tier2.pegasus_world import add_scene
        pg = PegasusInterface()
        pg._world = World(**pg._world_settings)          # same world settings as make_world
        world = pg.world
        usd = add_scene(scene)
    stage = omni.usd.get_context().get_stage()
    app.update()

    problems, rows = check_usd_bears(scene, stage, root="/World/DNScene/Objects")
    print(f"[render_bears] scene seed {scene.seed} ({scene.split}), USD {usd}", flush=True)
    for r in rows:
        print(f"[render_bears]  bear {r['id']} room {r['room']} {r['placement']:<16} size {r['size']:.3f} "
              f"pos err {r['origin_err']:.4f} m  centre xy err {r['centre_xy_err']:.4f}  bottom {r['bottom']:.3f} "
              f"/ support {r['support']:.3f}  extent {r['extent']}  visible {r['visible']}  label {r['label']}  "
              f"geoms {r['n_geom']}  collider {r['collider']}", flush=True)
    print("[render_bears] live check " + ("OK" if not problems else "PROBLEMS: " + "; ".join(problems)), flush=True)

    from isaacsim.core.utils.rotations import euler_angles_to_quat
    from isaacsim.sensors.camera import Camera
    from PIL import Image

    poses = {}
    for o in scene.objects:
        c = bear_camera(scene, o)
        if c is None:
            problems.append(f"bear {o.id}: no camera pose with line of sight")
            continue
        poses[f"bear_{o.id}"] = (c[0], c[1], c[2], 69.0)
    p0 = np.array([*takeoff_position(scene), CAM_Z])
    poses["drone_start"] = (p0, float(scene.start_yaw), 0.0, HFOV)
    yb, nb, pb = best_bear_yaw(scene, p0)
    print(f"[render_bears] drone_best yaw {math.degrees(yb):.0f} deg pitch {pb:.0f} sees {nb} bears 1-8 m away "
          f"(height-field LOS)", flush=True)
    poses["drone_best"] = (p0, yb, pb, HFOV)
    x0, y0, x1, y1 = scene.spec.extent
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    # top view (the scene has no ceiling prim): fit the larger extent into the smaller (vertical) FOV
    vfov = 2 * math.atan(math.tan(math.radians(60.0) / 2) * args.height / args.width)
    z_top = 1.1 * max(x1 - x0, y1 - y0) / 2 / math.tan(vfov / 2) + 2.5
    poses["overview"] = (np.array([cx, cy, z_top]), 0.0, 90.0, 60.0)

    cams = {}
    for name, (pos, yaw, pitch, _fov) in poses.items():
        cam = Camera(f"/World/bear_cams/{name}", position=np.asarray(pos, dtype=float),
                     resolution=(args.width, args.height),
                     orientation=euler_angles_to_quat(np.array([0.0, pitch, math.degrees(yaw)]), degrees=True))
        cams[name] = cam
    world.reset()
    for name, cam in cams.items():
        cam.initialize()
        w_ap = cam.get_horizontal_aperture()
        cam.set_focal_length(w_ap / (2 * math.tan(math.radians(poses[name][3]) / 2)))
        cam.set_clipping_range(0.05, 100.0)
    for _ in range(args.warmup):
        world.step(render=True)
    meta = {"seed": scene.seed, "split": scene.split, "usd": str(usd), "live_check": rows, "problems": problems,
            "images": {}}
    for name, cam in cams.items():
        rgba = cam.get_rgba()
        if rgba is None or np.asarray(rgba).size == 0:
            problems.append(f"{name}: no image")
            continue
        rgb = np.asarray(rgba)[..., :3].astype(np.uint8)
        path = out / f"{name}.png"
        Image.fromarray(rgb).save(path)
        pos, yaw, pitch, fov = poses[name]
        meta["images"][name] = {"path": str(path), "pos": [round(float(v), 3) for v in pos],
                                "yaw_deg": round(math.degrees(yaw), 1), "pitch_deg": round(pitch, 1),
                                "hfov_deg": fov, "mean": round(float(rgb.mean()), 1)}
        print(f"[render_bears] {name}: {path} pos {meta['images'][name]['pos']} yaw "
              f"{meta['images'][name]['yaw_deg']} pitch {pitch:.1f} mean {rgb.mean():.1f}", flush=True)
    (out / "bears.json").write_text(json.dumps(meta, indent=1))
    print("[render_bears] " + ("OK" if not problems else "PROBLEMS:\n  " + "\n  ".join(problems)), flush=True)
    return 0 if not problems else 1


if __name__ == "__main__":
    rc = 1
    try:
        rc = main()
    except Exception:  # noqa: BLE001
        import traceback
        traceback.print_exc()
    # SimulationApp.close() ends the process itself (exit code 0, unflushed stdout lost): flush and leave
    # with our own code instead (images and bears.json are already written)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
