"""Render sim-v2 (3D) scenes: top-down plan + oblique 3D 'dollhouse' view (numpy/torch, no GL).

    python -m tools.render_scene_v2 --seed 3 --out docs/results/sim_v2/scene_3     # writes _top.png, _3d.png
    python -m tools.render_scene_v2 --seed 3 --view room:2 ...                    # 3D view inside room 2

Top-down colours: walls black; furniture by the height of its highest voxel (light = low, dark = tall);
cells with free space UNDER solid voxels (tables, beds, shelves, lamps, door lintels) tinted blue; door leaves
brown; bears red (placement letter next to them is not drawn - see the JSON); look-alikes orange; start blue.
3D view: ray-marched voxels without the ceiling, Lambert shading from the depth-map normals, colour by
surface height (floor beige, furniture tan..brown by height, walls grey), bears red, look-alikes orange.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from dn_core.voxel_world import band_mask
from dn_sim.scenes.flat_v2 import FlatSceneGenerator, flat_summary
from dn_sim.sensors.detector_v2 import FrameRenderer, RenderConfig
from tools.render_scene import save_png


def top_down(scene, scale: int = 3) -> np.ndarray:
    vw = scene.world()
    top = vw.top_height()
    ceil = scene.ceiling
    img = np.full(top.shape + (3,), 255.0)
    slab = vw.blocking(0.95, 1.65)
    wall = (top >= ceil - 0.06) & slab
    lintel = (top >= ceil - 0.06) & ~slab
    furn = (top > 0.02) & ~wall & ~lintel
    shade = 215 - 140 * np.clip(top / 2.2, 0, 1)
    img[furn] = shade[furn, None]
    low_free = (vw.bits & np.int64(band_mask(0.02, 0.45))) == 0
    over = furn & low_free
    img[over] = img[over] * 0.5 + np.array([60, 110, 230]) * 0.5
    door = np.zeros(top.shape, bool)
    for p in scene.parts:
        if p.kind == "door":
            i0, j0, i1, j1 = vw.cell_range(p.x0, p.y0, p.x1, p.y1)
            door[i0:max(i1, i0 + 1), j0:max(j1, j0 + 1)] = True
    img[door] = [150, 90, 40]
    img[wall] = 0
    img[lintel] = [120, 120, 120]
    img = np.repeat(np.repeat(img, scale, 0), scale, 1)

    def dot(xy, color, r):
        i, j = (np.asarray(xy[:2]) / vw.spec.resolution * scale).astype(int)
        img[max(0, i - r):i + r + 1, max(0, j - r):j + r + 1] = color
    for o in scene.distractors:
        dot(o.position, [255, 150, 0], 3)
    for o in scene.objects:
        dot(o.position, [220, 0, 0], 4)
    dot(scene.start_position, [0, 0, 255], 4)
    return np.flipud(np.transpose(img, (1, 0, 2))).clip(0, 255).astype(np.uint8)


def look_rot(eye, target):
    f = np.asarray(target, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f)
    left = np.cross([0, 0, 1.0], f)
    left /= np.linalg.norm(left)
    up = np.cross(f, left)
    return np.stack([f, left, up], 1)                   # camera (x fwd, y left, z up) -> world


def view3d(scene, eye, target, width=640, height=420, hfov=80.0, max_range=30.0, cutaway=True) -> np.ndarray:
    rc = RenderConfig(width=width, height=height, hfov_deg=hfov, vfov_deg=hfov * height / width, mount_pitch_deg=0.0,
                      max_range=max_range, step=0.03)
    r = FrameRenderer(scene, rc)
    r.refine = 6
    if cutaway:
        r.ceiling = torch.tensor([1e3])
        r.oob_solid = False
    rot = look_rot(eye, target)
    out = r.render(np.array([eye]), rot[None], chunk=600)
    depth = out["depth"][0]
    inst = out["inst"][0]
    dirs = out["dirs"][0].reshape(height, width, 3)
    pts = np.asarray(eye)[None, None] + dirs * depth[..., None]
    gx = np.gradient(pts, axis=1)
    gy = np.gradient(pts, axis=0)
    n = np.cross(gx, gy)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    n *= np.where((n * dirs).sum(-1, keepdims=True) > 0, -1, 1)
    light = np.array([0.4, 0.3, 0.86])
    lam = np.clip((n * light).sum(-1), 0, 1) * 0.65 + 0.35
    z = pts[..., 2]
    vw = scene.world()
    top = vw.top_height()
    ij = vw.spec.clip(vw.spec.world_to_cell(pts[..., :2] - dirs[..., :2] * 0.01 + 0.0))
    is_wall = top[ij[..., 0], ij[..., 1]] >= scene.ceiling - 0.06
    base = np.zeros((height, width, 3))
    t = np.clip(z / 2.2, 0, 1)[..., None]
    base[:] = (1 - t) * np.array([214, 170, 110]) + t * np.array([110, 70, 40])
    base[z < 0.03] = [235, 225, 200]
    base[is_wall & (z >= 0.03)] = [190, 190, 198]
    K = r.n_bears
    base[(inst >= 0) & (inst < K)] = [230, 20, 20]
    base[inst >= K] = [255, 150, 0]
    img = base * lam[..., None]
    img[depth >= max_range - 1e-3] = [250, 250, 255]
    return img.clip(0, 255).astype(np.uint8)


def default_views(scene):
    x0, y0, x1, y1 = scene.spec.extent
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    eye = np.array([x0 - 0.15 * (x1 - x0), y0 - 0.35 * (y1 - y0), 0.9 * max(x1 - x0, y1 - y0)])
    return [("3d", eye, np.array([cx, cy, 0.0]), 70.0)]


def room_view(scene, room_id: int):
    r = scene.rooms[room_id]
    # eye in a corner at 2.2 m, looking at the opposite corner's floor: the yaw shows most of the room
    eye = np.array([r.x0 + 0.25, r.y0 + 0.25, min(2.2, scene.ceiling - 0.15)])
    tgt = np.array([r.x1, r.y1, 0.2])
    return eye, tgt


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="scene")
    ap.add_argument("--rooms", type=int, nargs="*", default=[], help="also render a 3D view inside these rooms")
    args = ap.parse_args(argv)
    scene = FlatSceneGenerator().generate(args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_png(f"{out}_top.png", top_down(scene))
    for name, eye, tgt, fov in default_views(scene):
        save_png(f"{out}_{name}.png", view3d(scene, eye, tgt, hfov=fov))
    for rid in args.rooms:
        eye, tgt = room_view(scene, rid)
        save_png(f"{out}_room{rid}.png", view3d(scene, eye, tgt, hfov=95.0, cutaway=False, max_range=12.0))
    s = flat_summary(scene)
    s["objects_detail"] = [{"id": o.id, "pos": [round(float(v), 2) for v in o.position], "placement": o.placement,
                            "room": o.room, "room_type": scene.room_types[o.room]} for o in scene.objects]
    s["distractors_detail"] = [{"class": o.class_name, "pos": [round(float(v), 2) for v in o.position]}
                               for o in scene.distractors]
    Path(f"{out}.json").write_text(json.dumps(s, indent=1, default=float))
    print(json.dumps({k: s[k] for k in ("size", "rooms", "room_types", "doors", "doors_closed", "doors_half",
                                        "placements")}, default=float))
    print(f"{out}_top.png", f"{out}_3d.png", math.nan if not args.rooms else args.rooms)


if __name__ == "__main__":
    main()
