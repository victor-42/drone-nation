"""Export a `Scene` so Tier 1 (Isaac Lab) and Tier 2 (Isaac Sim + Pegasus) build the *same* layout.

`scene_to_dict` / `scene_from_dict` give a JSON description (boxes, walls as
boxes, doors, objects, start pose, actors) that is simulator-agnostic.
`build_usd_stage` turns it into USD prims (cubes for walls/furniture, a teddy-bear
placeholder (spheres + semantic label) per object) and requires `pxr` (Isaac Sim or usd-core). The bear
placeholders (scene USD v3) are checked with pxr outside Kit (tests/test_scene_objects.py, tools/bear_check.py)
but have not been rendered in Isaac yet; asset paths for real furniture /
teddy-bear meshes come from DN_ASSET_ROOT (lessons §3: no hard-coded paths).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from dn_sim.scenes.indoor import IndoorSceneGenerator, Scene

FORMAT_VERSION = 1


def wall_boxes(scene: Scene, min_cells: int = 1) -> list[dict]:
    """Decompose full-height cells (walls) into axis-aligned boxes (row-run merging)."""
    walls = scene.height >= scene.ceiling - 1e-6
    lab, n = ndimage.label(walls)
    res = scene.spec.resolution
    x0, y0 = scene.spec.origin
    out = []
    for sl in ndimage.find_objects(lab):
        if sl is None:
            continue
        sub = walls[sl]
        # greedy rectangles within the component's bounding box
        used = np.zeros_like(sub)
        for i in range(sub.shape[0]):
            j = 0
            while j < sub.shape[1]:
                if sub[i, j] and not used[i, j]:
                    j1 = j
                    while j1 < sub.shape[1] and sub[i, j1] and not used[i, j1]:
                        j1 += 1
                    i1 = i + 1
                    while i1 < sub.shape[0] and sub[i1, j:j1].all() and not used[i1, j:j1].any():
                        i1 += 1
                    used[i:i1, j:j1] = True
                    if (i1 - i) * (j1 - j) >= min_cells:
                        gi, gj = sl[0].start + i, sl[1].start + j
                        out.append({"x0": x0 + gi * res, "y0": y0 + gj * res,
                                    "x1": x0 + (sl[0].start + i1) * res, "y1": y0 + (sl[1].start + j1) * res,
                                    "z0": 0.0, "z1": scene.ceiling, "kind": "wall"})
                    j = j1
                else:
                    j += 1
    return out


def scene_to_dict(scene: Scene) -> dict:
    return {
        "format_version": FORMAT_VERSION,
        "seed": scene.seed, "split": scene.split,
        "extent": list(scene.spec.extent), "resolution": scene.spec.resolution, "ceiling": scene.ceiling,
        "walls": wall_boxes(scene),
        "furniture": [{"x0": b.x0, "y0": b.y0, "x1": b.x1, "y1": b.y1, "z0": b.z0, "z1": b.z1, "kind": b.kind,
                       "room": b.room} for b in scene.boxes],
        "rooms": [{"id": r.id, "x0": r.x0, "y0": r.y0, "x1": r.x1, "y1": r.y1} for r in scene.rooms],
        "doors": [{"axis": d.axis, "coord": d.coord, "lo": d.lo, "hi": d.hi, "rooms": list(d.rooms)}
                  for d in scene.doors],
        "objects": [{"id": o.id, "class": o.class_name, "position": o.position.tolist(), "size": o.size,
                     "placement": o.placement, "room": o.room} for o in scene.objects],
        "start": {"position": scene.start_position.tolist(), "yaw": scene.start_yaw},
        "actors": [{"a": a.a.tolist(), "b": a.b.tolist(), "speed": a.speed, "radius": a.radius,
                    "height": a.height, "phase": a.phase} for a in scene.dynamic_actors],
    }


def save_scene_json(scene: Scene, path: str | Path):
    Path(path).write_text(json.dumps(scene_to_dict(scene), indent=1))


def rasterize_dict(d: dict) -> np.ndarray:
    """Rebuild the height field from the exported boxes (round-trip check for the exporter)."""
    from dn_core.grid import GridSpec
    x0, y0, x1, y1 = d["extent"]
    spec = GridSpec.from_bounds(x0, y0, x1, y1, d["resolution"])
    h = np.zeros(spec.shape, dtype=np.float32)
    for b in d["walls"] + d["furniture"]:
        # same conservative rasterisation as the generator (any partially covered cell is solid)
        IndoorSceneGenerator._fill(h, spec, b["x0"], b["y0"], b["x1"], b["y1"], b["z1"], mode="max")
    return h


def _furniture_color(kind: str) -> tuple[float, float, float]:
    """Stable pseudo-random colour per furniture kind (visual only)."""
    h = sum(ord(c) * (i + 1) for i, c in enumerate(kind))
    return (0.3 + (h % 7) / 14, 0.25 + (h % 5) / 12, 0.2 + (h % 3) / 8)


# Teddy-bear placeholder, in units of the object size s, relative to the object centre (the generator's
# `position` is the centre of an s-cube whose bottom rests on the floor / furniture top):
# (name, (x, y, z), radius). Bottom of the body = -0.5 s, top of the ears = +0.47 s, |x|,|y| <= 0.4 s.
BEAR_PARTS = (
    ("body", (0.0, 0.0, -0.20), 0.30),
    ("head", (0.0, 0.0, 0.25), 0.20),
    ("ear_l", (0.0, 0.13, 0.40), 0.07),
    ("ear_r", (0.0, -0.13, 0.40), 0.07),
    ("arm_l", (0.0, 0.30, -0.10), 0.10),
    ("arm_r", (0.0, -0.30, -0.10), 0.10),
    ("snout", (0.17, 0.0, 0.22), 0.07),
)
BEAR_COLOR = (0.45, 0.27, 0.12)


def add_object_prim(stage, path: str, o: dict):
    """One target object: a visible teddy-bear placeholder (spheres) under an Xform at the object centre,
    tagged with a semantic class label (`o['class']`). No collider (v0 lesson: depth ray-casts must not
    treat bears as walls). Requires pxr."""
    from pxr import Gf, Sdf, UsdGeom

    s = float(o["size"])
    root = UsdGeom.Xform.Define(stage, path)
    UsdGeom.XformCommonAPI(root).SetTranslate(Gf.Vec3d(*[float(v) for v in o["position"]]))
    root.CreateVisibilityAttr(UsdGeom.Tokens.inherited)
    for name, (x, y, z), r in BEAR_PARTS:
        sph = UsdGeom.Sphere.Define(stage, f"{path}/{name}")
        sph.CreateRadiusAttr(r * s)
        sph.CreateDisplayColorAttr([Gf.Vec3f(*BEAR_COLOR)])
        UsdGeom.XformCommonAPI(sph).SetTranslate(Gf.Vec3d(x * s, y * s, z * s))
    prim = root.GetPrim()
    # semantic label, both flavours: UsdSemantics.LabelsAPI (Isaac Sim >= 4.5) and the legacy SemanticsAPI
    try:
        from pxr import UsdSemantics
        UsdSemantics.LabelsAPI.Apply(prim, "class").CreateLabelsAttr([o["class"]])
    except ImportError:  # pragma: no cover - older USD
        pass
    prim.AddAppliedSchema("SemanticsAPI:Semantics")
    prim.CreateAttribute("semantic:Semantics:params:semanticType", Sdf.ValueTypeNames.String).Set("class")
    prim.CreateAttribute("semantic:Semantics:params:semanticData", Sdf.ValueTypeNames.String).Set(o["class"])
    prim.SetCustomDataByKey("dn:object_id", int(o["id"]))
    prim.SetCustomDataByKey("dn:placement", str(o.get("placement", "")))
    return root


def build_usd_stage(d: dict, stage_path: str | Path):
    """Create a USD stage with one cube prim per box and a teddy-bear placeholder per object.
    Requires pxr (ships with Isaac Sim; `pip install usd-core` works for tests without Kit)."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateNew(str(stage_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World/Scene")
    for k, b in enumerate(d["walls"] + d["furniture"]):
        path = f"/World/Scene/{b['kind']}_{k:04d}"
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.0)
        xf = UsdGeom.XformCommonAPI(cube)
        xf.SetTranslate(Gf.Vec3d((b["x0"] + b["x1"]) / 2, (b["y0"] + b["y1"]) / 2, (b["z0"] + b["z1"]) / 2))
        xf.SetScale(Gf.Vec3f(b["x1"] - b["x0"], b["y1"] - b["y0"], b["z1"] - b["z0"]))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        color = (0.75, 0.75, 0.72) if b["kind"] == "wall" else _furniture_color(b["kind"])
        cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    floor = UsdGeom.Cube.Define(stage, "/World/Scene/floor")
    floor.CreateSizeAttr(1.0)
    ext_x = max(b["x1"] for b in d["walls"])
    ext_y = max(b["y1"] for b in d["walls"])
    UsdGeom.XformCommonAPI(floor).SetTranslate(Gf.Vec3d(ext_x / 2, ext_y / 2, -0.05))
    UsdGeom.XformCommonAPI(floor).SetScale(Gf.Vec3f(ext_x, ext_y, 0.1))
    floor.CreateDisplayColorAttr([Gf.Vec3f(0.55, 0.45, 0.35)])
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
    UsdGeom.Xform.Define(stage, "/World/Objects")
    for o in d["objects"]:
        add_object_prim(stage, f"/World/Objects/{o['class']}_{o['id']:02d}", o)
    # default prim must be a root prim, otherwise references to this file resolve to nothing
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    stage.GetRootLayer().Save()
    return stage
