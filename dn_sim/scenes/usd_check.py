"""Check the target objects (teddy bears) of a USD stage against the generated `Scene`.

Works on any pxr: usd-core (`pip install usd-core`, no Kit), Isaac Sim's python, or a live Kit stage.
Used by tests/test_scene_objects.py and tools/bear_check.py.
"""
from __future__ import annotations

import numpy as np

from dn_sim.scenes.indoor import Scene


def usd_bears(stage, root: str = "/World/Objects") -> dict[int, dict]:
    """Object prims under `root` (as written by export.build_usd_stage): id -> world-space facts."""
    from pxr import Usd, UsdGeom, UsdPhysics

    t = Usd.TimeCode.Default()
    cache = UsdGeom.BBoxCache(t, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    out: dict[int, dict] = {}
    top = stage.GetPrimAtPath(root)
    if not top.IsValid():
        return out
    for prim in top.GetChildren():
        oid = prim.GetCustomDataByKey("dn:object_id")
        if oid is None:          # pre-v3 stages: plain spheres named <class>_<id>
            try:
                oid = int(prim.GetName().rsplit("_", 1)[1])
            except (IndexError, ValueError):
                continue
        rng = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        label = prim.GetAttribute("semantic:Semantics:params:semanticData")
        labels = prim.GetAttribute("semantics:labels:class")
        out[int(oid)] = {
            "path": str(prim.GetPath()),
            "min": np.array(rng.GetMin(), dtype=float), "max": np.array(rng.GetMax(), dtype=float),
            "origin": np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(t).ExtractTranslation()),
            "visible": UsdGeom.Imageable(prim).ComputeVisibility(t) != UsdGeom.Tokens.invisible,
            "label": label.Get() if label.IsValid() else None,
            "labels": list(labels.Get()) if labels.IsValid() and labels.Get() is not None else [],
            "n_geom": sum(1 for p in Usd.PrimRange(prim) if p.IsA(UsdGeom.Gprim)),
            "collider": any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(prim)),
        }
    return out


def check_usd_bears(sc: Scene, stage, root: str = "/World/Objects", tol: float = 0.05) -> tuple[list[str], list[dict]]:
    """Returns (problems, rows). rows: per object the measured numbers (for reports)."""
    bears = usd_bears(stage, root)
    problems: list[str] = []
    rows: list[dict] = []
    want = [o.id for o in sc.objects]
    if sorted(bears) != want:
        problems.append(f"object ids in USD {sorted(bears)} != scene {want}")
    for o in sc.objects:
        b = bears.get(o.id)
        if b is None:
            continue
        h = o.size / 2
        support = float(o.position[2] - h)               # floor (0) or furniture top
        centre = 0.5 * (b["min"] + b["max"])
        ext = b["max"] - b["min"]
        row = {"id": o.id, "path": b["path"], "room": o.room, "placement": o.placement, "size": round(o.size, 3),
               "origin_err": round(float(np.linalg.norm(b["origin"] - o.position)), 4),
               "centre_xy_err": round(float(np.linalg.norm(centre[:2] - o.position[:2])), 4),
               "bottom": round(float(b["min"][2]), 4), "support": round(support, 4),
               "extent": [round(float(e), 3) for e in ext], "visible": b["visible"], "label": b["label"],
               "n_geom": b["n_geom"], "collider": b["collider"]}
        rows.append(row)
        tag = f"bear {o.id} ({b['path']})"
        if not b["visible"]:
            problems.append(f"{tag}: invisible")
        if b["n_geom"] < 1:
            problems.append(f"{tag}: no geometry")
        if b["label"] != o.class_name and o.class_name not in b["labels"]:
            problems.append(f"{tag}: semantic label {b['label']!r}/{b['labels']} != {o.class_name!r}")
        if row["origin_err"] > tol or row["centre_xy_err"] > tol:
            problems.append(f"{tag}: position off by {row['origin_err']} m (centre xy {row['centre_xy_err']} m)")
        if not (0.5 * o.size <= ext.min() and ext.max() <= o.size + 1e-6):
            problems.append(f"{tag}: extent {row['extent']} does not match size {o.size:.3f}")
        if not (support - 0.01 <= b["min"][2] < support + tol):
            problems.append(f"{tag}: bottom {row['bottom']} vs support {row['support']}")
        if b["collider"]:
            problems.append(f"{tag}: has a collider (depth ray-casts would see it as an obstacle)")
    return problems, rows
