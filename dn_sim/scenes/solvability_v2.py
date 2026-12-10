"""Solvability check for 3D (voxel) scenes, sim-v2 (ADR 0013). Same contract as dn_sim.scenes.solvability:

  1. every room that is not sealed by a closed door is reachable at cruise height for the drone
     (flight slab blocking from the voxels, inflated by robot radius + safety margin);
  2. every bear is *seen* from at least one reachable cruise-height position within `view_range`: 3D line of
     sight through the voxels to >= `min_visible_fraction` of 7 probe points on the bear, inside the detector
     camera's vertical FOV (yaw is free);
  3. at least one such view is within `confirm_range`.
"""
from __future__ import annotations

import numpy as np

from dn_core.planning.distance import DistanceField, clearance_map, nearest_free_cell
from dn_core.planning.envelope import FlightEnvelope
from dn_sim.scenes.indoor import Scene, split_of_seed
from dn_sim.scenes.solvability import SolvabilityReport


def bear_probes(position: np.ndarray, size: float) -> np.ndarray:
    r = 0.4 * size
    off = np.array([[0, 0, 0], [0, 0, r], [r, 0, 0], [-r, 0, 0], [0, r, 0], [0, -r, 0], [0, 0, -0.5 * r]])
    return np.asarray(position)[None] + off


def flight_free_mask(scene: Scene, env: FlightEnvelope, coarsen: int = 2):
    vw = scene.world().coarsen(coarsen)
    block = vw.blocking(env.obstacle_z, env.cruise_z + env.vertical_clearance)
    return clearance_map(block, vw.spec.resolution) >= env.inflation_radius, vw.spec


def check_solvability_3d(scene: Scene, env: FlightEnvelope, *, view_range: float = 4.0, confirm_range: float = 2.5,
                         coarsen: int = 1, max_views: int = 300, camera_pitch_deg: float = -15.0,
                         camera_vfov_deg: float = 42.0, fov_margin_deg: float = 3.0,
                         min_visible_fraction: float = 0.25) -> SolvabilityReport:
    vw = scene.world()
    free, spec = flight_free_mask(scene, env, coarsen)
    start_ij = nearest_free_cell(free, spec.world_to_cell(scene.start_position[:2]), 4)
    if start_ij is None:
        return SolvabilityReport(False, 0.0, reason="start not in free space")
    field_ = DistanceField(free, spec, start_ij)
    reach = np.isfinite(field_.dist)
    reachable_fraction = float(reach.sum() / max(1, free.sum()))
    reach_xy = spec.cell_to_world(np.argwhere(reach))
    visible, confirmable, best = [], [], []
    half = camera_vfov_deg / 2 - fov_margin_deg
    for obj in scene.objects:
        d = np.linalg.norm(reach_xy - obj.position[:2], axis=1)
        near = np.nonzero(d <= view_range)[0]
        if len(near) == 0:
            visible.append(False)
            confirmable.append(False)
            best.append(float("inf"))
            continue
        near = near[np.argsort(d[near])]
        if len(near) > max_views:                  # closest half + an even spread over the rest
            k = max_views // 2
            near = np.concatenate([near[:k], near[k:][np.linspace(0, len(near) - k - 1, max_views - k).astype(int)]])
        cams = np.concatenate([reach_xy[near], np.full((len(near), 1), env.cruise_z)], axis=1)
        dist3 = np.linalg.norm(cams - obj.position, axis=1)
        elev = np.degrees(np.arctan2(obj.position[2] - cams[:, 2], np.linalg.norm(cams[:, :2] - obj.position[:2], axis=1)))
        in_fov = (elev >= camera_pitch_deg - half) & (elev <= camera_pitch_deg + half) & (dist3 <= view_range)
        ok = np.zeros(len(cams), bool)
        idx = np.nonzero(in_fov)[0]
        if len(idx):
            probes = bear_probes(obj.position, obj.size)
            P = len(probes)
            p0 = np.repeat(cams[idx], P, axis=0)
            p1 = np.tile(probes, (len(idx), 1))
            los = vw.line_of_sight(p0, p1, end_tolerance=min(0.12, obj.size / 2), step=0.025).reshape(len(idx), P)
            ok[idx] = los.mean(1) >= min_visible_fraction
        visible.append(bool(ok.any()))
        confirmable.append(bool((ok & (dist3 <= confirm_range)).any()))
        best.append(float(dist3[ok].min()) if ok.any() else float("inf"))
    sealed = set(getattr(scene, "sealed_rooms", []))
    room_ok = []
    for room in scene.rooms:
        if room.id in sealed:
            room_ok.append(True)
            continue
        cells = spec.world_to_cell(np.array([[room.x0, room.y0], [room.x1, room.y1]]))
        sub = reach[max(cells[0, 0], 0):cells[1, 0] + 1, max(cells[0, 1], 0):cells[1, 1] + 1]
        room_ok.append(bool(sub.any()))
    reasons = []
    if not all(visible):
        reasons.append(f"objects never visible: {[i for i, v in enumerate(visible) if not v]}")
    if not all(confirmable):
        reasons.append(f"objects never confirmable: {[i for i, v in enumerate(confirmable) if not v]}")
    if not all(room_ok):
        reasons.append(f"unreachable rooms: {[i for i, v in enumerate(room_ok) if not v]}")
    return SolvabilityReport(not reasons, reachable_fraction, visible, confirmable, best, room_ok, "; ".join(reasons))


def generate_solvable_3d(generator, seed: int, env: FlightEnvelope, *, max_tries: int = 20, **kw):
    for k in range(max_tries):
        sub = seed if k == 0 else seed * 1000003 + k
        scene = generator.generate(sub, split=split_of_seed(seed))
        rep = check_solvability_3d(scene, env, **kw)
        if rep.solvable:
            return scene, rep, k + 1
    raise RuntimeError(f"seed {seed}: no solvable 3D scene in {max_tries} tries (last: {rep.reason})")
