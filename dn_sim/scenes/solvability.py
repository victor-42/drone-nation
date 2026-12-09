"""Scenario solvability check (lesson #4: validate the env before blaming the policy).

A scene is solvable when
  1. every object can be *seen* (3D line of sight from camera height) from at
     least one reachable flight position within `view_range`, and
  2. at least one such position is within `confirm_range` (close enough for the
     detector to confirm the object), and
  3. every door is passable for the drone (else rooms are silently sealed).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from dn_core.grid import max_pool
from dn_core.planning.distance import DistanceField, nearest_free_cell
from dn_core.planning.envelope import FlightEnvelope
from dn_core.raycast import line_of_sight
from dn_sim.scenes.indoor import Scene, split_of_seed


@dataclass
class SolvabilityReport:
    solvable: bool
    reachable_fraction: float           # of all free cells, reachable from start
    object_visible: list[bool] = field(default_factory=list)
    object_confirmable: list[bool] = field(default_factory=list)
    best_view_distance: list[float] = field(default_factory=list)
    rooms_reachable: list[bool] = field(default_factory=list)
    reason: str = ""


def check_solvability(scene: Scene, env: FlightEnvelope, *, view_range: float = 4.0,
                      confirm_range: float = 2.5, coarsen: int = 2, max_views: int = 400,
                      camera_pitch_deg: float = -15.0, camera_vfov_deg: float = 42.0,
                      fov_margin_deg: float = 3.0) -> SolvabilityReport:
    """`camera_*`: the object must also fit into the vertical FOV of the (yaw-only) camera from the
    view position; a drone at cruise height with a down-pitched camera cannot see a bear on a wardrobe."""
    spec = scene.spec.coarsen(coarsen)
    height_c = max_pool(scene.height, coarsen, fill=scene.ceiling)
    free = env.free_mask(height_c, spec.resolution)
    start_ij = spec.world_to_cell(scene.start_position[:2])
    start_ij = nearest_free_cell(free, start_ij, 4)
    if start_ij is None:
        return SolvabilityReport(False, 0.0, reason="start not in free space")
    field_ = DistanceField(free, spec, start_ij)
    reach = np.isfinite(field_.dist)
    reachable_fraction = float(reach.sum() / max(1, free.sum()))
    reach_ij = np.argwhere(reach)
    reach_xy = spec.cell_to_world(reach_ij)

    visible, confirmable, best = [], [], []
    for obj in scene.objects:
        d = np.linalg.norm(reach_xy - obj.position[:2], axis=1)
        near = np.nonzero(d <= view_range)[0]
        if len(near) == 0:
            visible.append(False)
            confirmable.append(False)
            best.append(float("inf"))
            continue
        if len(near) > max_views:        # spread the probes over the whole disc (not just the closest cells)
            near = near[np.linspace(0, len(near) - 1, max_views).astype(int)]
        cams = np.concatenate([reach_xy[near], np.full((len(near), 1), env.cruise_z)], axis=1)
        los = line_of_sight(scene.height, scene.spec, cams, np.broadcast_to(obj.position, cams.shape),
                            end_tolerance=min(0.15, obj.size / 2 + 0.02), ceiling=scene.ceiling)
        dist3 = np.linalg.norm(cams - obj.position, axis=1)
        elev = np.degrees(np.arctan2(obj.position[2] - cams[:, 2], np.linalg.norm(cams[:, :2] - obj.position[:2], axis=1)))
        half = camera_vfov_deg / 2 - fov_margin_deg
        in_fov = (elev >= camera_pitch_deg - half) & (elev <= camera_pitch_deg + half)
        ok = los & in_fov & (dist3 <= view_range)
        visible.append(bool(ok.any()))
        confirmable.append(bool((ok & (dist3 <= confirm_range)).any()))
        best.append(float(dist3[ok].min()) if ok.any() else float("inf"))

    room_ok = []
    for room in scene.rooms:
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
    solvable = not reasons
    return SolvabilityReport(solvable, reachable_fraction, visible, confirmable, best, room_ok, "; ".join(reasons))


def generate_solvable(generator, seed: int, env: FlightEnvelope, *, max_tries: int = 20, **kw):
    """Generate a scene for `seed`; if unsolvable, derive sub-seeds deterministically.
    Returns (scene, report, tries)."""
    for k in range(max_tries):
        sub_seed = seed if k == 0 else seed * 1000003 + k
        scene = generator.generate(sub_seed, split=split_of_seed(seed))
        rep = check_solvability(scene, env, **kw)
        if rep.solvable:
            return scene, rep, k + 1
    raise RuntimeError(f"seed {seed}: no solvable scene in {max_tries} tries (last: {rep.reason})")
