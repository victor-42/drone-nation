"""Pure evaluation / planning functions of tools/gcs_room_test.py (room-to-room GCS test) and the sim depth
node's local-frame offset (dn_demo.sensing.local_frame_offset)."""
from __future__ import annotations

import numpy as np
import pytest

from dn_demo.sensing import local_frame_offset
from tools import gcs_room_test as rt


@pytest.fixture(scope="module")
def scene():
    from dn_sim.scenes.indoor import IndoorSceneGenerator
    return IndoorSceneGenerator().generate(3, "train")


def test_path_length_and_clearance_samples(scene):
    assert rt.path_length([[0, 0], [3, 4], [3, 5]]) == pytest.approx(6.0)
    assert rt.path_length([[1, 1]]) == 0.0
    dist = rt.centre_distance_map(scene.height, scene.spec.resolution)
    # a point inside a wall has no clearance, the room centre has plenty
    door = scene.doors[0]
    wall_pt = (door.coord, door.hi + 0.5) if door.axis == "x" else (door.hi + 0.5, door.coord)
    c = rt.sample_clearance(dist, scene.spec, [wall_pt, (-5.0, -5.0)])
    assert c[0] <= -rt.ROBOT_RADIUS + 1e-9          # centre on an occupied cell
    assert c[1] == pytest.approx(-rt.ROBOT_RADIUS)   # outside the map counts as a collision


def test_pick_plan_crosses_a_door(scene):
    from dn_sim.scenes.spawn import takeoff_position
    spawn = takeoff_position(scene)
    plan = rt.pick_plan(scene, spawn)
    assert plan.start_room == scene.room_at(spawn)
    assert plan.target_room != plan.start_room and plan.target_room >= 0
    assert 3.0 <= plan.path_length_m <= 7.0
    assert plan.target_clearance_m >= 0.8
    assert plan.door and sorted(plan.door["rooms"]) == sorted([plan.start_room, plan.target_room])
    # waypoints: in front of / in / behind the door, then the target
    assert len(plan.waypoints) == 4 and tuple(plan.waypoints[-1]) == tuple(plan.target)
    k = 0 if plan.door["axis"] == "x" else 1
    assert plan.waypoints[1][k] == pytest.approx(plan.door["coord"], abs=1e-3)
    assert scene.room_at(plan.waypoints[0]) == plan.start_room
    assert scene.room_at(plan.waypoints[2]) == plan.target_room


def _traj(points, z=1.3, dt=0.1):
    """GT samples along a polyline, 5 cm steps, ending with a touchdown."""
    out, t = [], 0.0
    pts = np.asarray(points, dtype=float)
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(2, int(np.linalg.norm(b - a) / 0.05))
        for s in np.linspace(0, 1, n, endpoint=False):
            p = a + (b - a) * s
            out.append({"t": t, "p": [p[0], p[1], z]})
            t += dt
    out.append({"t": t, "p": [pts[-1][0], pts[-1][1], z]})
    out.append({"t": t + 2.0, "p": [pts[-1][0], pts[-1][1], 0.02]})
    return out


def test_evaluate_success_and_failures(scene):
    from dn_sim.scenes.spawn import takeoff_position
    spawn = takeoff_position(scene)
    plan = rt.pick_plan(scene, spawn)
    good = _traj([spawn, *plan.waypoints])
    m = rt.evaluate(scene, good, plan.target, plan.target_room, landed=True, disarmed=True, flight_ok=True)
    assert m["success"], m
    assert m["final_error_m"] < 1e-6 and m["final_room"] == plan.target_room
    assert m["min_clearance_m"] >= 0.0
    assert m["path_length_m"] == pytest.approx(rt.path_length([spawn, *plan.waypoints]), rel=0.05)
    assert m["landed_disarmed_in_target_room"]
    # 0.6 m short of the target -> fail (tolerance 0.5 m)
    tgt = np.asarray(plan.target)
    short = tgt - 0.6 * (tgt - np.asarray(plan.waypoints[-2])) / np.linalg.norm(tgt - np.asarray(plan.waypoints[-2]))
    m = rt.evaluate(scene, _traj([spawn, *plan.waypoints[:-1], short]), plan.target, plan.target_room)
    assert not m["success"] and m["final_error_m"] == pytest.approx(0.6, abs=0.01)
    # a leg through a solid (here: out through the outer wall and back) has negative clearance -> fail even
    # though the end is right (with the 0.24 m AOS 7 radius the straight spawn->target line of this scene fits
    # through the door, so it no longer serves as the wall example)
    outside = [-1.0, -1.0]
    m = rt.evaluate(scene, _traj([spawn, outside, plan.target]), plan.target, plan.target_room)
    assert m["min_clearance_m"] < 0 and not m["success"]
    # not disarmed -> fail; no samples -> fail
    assert not rt.evaluate(scene, good, plan.target, plan.target_room, disarmed=False)["success"]
    assert not rt.evaluate(scene, [], plan.target, plan.target_room)["success"]


def test_local_frame_offset():
    spawn = [4.0, 2.0, 0.0]
    assert np.allclose(local_frame_offset(spawn), spawn)
    # vehicle truly at scene (5, 3), its estimate says local (1.4, 0.7): origin at scene (3.6, 2.3)
    o = local_frame_offset(spawn, [5.0, 3.0, 1.3], [1.4, 0.7, 1.25])
    assert np.allclose(o, [3.6, 2.3, 0.0])
    assert np.allclose(local_frame_offset(spawn, [5.0, 3.0, 1.3], [np.nan, 0.0, 0.0]), spawn)
