import collections

import numpy as np
import pytest

from dn_core.planning.envelope import FlightEnvelope
from dn_sim.scenes.export import rasterize_dict, scene_to_dict
from dn_sim.scenes.indoor import (
    CATALOG,
    IndoorSceneGenerator,
    SceneGenerationError,
    seeds_for_split,
    split_of_seed,
)
from dn_sim.scenes.solvability import check_solvability, generate_solvable
from tests.conftest import small_scene_config


def test_generation_is_deterministic():
    g = IndoorSceneGenerator(small_scene_config())
    a, b = g.generate(11), g.generate(11)
    assert np.array_equal(a.height, b.height)
    assert [o.position.tolist() for o in a.objects] == [o.position.tolist() for o in b.objects]
    assert not np.array_equal(a.height, g.generate(12).height)


def test_split_partition():
    counts = collections.Counter(split_of_seed(s) for s in range(5000))
    assert 0.77 < counts["train"] / 5000 < 0.83 and counts["val"] > 400 and counts["test"] > 400
    assert all(split_of_seed(s) == "val" for s in seeds_for_split("val", 10))


def test_held_out_furniture_only_in_test():
    g = IndoorSceneGenerator()
    held = {k.name for k in CATALOG if k.held_out}
    train_kinds = {b.kind for s in seeds_for_split("train", 15) for b in g.generate(s).boxes}
    test_kinds = {b.kind for s in seeds_for_split("test", 15) for b in g.generate(s).boxes}
    assert not (train_kinds & held)
    assert test_kinds & held


def test_scene_invariants(small_scene):
    sc = small_scene
    res = sc.spec.resolution
    walls = sc.height >= sc.ceiling - 1e-6
    # outer walls closed and at least two cells thick
    assert walls[:2, :].all() and walls[-2:, :].all() and walls[:, :2].all() and walls[:, -2:].all()
    for o in sc.objects:
        half = o.size / 2
        ij = sc.spec.world_to_cell(np.array([o.position[:2]]))[0]
        assert sc.height[ij[0], ij[1]] <= o.position[2] - half + 1e-3, "object inside a solid"
    assert sc.height_at(sc.start_position[:2]) < sc.start_position[2] - 0.3
    assert res == 0.05


def test_solvability_and_unsolvable_doors(envelope):
    g = IndoorSceneGenerator(small_scene_config())
    scene, rep, tries = generate_solvable(g, 5, envelope)
    assert rep.solvable and all(rep.object_confirmable) and all(rep.rooms_reachable)
    # doors narrower than the drone -> some room unreachable (or a generation error) on a multi-room scene
    narrow = IndoorSceneGenerator(small_scene_config(door_width=(0.6, 0.7), max_rooms=4, size_x=(10, 11)))
    found_blocked = False
    for s in range(10):
        try:
            sc = narrow.generate(s)
        except SceneGenerationError:
            continue
        if len(sc.rooms) > 1 and not all(check_solvability(sc, envelope).rooms_reachable):
            found_blocked = True
            break
    assert found_blocked


def test_fov_aware_solvability_rejects_unseeable_object(small_scene, envelope):
    sc = small_scene
    obj = sc.objects[0]
    old = obj.position.copy()
    try:
        obj.position = np.array([old[0], old[1], 2.4])      # floating near the ceiling: never in a down-pitched FOV
        rep = check_solvability(sc, envelope, camera_pitch_deg=-15, camera_vfov_deg=42)
        assert not rep.object_visible[0]
    finally:
        obj.position = old


def test_export_roundtrip(small_scene):
    d = scene_to_dict(small_scene)
    h = rasterize_dict(d)
    assert h.shape == small_scene.height.shape
    assert np.allclose(h, small_scene.height, atol=1e-5)


def test_dynamic_actor_motion():
    g = IndoorSceneGenerator(small_scene_config(num_dynamic_actors=(1, 1)))
    sc = next(g.generate(s) for s in range(30) if g.generate(s).dynamic_actors)
    a = sc.dynamic_actors[0]
    L = float(np.linalg.norm(a.b - a.a))
    ps = np.array([a.position(t) for t in np.linspace(0, 4 * L / a.speed, 200)])
    seg = (ps - a.a) @ (a.b - a.a) / L ** 2
    assert seg.min() >= -1e-6 and seg.max() <= 1 + 1e-6
    assert np.linalg.norm(a.velocity(0.0)) == pytest.approx(a.speed)


def test_envelope_free_mask(small_scene):
    env = FlightEnvelope()
    free = env.free_mask(small_scene.height, small_scene.spec.resolution)
    assert free.any()
    assert not free[small_scene.height > env.obstacle_z].any()
