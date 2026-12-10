"""Target objects (teddy bears) at the generator and USD level.

Generator: every bear lies inside its room, rests on the floor or on a furniture top, and never
intersects furniture. USD: `build_usd_stage` puts a visible, semantically labelled bear prim at every
Scene object (checked with usd-core / pxr when installed; Isaac Sim ships pxr too).
"""
from __future__ import annotations

import numpy as np
import pytest

from dn_sim.scenes.export import build_usd_stage, scene_to_dict
from dn_sim.scenes.indoor import IndoorSceneGenerator, Scene, split_of_seed

SEEDS = list(range(40))
EPS = 1e-6


@pytest.fixture(scope="module")
def scenes() -> dict[int, Scene]:
    g = IndoorSceneGenerator()
    return {s: g.generate(s, split_of_seed(s)) for s in SEEDS}


def _footprint_overlaps(o, b, gap: float = 0.0) -> bool:
    h = o.size / 2
    x, y = o.position[:2]
    return not (x + h + gap <= b.x0 or b.x1 + gap <= x - h or y + h + gap <= b.y0 or b.y1 + gap <= y - h)


def check_scene_objects(sc: Scene):
    assert sc.objects, "scene without target objects"
    assert [o.id for o in sc.objects] == list(range(len(sc.objects)))
    rooms = {r.id: r for r in sc.rooms}
    for o in sc.objects:
        h = o.size / 2
        x, y, z = (float(v) for v in o.position)
        assert o.class_name == "teddy_bear"
        assert o.placement in ("on_furniture", "beside_furniture", "open_floor")
        # inside its room (whole footprint) and the height-field agrees on the room id
        r = rooms[o.room]
        assert r.contains(x - h, y - h) and r.contains(x + h, y + h), f"bear {o.id} not inside room {o.room}"
        assert sc.room_at((x, y)) == o.room
        bottom = z - h
        assert bottom >= -EPS, f"bear {o.id} below the floor"
        assert z + h < sc.ceiling
        if o.placement == "on_furniture":
            tops = [b for b in sc.boxes if abs(b.z1 - bottom) < 1e-6 and b.x0 - EPS <= x - h and x + h <= b.x1 + EPS
                    and b.y0 - EPS <= y - h and y + h <= b.y1 + EPS]
            assert tops, f"bear {o.id} on_furniture but not resting on a furniture top"
            assert tops[0].room == o.room
        else:
            assert abs(bottom) < 1e-6, f"bear {o.id} ({o.placement}) not on the floor"
            hit = [b.kind for b in sc.boxes if _footprint_overlaps(o, b)]
            assert not hit, f"bear {o.id} ({o.placement}) intersects furniture {hit}"
            if o.placement == "beside_furniture":
                gaps = [max(b.x0 - (x + h), (x - h) - b.x1, b.y0 - (y + h), (y - h) - b.y1) for b in sc.boxes]
                assert min(gaps) <= 0.25 + 1e-6, f"bear {o.id} beside_furniture but {min(gaps):.2f} m away"
        # the height field under the whole footprint is below the bear's bottom
        cs = np.array([[x + dx, y + dy] for dx in (-h, 0, h) for dy in (-h, 0, h)])
        assert (sc.height_at(cs) <= bottom + 1e-3).all()
    pos = sc.object_positions()
    d = np.linalg.norm(pos[:, None, :2] - pos[None, :, :2], axis=-1) + np.eye(len(pos)) * 1e9
    assert d.min() > 0.3


def test_seed3_train_bears(scenes):
    sc = scenes[3]
    assert sc.split == "train"
    # pinned to the AOS 7 scene generator (doors 0.8-1.0 m, furniture gaps 0.7-0.9 m, ADR 0008/0010)
    assert [o.id for o in sc.objects] == [0, 1, 2]
    assert [o.room for o in sc.objects] == [1, 2, 0]
    assert [o.placement for o in sc.objects] == ["beside_furniture", "open_floor", "beside_furniture"]
    check_scene_objects(sc)


@pytest.mark.parametrize("seed", SEEDS)
def test_scene_objects_valid(scenes, seed):
    check_scene_objects(scenes[seed])


@pytest.mark.parametrize("seed", SEEDS)
def test_no_bear_overlaps_the_takeoff_spot(scenes, seed):
    """A bear used to be able to land on top of the take-off point: PhysX would "find" it (and crash the
    airframe into it) the instant the sim armed. `IndoorSceneGenerator._relocate_bears_near_start` must
    keep every bear at least `start_object_clearance` away."""
    sc = scenes[seed]
    clearance = IndoorSceneGenerator().cfg.start_object_clearance
    for o in sc.objects:
        d = float(np.linalg.norm(o.position[:2] - sc.start_position[:2]))
        assert d >= clearance - 1e-9, f"seed {seed} bear {o.id} is {d:.2f} m from the take-off spot"


def test_bears_spread_across_rooms_not_one_or_two(scenes):
    """Bears used to cluster wherever furniture happened to concentrate (furniture is picked from the
    whole scene, not room by room). Across a batch of multi-room scenes, most of a scene's rooms should
    get at least one bear."""
    fracs = []
    for seed in SEEDS:
        sc = scenes[seed]
        if len(sc.rooms) < 3 or len(sc.objects) < 3:
            continue
        used = len({o.room for o in sc.objects})
        fracs.append(used / min(len(sc.rooms), len(sc.objects)))
    assert fracs, "no multi-room scene with >= 3 bears in the sample"
    assert np.mean(fracs) > 0.85, f"bears still cluster into too few rooms on average: {np.mean(fracs):.2f}"


def test_scene_dict_has_objects(scenes):
    d = scene_to_dict(scenes[3])
    assert len(d["objects"]) == 3
    o = d["objects"][1]
    assert o["class"] == "teddy_bear" and o["placement"] == "open_floor" and len(o["position"]) == 3


def test_gcs_scene_fixture_in_sync(scenes):
    """The Rust GCS parses gcs/crates/dn-gcs-core/tests/fixtures/scene_seed3_train.json (map.rs test):
    it must stay the real scene_to_dict output."""
    import json
    from pathlib import Path

    fx = Path(__file__).resolve().parents[1] / "gcs/crates/dn-gcs-core/tests/fixtures/scene_seed3_train.json"
    d = json.loads(fx.read_text())
    ref = scene_to_dict(scenes[3])
    assert d["objects"] == json.loads(json.dumps(ref["objects"]))
    assert d["furniture"] == json.loads(json.dumps(ref["furniture"]))



# --------------------------------------------------------------------------- USD (needs pxr)
@pytest.mark.parametrize("seed", [3, 0, 7, 18])
def test_usd_bears(scenes, seed, tmp_path):
    pytest.importorskip("pxr", reason="needs pxr (pip install usd-core, or Isaac Sim's python)")
    from pxr import Usd

    from dn_sim.scenes.usd_check import check_usd_bears

    sc = scenes[seed]
    path = tmp_path / f"scene_{seed}.usda"
    build_usd_stage(scene_to_dict(sc), path)
    problems, rows = check_usd_bears(sc, Usd.Stage.Open(str(path)))
    assert not problems
    assert len(rows) == len(sc.objects)
    assert all(r["visible"] and r["label"] == "teddy_bear" and r["n_geom"] >= 2 and not r["collider"] for r in rows)


def test_usd_bears_survive_reference(scenes, tmp_path):
    """make_world references the scene file at /World/DNScene: bears must come along at the same place."""
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    from dn_sim.scenes.usd_check import check_usd_bears

    sc = scenes[3]
    path = tmp_path / "scene.usda"
    build_usd_stage(scene_to_dict(sc), path)
    host = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(host, "/World")
    host.DefinePrim("/World/DNScene").GetReferences().AddReference(str(path))
    kids = host.GetPrimAtPath("/World/DNScene/Objects").GetChildren()
    assert [k.GetName() for k in kids] == [f"teddy_bear_{i:02d}" for i in range(len(sc.objects))]
    problems, _ = check_usd_bears(sc, host, root="/World/DNScene/Objects")
    assert not problems


def test_usd_check_catches_bad_stage(scenes, tmp_path):
    """The checker itself: a moved / hidden / missing bear is reported."""
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom

    from dn_sim.scenes.usd_check import check_usd_bears

    sc = scenes[3]
    path = tmp_path / "scene.usda"
    build_usd_stage(scene_to_dict(sc), path)
    st = Usd.Stage.Open(str(path))
    UsdGeom.Imageable(st.GetPrimAtPath("/World/Objects/teddy_bear_01")).MakeInvisible()
    UsdGeom.XformCommonAPI(st.GetPrimAtPath("/World/Objects/teddy_bear_02")).SetTranslate(Gf.Vec3d(9.189, 5.223, 0.5))
    st.RemovePrim("/World/Objects/teddy_bear_00")
    problems, _ = check_usd_bears(sc, st)
    text = "\n".join(problems)
    assert "bear 1" in text and "invisible" in text
    assert "bear 2" in text and "bottom" in text
    assert "[1, 2]" in text and "!= scene [0, 1, 2]" in text
