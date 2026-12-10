"""sim-v2 rendered detector: visible pixel fraction, DetectionModel, look-alike false positives (ADR 0013)."""
from __future__ import annotations

import math

import numpy as np

from dn_core.grid import GridSpec
from dn_core.voxel_world import VoxelWorld
from dn_sim.scenes.flat_v2 import FlatSceneGenerator
from dn_sim.scenes.indoor import Scene, SceneObject
from dn_sim.sensors.depth import camera_rotation
from dn_sim.sensors.detector_v2 import (
    FrameRenderer,
    RenderConfig,
    RenderedDetector,
    RenderedDetectorConfig,
    VisibilityDetectionModel,
)


def _box_scene(occluder: tuple | None, bear_xy=(3.0, 2.0), size=0.3, distractor=False) -> Scene:
    spec = GridSpec((0.0, 0.0), 0.05, (100, 80))
    vw = VoxelWorld.empty(spec, 2.6)
    if occluder is not None:
        vw.add_box(*occluder)
    bear = SceneObject(0, "teddy_bear", np.array([bear_xy[0], bear_xy[1], size / 2]), size, "open_floor", 0)
    sc = Scene(0, "train", spec, vw.projected_height(), 2.6, np.zeros(spec.shape, np.int16), [], [], [], [bear],
               np.array([1.0, 2.0, 1.3]), 0.0, voxels=vw)
    if distractor:
        sc.distractors = [SceneObject(0, "plush_toy", np.array([3.0, 1.4, 0.15]), 0.3, "lookalike", 0)]
    return sc


def _frac(sc, cam=(1.0, 2.0, 1.3), yaw=0.0):
    r = FrameRenderer(sc, RenderConfig())
    rot = camera_rotation(yaw, -15.0)
    out = r.render(np.array([cam]), rot[None])
    return r.visible_fraction(out, np.array([cam]))[0], out


def test_visible_fraction_open_wall_and_half_occluded():
    f_open, out = _frac(_box_scene(None))
    assert f_open[0] > 0.95 and out["unoccluded"][0, 0] >= 4
    f_wall, _ = _frac(_box_scene((2.2, 0.0, 2.4, 4.0, 0.0, 2.6)))
    assert f_wall[0] == 0.0
    # a low board right in front covers the lower part of the bear (bear 0-0.3 m, board up to 0.25 m)
    f_half, _ = _frac(_box_scene((2.78, 1.6, 2.83, 2.4, 0.0, 0.25)))
    assert 0.1 < f_half[0] < 0.95


def test_detection_model_matches_search_v2_formula():
    m = VisibilityDetectionModel()
    assert abs(float(m.p_detect(0.0, 0.0, 1.0)) - 0.95) < 1e-9
    # halves at range_half (relative to near), edge penalty 0.3 at the FOV edge, visibility floor 0.5
    near = float(m.p_detect(0.0, 0.0, 1.0))
    half = float(m.p_detect(3.5, 0.0, 1.0))
    assert abs(half / near - 0.5 / (1 / (1 + math.exp(-7)))) < 1e-6
    assert abs(float(m.p_detect(1.0, 1.0, 1.0)) / float(m.p_detect(1.0, 0.0, 1.0)) - 0.3) < 1e-9
    assert abs(float(m.p_detect(1.0, 0.0, 0.5)) / float(m.p_detect(1.0, 0.0, 1.0)) - 0.75) < 1e-9
    assert float(m.p_detect(1.0, 0.0, 0.05)) == 0.0 and float(m.p_detect(6.0, 0.0, 1.0)) == 0.0
    assert m.fp_rate == 0.02 and m.latency == 0.3


def test_rendered_detector_rates_and_lookalikes():
    rng = np.random.default_rng(0)
    det = RenderedDetector(RenderedDetectorConfig(lookalike_confusion={"plush_toy": 0.5}))
    sc_open = _box_scene(None, distractor=True)
    sc_wall = _box_scene((2.2, 0.0, 2.4, 4.0, 0.0, 2.6))
    n = 60
    tp_open = sum(any(d.source == "rendered" for d in det.detect(sc_open, [1.0, 2.0, 1.3], 0.0, stamp=0.0, rng=rng))
                  for _ in range(n))
    fp_look = sum(any(d.source == "rendered_fp_plush_toy" for d in det.detect(sc_open, [1.0, 2.0, 1.3], 0.0, stamp=0.0,
                                                                              rng=rng)) for _ in range(n))
    tp_wall = sum(any(d.source == "rendered" for d in det.detect(sc_wall, [1.0, 2.0, 1.3], 0.0, stamp=0.0, rng=rng))
                  for _ in range(n))
    # bear 2.3 m away, 15 deg below the optical axis: p_detect ~0.44, minus 5 % frame dropouts
    assert tp_open > 0.25 * n and tp_wall == 0 and fp_look > 0.05 * n
    d = [x for x in det.detect(sc_open, [1.0, 2.0, 1.3], 0.0, stamp=1.0, rng=np.random.default_rng(3))
         if x.source == "rendered"]
    assert not d or (d[0].visible_fraction is not None and d[0].stamp == 1.0)


def test_render_flat_scene_shapes():
    sc = FlatSceneGenerator().generate(3)
    r = FrameRenderer(sc)
    p = sc.start_position
    out = r.render(np.array([p, p]), np.stack([camera_rotation(0.0, -15.0), camera_rotation(1.5, -15.0)]))
    assert out["depth"].shape == (2, 60, 80) and out["inst"].shape == (2, 60, 80)
    assert (out["depth"] < 5.0).mean() > 0.3            # indoors most pixels hit something within 5 m
