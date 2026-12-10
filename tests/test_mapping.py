import math

import numpy as np

from dn_core.grid import GridSpec
from dn_core.interfaces import DepthPoints, Detection
from dn_core.mapping.belief import BeliefConfig, ObjectBeliefMap
from dn_core.mapping.coverage import CoverageMap
from dn_core.mapping.occupancy import SlabOccupancyMap
from dn_core.mapping.world_model import WorldModel
from dn_core.planning.envelope import FlightEnvelope
from dn_sim.sensors.depth import DepthCamera, DepthCameraConfig, camera_rotation
from dn_sim.sensors.detector import DetectorConfig, NoisyGTDetector


def test_occupancy_marks_wall_and_free_space(small_scene, envelope):
    sc = small_scene
    occ = SlabOccupancyMap(GridSpec.from_bounds(*sc.spec.extent, 0.1), envelope)
    cam = DepthCamera(DepthCameraConfig(n_az=48, n_el=18, noise=False))
    for yaw in np.linspace(-math.pi, math.pi, 12, endpoint=False):
        occ.update(cam.capture(sc, sc.start_position, yaw))
    truth = sc.height > envelope.obstacle_z
    from dn_core.grid import max_pool
    truth_c = max_pool(truth.astype(np.uint8), 2).astype(bool)
    occm, freem = occ.occupied_mask(), occ.known_free_mask()
    assert occm.sum() > 20 and freem.sum() > 100
    # free cells are (almost) never true obstacles; occupied cells are near true obstacles
    assert (freem & truth_c).sum() / freem.sum() < 0.02
    from scipy import ndimage
    near = ndimage.binary_dilation(truth_c, iterations=2)
    assert (occm & ~near).sum() / occm.sum() < 0.05


def test_frontiers_and_traversable(small_scene, envelope):
    sc = small_scene
    occ = SlabOccupancyMap(GridSpec.from_bounds(*sc.spec.extent, 0.1), envelope)
    cam = DepthCamera(DepthCameraConfig(noise=False))
    occ.mark_free_disk(sc.start_position[:2], 0.6)
    occ.update(cam.capture(sc, sc.start_position, sc.start_yaw))
    assert occ.frontier_mask().any()
    assert len(occ.frontier_clusters(3, 2.0)) >= 1
    trav = occ.traversable()
    assert trav[tuple(occ.spec.world_to_cell(sc.start_position[:2]))]
    assert not (trav & ~occ.known_free_mask()).any()


def test_coverage_counts_only_rgb_frustum(small_scene):
    sc = small_scene
    cov = CoverageMap(GridSpec.from_bounds(*sc.spec.extent, 0.2))
    cam = DepthCamera(DepthCameraConfig(n_az=48, n_el=18, hfov_deg=87, noise=False))
    d = cam.capture(sc, sc.start_position, 0.0)
    n = cov.update(d, camera_rotation(0.0, -15.0))
    assert n > 0
    ij = np.argwhere(cov.seen)
    xy = cov.spec.cell_to_world(ij)
    rel = xy - sc.start_position[:2]
    ang = np.degrees(np.abs(np.arctan2(rel[:, 1], rel[:, 0])))
    dist = np.linalg.norm(rel, axis=1)
    ok = (ang <= 69 / 2 + 12) | (dist < 0.6)
    assert ok.mean() > 0.95


def _det(pos, conf=0.9, t=0.0):
    return Detection(stamp=t, class_name="teddy_bear", confidence=conf, position=np.asarray(pos, dtype=float))


def test_belief_confirms_close_repeated_detections():
    b = ObjectBeliefMap(BeliefConfig())
    cam = np.array([0.0, 0.0, 1.3])
    R = camera_rotation(0.0, -15.0)
    confirmed = []
    for k in range(6):
        confirmed += b.update([_det([2.0, 0.05 * (k % 2), 0.3])], cam, R)
    assert len(confirmed) == 1 and len(b.hypotheses) == 1
    h = next(iter(b.hypotheses.values()))
    assert h.confirmed and abs(h.position[0] - 2.0) < 0.1


def test_belief_far_detections_do_not_confirm_and_misses_prune():
    b = ObjectBeliefMap(BeliefConfig())
    R = camera_rotation(0.0, -15.0)
    far_cam = np.array([-2.0, 0.0, 1.3])
    for _ in range(8):
        assert b.update([_det([2.0, 0.0, 0.3])], far_cam, R) == []        # 4.4 m away: never confirmed
    b2 = ObjectBeliefMap(BeliefConfig())
    cam = np.array([0.5, 0.0, 1.3])
    b2.update([_det([2.0, 0.0, 0.3], conf=0.3)], cam, R)                 # one weak false positive
    for _ in range(30):
        b2.update([], cam, R)                                             # observable misses
    assert len(b2.hypotheses) == 0


def test_noisy_gt_detector_respects_occlusion_and_fov(small_scene):
    sc = small_scene
    det = NoisyGTDetector(DetectorConfig(fp_rate=0.0))
    rng = np.random.default_rng(0)
    obj = sc.objects[0]
    # a camera far away behind the drone direction sees nothing
    yaw_away = math.atan2(sc.start_position[1] - obj.position[1], sc.start_position[0] - obj.position[0])
    for _ in range(20):
        ds = det.detect(sc, sc.start_position, yaw_away, stamp=0.0, rng=rng)
        assert all(np.linalg.norm(d.position - obj.position) > 0.5 for d in ds) or len(ds) == 0
    p = det.detection_probability(np.array([0.5, 3.5, 6.0]), np.array([0.0, 0.0, 0.0]))
    assert p[0] > p[1] > p[2]


def _flat_scene(obj_pos, start_position=(0.0, 0.0, 1.3), size=0.3):
    """Minimal flat, obstacle-free scene with one object - isolates the cone/range geometry of
    `NoisyGTDetector.visible()` from a real scene's furniture/wall occlusion."""
    from dn_core.grid import GridSpec
    from dn_sim.scenes.indoor import Scene, SceneObject
    spec = GridSpec((-10.0, -10.0), 0.1, (200, 200))
    obj = SceneObject(id=0, class_name="teddy_bear", position=np.asarray(obj_pos, dtype=float), size=size,
                      placement="open_floor", room=0)
    return Scene(seed=0, split="train", spec=spec, height=np.zeros(spec.shape, dtype=np.float32), ceiling=3.0,
                room_id=np.zeros(spec.shape, dtype=np.int16), rooms=[], doors=[], boxes=[], objects=[obj],
                start_position=np.asarray(start_position, dtype=float), start_yaw=0.0)


def test_visible_is_deterministic_cone_and_occlusion_only():
    """`visible()` backs the "did the drone actually register this bear" check (GCS + sim_depth_node):
    no RNG, no position noise, no false positives - just in cone/range and enough of the object seen."""
    sc = _flat_scene([3.0, 0.0, 0.3])
    det = NoisyGTDetector(DetectorConfig())
    obj = sc.objects[0]
    dist = round(float(np.linalg.norm(obj.position - sc.start_position)), 3)
    vis = det.visible(sc, sc.start_position, 0.0)          # facing straight at it
    assert len(vis) == len(sc.objects)
    assert vis[0] == {"index": 0, "object_id": obj.id, "class_name": "teddy_bear", "visible": True,
                      "visible_fraction": 1.0, "dist": dist}
    assert det.visible(sc, sc.start_position, 0.0) == vis   # same call twice -> identical (no RNG)
    # facing away: out of the cone, not visible, but distance is unchanged
    away = det.visible(sc, sc.start_position, math.pi)
    assert away[0]["visible"] is False and away[0]["visible_fraction"] == 0.0
    assert away[0]["dist"] == dist
    # too far: out of range even on-axis
    far = _flat_scene([10.0, 0.0, 0.3])
    assert det.visible(far, far.start_position, 0.0)[0]["visible"] is False
    # a wall between the camera and the object occludes it although it is on-axis and in range
    occluded = _flat_scene([3.0, 0.0, 0.3])
    occluded.height[:, :] = 0.0
    ij = occluded.spec.world_to_cell(np.array([[1.5, 0.0]]))[0]
    occluded.height[ij[0] - 2:ij[0] + 2, :] = 2.0           # a wall slab across x=1.5, taller than the camera
    v = det.visible(occluded, occluded.start_position, 0.0)[0]
    assert v["visible"] is False and v["visible_fraction"] < 1.0


def test_world_model_integrate(small_scene, envelope):
    sc = small_scene
    wm = WorldModel.around(sc.start_position[:2], 20.0, envelope)
    cam = DepthCamera(DepthCameraConfig(noise=False))
    d = cam.capture(sc, sc.start_position, 0.0)
    info = wm.integrate(d, camera_rotation(0.0, -15.0), [], None)
    assert info["new_known"] > 0


def test_depth_points_type():
    d = DepthPoints(stamp=0.0, origin=np.zeros(3), points=np.zeros((0, 3)), hit=np.zeros(0, dtype=bool))
    assert not d.is_stale(0.05, 0.1)
    assert FlightEnvelope().inflation_radius > FlightEnvelope().robot_radius


def test_occupancy_keeps_mid_height_furniture(envelope):
    """A 1.25 m cabinet is below the camera but above obstacle_z: rays passing over it must not erase it."""
    from dn_sim.scenes.indoor import Scene
    spec = GridSpec.from_bounds(0, 0, 6, 6, 0.05)
    h = np.zeros(spec.shape, dtype=np.float32)
    h[:2, :] = h[-2:, :] = h[:, :2] = h[:, -2:] = 2.8
    h[56:64, 56:64] = 1.25                                   # cabinet around (3, 3)
    sc = Scene(0, "train", spec, h, 2.8, np.zeros(spec.shape, np.int16), [], [], [], [],
               np.array([1.0, 1.0, 1.3]), 0.0)
    occ = SlabOccupancyMap(GridSpec.from_bounds(0, 0, 6, 6, 0.1), envelope)
    cam = DepthCamera(DepthCameraConfig(n_az=48, n_el=18, noise=False))
    for ang in np.linspace(0, 2 * math.pi, 16, endpoint=False):     # circle around the cabinet
        pos = np.array([3 + 1.8 * math.cos(ang), 3 + 1.8 * math.sin(ang), 1.3])
        occ.update(cam.capture(sc, pos, ang + math.pi))
    edge = occ.spec.world_to_cell(np.array([[2.85, 3.0], [3.15, 3.0], [3.0, 2.85], [3.0, 3.15]]))
    assert occ.occupied_mask()[edge[:, 0], edge[:, 1]].all()          # its sides are seen and kept
    inside = occ.spec.world_to_cell(np.array([[2.9, 2.9], [3.0, 3.0], [3.1, 3.1]]))
    assert not occ.known_free_mask()[inside[:, 0], inside[:, 1]].any()  # never cleared by rays above it
    assert not occ.traversable()[inside[:, 0], inside[:, 1]].any()
