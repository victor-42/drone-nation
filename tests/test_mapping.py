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


def test_world_model_integrate(small_scene, envelope):
    sc = small_scene
    wm = WorldModel(sc.spec.extent, envelope)
    cam = DepthCamera(DepthCameraConfig(noise=False))
    d = cam.capture(sc, sc.start_position, 0.0)
    info = wm.integrate(d, camera_rotation(0.0, -15.0), [], None)
    assert info["new_known"] > 0


def test_depth_points_type():
    d = DepthPoints(stamp=0.0, origin=np.zeros(3), points=np.zeros((0, 3)), hit=np.zeros(0, dtype=bool))
    assert not d.is_stale(0.05, 0.1)
    assert FlightEnvelope().inflation_radius > FlightEnvelope().robot_radius
