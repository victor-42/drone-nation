import math

import numpy as np

from dn_core.sensor_rig import SensorRigConfig, aos7_rig, rig_rays


def test_aos7_rig_rays_point_where_mounted():
    rig = SensorRigConfig()
    sel = rig.selected()
    rr = rig_rays(sel)
    assert len(rr["dirs"]) == 16 * 12 + 3 * 64
    assert np.allclose(np.linalg.norm(rr["dirs"], axis=1), 1.0)
    for i, s in enumerate(sel):
        m = rr["sensor"] == i
        mean = rr["dirs"][m].mean(0)
        yaw = math.degrees(math.atan2(mean[1], mean[0]))
        assert abs(((yaw - s.yaw_deg + 180) % 360) - 180) < 1.0, (s.name, yaw)
    up = rig_rays([s for s in aos7_rig() if s.name == "up_tfluna"])["dirs"][0]
    down = rig_rays([s for s in aos7_rig() if s.name == "down_mtf01"])["dirs"][0]
    assert up[2] > 0.999 and down[2] < -0.999


def test_rig_covers_all_sides():
    rr = rig_rays(SensorRigConfig().selected())
    yaws = np.degrees(np.arctan2(rr["dirs"][:, 1], rr["dirs"][:, 0]))
    for target in (0, 90, -90, 180):
        assert np.min(np.abs(((yaws - target + 180) % 360) - 180)) < 5
