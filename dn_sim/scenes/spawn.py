"""Take-off spot of a generated indoor scene (pure numpy; shared by the Isaac and the SIH demo backends)."""
from __future__ import annotations

import numpy as np


def takeoff_position(scene, radius: float = 0.5) -> np.ndarray:
    """Nearest floor spot to the scene start with nothing (not even low furniture) within `radius`.
    Scene starts are chosen for cruise height and can be above a low box; spawning a vehicle inside a
    collider makes PhysX push it out violently and PX4's EKF rejects the IMU."""
    from scipy.ndimage import distance_transform_edt
    occupied = scene.height > 0.02
    clear = distance_transform_edt(~occupied) * scene.spec.resolution
    ok = clear >= radius
    ij = np.argwhere(ok)
    if len(ij) == 0:
        raise RuntimeError("no free take-off spot in the scene")
    xy = scene.spec.cell_to_world(ij)
    k = int(np.argmin(np.linalg.norm(xy - scene.start_position[:2], axis=1)))
    return xy[k]
