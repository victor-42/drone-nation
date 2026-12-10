"""Typed contracts shared by every tier (abstract env, Isaac Lab, PX4 SITL, real drone).

Lesson #6 / principle 1: everything a *policy* sees must be obtainable on the
real drone. Privileged data lives only in `Privileged*` types, which are used by
critics, oracles and evaluation, never by an actor.

Every message carries `stamp` (seconds, monotonic sim or wall clock of the
producer) so consumers can check staleness (lesson: typed + timestamped, no
JSON strings).
"""
from __future__ import annotations

import enum
from dataclasses import dataclass, field

import numpy as np


class Frame(str, enum.Enum):
    WORLD = "world"          # ENU-like, z up
    BODY = "body"            # FLU
    HEADING = "heading"      # world rotated by current yaw only (gravity-aligned body)


@dataclass
class Stamped:
    stamp: float

    def age(self, now: float) -> float:
        return now - self.stamp

    def is_stale(self, now: float, max_age: float, max_future: float = 0.05) -> bool:
        """Too old, or stamped in the future (clock skew / wrong clock): both are unusable."""
        age = self.age(now)
        return age > max_age or age < -max_future


@dataclass
class StateEstimate(Stamped):
    """What the estimator (sim: GT + noise, real: EKF2/VIO) reports."""
    position: np.ndarray                   # (3,) world
    velocity: np.ndarray                   # (3,) world
    orientation: np.ndarray                # (4,) quaternion wxyz, body->world
    angular_velocity: np.ndarray           # (3,) body
    position_cov: np.ndarray | None = None  # (3,3) optional

    @property
    def yaw(self) -> float:
        w, x, y, z = self.orientation
        return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


@dataclass
class VelocitySetpoint(Stamped):
    """The control boundary to the flight controller (PX4 TrajectorySetpoint).

    Exactly one of `yaw` / `yaw_rate` is used: if `yaw` is not None it wins
    (PX4 semantics: a finite yaw overrides yawspeed).
    """
    velocity: np.ndarray                    # (3,)
    frame: Frame = Frame.WORLD
    yaw: float | None = None
    yaw_rate: float = 0.0

    def __post_init__(self):
        self.velocity = np.asarray(self.velocity, dtype=float).reshape(3)
        if self.frame not in (Frame.WORLD, Frame.HEADING):
            raise ValueError("VelocitySetpoint must be WORLD or HEADING frame (PX4 has no FLU-body velocity setpoint)")


@dataclass
class CameraIntrinsics:
    width: int
    height: int
    hfov_deg: float
    vfov_deg: float
    min_range: float
    max_range: float


@dataclass
class CameraMount:
    """Camera pose in the body frame. pitch < 0 looks down."""
    offset: np.ndarray = field(default_factory=lambda: np.zeros(3))
    pitch_deg: float = 0.0


@dataclass
class RangeMap(Stamped):
    """Depth reduced to azimuth x elevation bins (min range per bin), heading frame.

    This is the policy-facing depth representation (NavRL / HUST style). It is
    produced from a real depth image the same way it is produced from sim
    ray-casts, so the policy never sees simulator-specific data.
    `ranges` uses `max_range` for "nothing seen"; `valid` marks bins that got
    at least one valid pixel this frame.
    """
    ranges: np.ndarray            # (n_el, n_az) metres
    valid: np.ndarray             # (n_el, n_az) bool
    az_edges: np.ndarray          # (n_az+1,) radians, heading frame, 0 = forward
    el_edges: np.ndarray          # (n_el+1,) radians, 0 = horizontal
    max_range: float


@dataclass
class DepthPoints(Stamped):
    """A cloud of valid depth returns in the world frame plus the ray origin.

    Used by mapping. `hit` is False for rays that reached max range without a
    return (they still carry free-space information up to max_range).
    Multizone range sensors (dn_core.sensor_rig) also fill `sensor` (rig sensor name), `rotation`
    (sensor -> world at capture time) and `zone` (zone index of every point): with these the local
    obstacle memory clears exactly what each zone saw through (ADR 0010).
    """
    origin: np.ndarray            # (3,)
    points: np.ndarray            # (N,3) world
    hit: np.ndarray               # (N,) bool
    sensor: str | None = None
    rotation: np.ndarray | None = None   # (3,3) sensor -> world
    zone: np.ndarray | None = None       # (N,) int


@dataclass
class Detection(Stamped):
    """One object detection, identical for noisy-GT, YOLO-in-sim and YOLO-on-real."""
    class_name: str
    confidence: float
    bbox_xyxy: np.ndarray | None = None      # (4,) pixels, optional
    bearing: np.ndarray | None = None        # (2,) azimuth, elevation in camera frame (rad)
    position: np.ndarray | None = None       # (3,) world estimate (box centre + median depth)
    position_cov: np.ndarray | None = None   # (3,3)
    source: str = "unknown"
    visible_fraction: float | None = None    # sim-v2: rendered share of the object not occluded (ADR 0012/0013)


@dataclass
class Goal(Stamped):
    """Planner -> local layer. Translation target and an independent look-at."""
    position: np.ndarray                     # (3,) world
    look_at: np.ndarray | None = None        # (3,) world point the camera should face
    yaw: float | None = None                 # used if look_at is None
    scan_on_arrival: bool = False            # rotate 360 deg once arrived
    kind: str = "explore"                    # explore | verify | approach | fallback
    candidate_id: int = -1


@dataclass
class ObjectHypothesis:
    """Belief-map entry for one possible object instance."""
    id: int
    class_name: str
    position: np.ndarray
    log_odds: float
    n_detections: int = 0
    closest_view: float = float("inf")       # closest distance it was detected from
    confirmed: bool = False
    weight: float = 0.0                      # accumulated fusion weight of the position estimate
    n_close: int = 0                         # detections from within the confirmation range

    @property
    def confidence(self) -> float:
        return float(1.0 / (1.0 + np.exp(-self.log_odds)))
