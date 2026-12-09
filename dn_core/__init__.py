"""dn_core: pure-Python, simulator-agnostic core of DroneNation v1.

Nothing in here may import Isaac, ROS or torch. Everything here has to run
unchanged in the abstract env, in Isaac Lab (Tier 1), in Isaac Sim + Pegasus +
PX4 SITL (Tier 2) and on the companion computer of a real drone (Tier 3).

Frame conventions (see docs/adr/0002-frames.md):
  * world frame: ENU-like, z up, metres, origin = scene origin
  * body frame:  FLU (x forward, y left, z up)
  * yaw:         rotation about +z, 0 = +x, counter-clockwise positive, radians
PX4 uses NED / FRD; conversion happens only at the boundary (dn_ros.px4_frames).
"""

__version__ = "0.1.0"
