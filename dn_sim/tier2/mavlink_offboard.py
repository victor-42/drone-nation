"""Minimal MAVLink client for PX4 SITL (offboard velocity setpoints, arm, mode). pymavlink only.

PX4 SITL instance i: offboard/API link sends to udp 14540+i (we listen with udpin), GCS link to 14550.
Times are the caller's (simulation) time; PX4 SITL is lock-stepped to the simulator.
"""
from __future__ import annotations

import math

from pymavlink import mavutil


class Offboard:
    """Minimal MAVLink offboard client (PX4 SITL instance 0 sends to udp 14540)."""

    TYPE_MASK_VEL_YAW = 0b0000_1001_1100_0111   # use vx vy vz + yaw (ignore pos, acc, yaw_rate)

    def __init__(self, url: str = "udpin:0.0.0.0:14540", source_system: int = 255, target_system: int = 1):
        """target_system: PX4's MAV_SYS_ID; PX4 SITL instance i uses i + 1."""
        self.m = mavutil.mavlink_connection(url, source_system=source_system)
        self.target_system = target_system
        self.heartbeat = False
        self.armed = False
        self.offboard = False
        self.last_ack = None
        self.status_text: list[str] = []

    def poll(self):
        while True:
            msg = self.m.recv_match(blocking=False)
            if msg is None:
                return
            t = msg.get_type()
            if t == "HEARTBEAT" and msg.get_srcSystem() == self.target_system and msg.get_srcComponent() == 1:
                if not self.heartbeat:
                    self.m.target_system, self.m.target_component = self.target_system, 1
                self.heartbeat = True
                self.armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
                self.offboard = ((msg.custom_mode >> 16) & 0xFF) == 6       # PX4 main mode OFFBOARD
            elif t == "COMMAND_ACK":
                self.last_ack = (msg.command, msg.result)
            elif t == "STATUSTEXT":
                self.status_text.append(msg.text)

    def send_velocity(self, sim_t: float, v_enu, yaw_enu: float):
        vn, ve, vd = v_enu[1], v_enu[0], -v_enu[2]                  # ENU -> NED
        yaw_ned = math.atan2(math.sin(math.pi / 2 - yaw_enu), math.cos(math.pi / 2 - yaw_enu))
        self.m.mav.set_position_target_local_ned_send(
            int(sim_t * 1000) & 0xFFFFFFFF, self.target_system, 1, mavutil.mavlink.MAV_FRAME_LOCAL_NED,
            self.TYPE_MASK_VEL_YAW,
            0, 0, 0, vn, ve, vd, 0, 0, 0, yaw_ned, 0)

    def command(self, cmd, *params):
        p = list(params) + [0] * (7 - len(params))
        self.m.mav.command_long_send(self.target_system, 1, cmd, 0, *p)

    def set_offboard(self):
        self.command(mavutil.mavlink.MAV_CMD_DO_SET_MODE, mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, 6)

    def arm(self):
        self.command(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 1)

    def send_position(self, sim_t: float, p_enu, yaw_enu: float):
        """Position setpoint (ENU metres, yaw ENU rad) - e.g. for a GCS 'go to'."""
        mask = 0b0000_1001_1111_1000                 # use x y z + yaw
        yaw_ned = math.atan2(math.sin(math.pi / 2 - yaw_enu), math.cos(math.pi / 2 - yaw_enu))
        self.m.mav.set_position_target_local_ned_send(
            int(sim_t * 1000) & 0xFFFFFFFF, self.target_system, 1, mavutil.mavlink.MAV_FRAME_LOCAL_NED, mask,
            p_enu[1], p_enu[0], -p_enu[2], 0, 0, 0, 0, 0, 0, yaw_ned, 0)

    def disarm(self, force: bool = False):
        self.command(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 21196 if force else 0)

    def land(self):
        self.command(mavutil.mavlink.MAV_CMD_NAV_LAND)
