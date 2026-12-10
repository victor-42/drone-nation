"""ROS 2 <-> PX4 bridge node (Tier 2/3): the only node that commands PX4 (uXRCE-DDS, px4_msgs v1.14).

Subscribes  /fmu/out/vehicle_odometry, /fmu/out/vehicle_status   (px4_msgs, via the XRCE-DDS agent)
            /dn/velocity_setpoint      geometry_msgs/TwistStamped, world ENU (PX4 local frame); angular.z = yaw rate
            /dn/yaw_setpoint           std_msgs/Float64, ENU yaw (NaN = use the yaw rate)
            /dn/start                  std_msgs/Bool: explicit operator start (offboard + arm + take-off by us)
            /dn/autonomy/command       std_msgs/String JSON {"op": "engage"|"disengage"|"start"|"land"}
Publishes   /fmu/in/offboard_control_mode, /fmu/in/trajectory_setpoint, /fmu/in/vehicle_command
            /dn/executive/status       std_msgs/String JSON (executive mode, PX4 nav state, events) at 5 Hz

All logic lives in dn_ros.executive.MissionExecutive (unit-tested); this file only translates messages
and runs the 50 Hz timer. Two ways to fly with it:
  * pilot in command (demo default, like a real safety pilot): op "engage" -> the executive streams hold
    setpoints; the pilot switches PX4 to Offboard in the GCS -> autonomy flies; any other mode selected
    by the pilot hands control back at once.
  * autonomous start: op "start" (or /dn/start) -> we request offboard, arm and take off.
"""
from __future__ import annotations

import json
import math
import time

import numpy as np

try:  # ROS is optional for everything except this file
    import rclpy
    from geometry_msgs.msg import TwistStamped
    from px4_msgs.msg import (
        OffboardControlMode,
        TrajectorySetpoint,
        VehicleCommand,
        VehicleOdometry,
        VehicleStatus,
    )
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import Bool, Float64, String
except ImportError as err:  # pragma: no cover - exercised only on ROS machines
    raise ImportError("dn_ros.nodes.px4_bridge_node needs rclpy and px4_msgs (see docs/DEMO.md)") from err

from dn_core.interfaces import Frame, VelocitySetpoint
from dn_ros.executive import ExecConfig, MissionExecutive
from dn_ros.px4_frames import ned_to_enu, quat_ned_frd_to_enu_flu, trajectory_setpoint_fields

PX4_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
PX4_SUB_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE,
                         history=HistoryPolicy.KEEP_LAST, depth=1)

NAV_STATE_NAMES = {getattr(VehicleStatus, k): k[len("NAVIGATION_STATE_"):].lower()
                   for k in dir(VehicleStatus) if k.startswith("NAVIGATION_STATE_") and k != "NAVIGATION_STATE_MAX"}


class PX4BridgeNode(Node):
    def __init__(self):
        super().__init__("dn_px4_bridge")
        self.declare_parameter("engage_on_start", True)
        # timestamp 0 = "PX4 stamps on receipt" (uxrce_dds_client). Needed with a lock-stepped simulator
        # that runs slower than real time: the XRCE time-sync offset then lags the drifting clocks by
        # seconds and PX4 rejects offboard ("Switching to OFFBOARD is currently not available").
        self.declare_parameter("stamp_on_receipt", True)
        self.stamp_on_receipt = bool(self.get_parameter("stamp_on_receipt").value)
        # PX4 SITL instance i > 0 namespaces its XRCE topics (/px4_i/fmu/...); dn_demo.launch --instance
        self.declare_parameter("fmu_prefix", "/fmu")
        fmu = str(self.get_parameter("fmu_prefix").value).rstrip("/")
        self.declare_parameter("target_system", 1)           # MAV_SYS_ID of SITL instance i = i + 1
        self.target_system = int(self.get_parameter("target_system").value)
        self.exec = MissionExecutive(ExecConfig())
        self.position = None
        self.yaw = None
        self.est_stamp = None
        self.armed = False
        self.nav_state = "other"
        self.nav_state_raw = "unknown"
        self.sp: VelocitySetpoint | None = None
        self.yaw_sp: float | None = None
        self.n_odom = 0
        self.create_subscription(VehicleOdometry, f"{fmu}/out/vehicle_odometry", self._on_odom, PX4_SUB_QOS)
        self.create_subscription(VehicleStatus, f"{fmu}/out/vehicle_status", self._on_status, PX4_SUB_QOS)
        self.create_subscription(TwistStamped, "/dn/velocity_setpoint", self._on_sp, 10)
        self.create_subscription(Float64, "/dn/yaw_setpoint", self._on_yaw_sp, 10)
        self.create_subscription(Bool, "/dn/start", self._on_start, 10)
        self.create_subscription(String, "/dn/autonomy/command", self._on_command, 10)
        self.pub_mode = self.create_publisher(OffboardControlMode, f"{fmu}/in/offboard_control_mode", PX4_QOS)
        self.pub_traj = self.create_publisher(TrajectorySetpoint, f"{fmu}/in/trajectory_setpoint", PX4_QOS)
        self.pub_cmd = self.create_publisher(VehicleCommand, f"{fmu}/in/vehicle_command", PX4_QOS)
        self.pub_status = self.create_publisher(String, "/dn/executive/status", 10)
        self.create_timer(0.02, self._tick)
        self.create_timer(0.2, self._publish_status)
        if self.get_parameter("engage_on_start").value:
            self.exec.engage(self._now())   # stream hold setpoints only; the pilot decides about offboard

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_start(self, msg):
        if msg.data:
            self.exec.start(self._now())

    def _on_command(self, msg):
        try:
            op = json.loads(msg.data).get("op")
        except (ValueError, AttributeError):
            return
        now = self._now()
        if op == "engage":
            self.exec.engage(now)
        elif op == "disengage":
            self.exec.disengage(now)
        elif op == "start":
            self.exec.start(now)

    def _on_odom(self, msg):
        if msg.pose_frame != VehicleOdometry.POSE_FRAME_NED:
            return                      # only local NED poses are supported
        p = np.array(msg.position, dtype=float)
        if not np.all(np.isfinite(p)):
            return
        self.position = ned_to_enu(p)
        q = quat_ned_frd_to_enu_flu(np.array(msg.q, dtype=float))
        w, x, y, z = q
        self.yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        self.est_stamp = self._now()
        self.n_odom += 1

    def _on_status(self, msg):
        self.armed = msg.arming_state == VehicleStatus.ARMING_STATE_ARMED
        self.nav_state_raw = NAV_STATE_NAMES.get(msg.nav_state, str(msg.nav_state))
        if msg.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD:
            self.nav_state = "offboard"
        elif msg.nav_state == VehicleStatus.NAVIGATION_STATE_AUTO_LAND:
            self.nav_state = "auto_land"
        else:
            self.nav_state = "other"        # pilot / failsafe mode: the executive hands over

    def _on_sp(self, msg):
        # stamp on receipt with our own clock: a publisher with a skewed clock must not be able to
        # produce setpoints that never go stale
        t = self._now()
        v = np.array([msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z])
        if not np.all(np.isfinite(v)):
            return
        self.sp = VelocitySetpoint(stamp=t, velocity=v, frame=Frame.WORLD, yaw=self.yaw_sp,
                                   yaw_rate=float(msg.twist.angular.z))

    def _on_yaw_sp(self, msg):
        self.yaw_sp = None if math.isnan(msg.data) else float(msg.data)

    def _tick(self):
        now = self._now()
        cmd = self.exec.tick(now, est_stamp=self.est_stamp, position=self.position, yaw=self.yaw,
                             armed=self.armed, nav_state=self.nav_state, autonomy_sp=self.sp)
        ts_us = 0 if self.stamp_on_receipt else int(now * 1e6)
        self.streaming = cmd.stream
        if cmd.stream:
            mode = OffboardControlMode()
            mode.timestamp = ts_us
            mode.position, mode.velocity, mode.acceleration = False, True, False
            mode.attitude, mode.body_rate = False, False
            self.pub_mode.publish(mode)
            f = trajectory_setpoint_fields(cmd.velocity, cmd.yaw, cmd.yaw_rate)
            sp = TrajectorySetpoint()
            sp.timestamp = ts_us
            sp.position, sp.velocity = f["position"], f["velocity"]
            sp.acceleration, sp.jerk = f["acceleration"], f["jerk"]
            sp.yaw, sp.yawspeed = f["yaw"], f["yawspeed"]
            self.pub_traj.publish(sp)
        if cmd.request_offboard:
            self._command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0, ts_us)
        if cmd.request_arm:
            self._command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0, 0.0, ts_us)
        if cmd.request_land:
            self._command(VehicleCommand.VEHICLE_CMD_NAV_LAND, 0.0, 0.0, ts_us)

    def _publish_status(self):
        now = self._now()
        mode = self.exec.mode.value
        if mode != getattr(self, "_last_mode", None):
            self._last_mode, self._mode_since = mode, time.time()
        commanding = mode in ("mission", "takeoff", "hover_failsafe", "landing", "prestream", "arming")
        st = {"mode": mode, "engaged": self.exec.engaged, "nav_state": self.nav_state_raw,
              "armed": self.armed, "streaming": bool(getattr(self, "streaming", False)),
              "estimate_age": None if self.est_stamp is None else round(now - self.est_stamp, 3),
              "setpoint_age": None if self.sp is None else round(now - self.sp.stamp, 3),
              "position": None if self.position is None else [round(float(v), 3) for v in self.position],
              "n_odom": self.n_odom,
              "events": [{"t": t, "text": e} for t, e in self.exec.events[-15:]],
              # GCS interface v1 (additive, docs/GCS_INTERFACE.md)
              "iface": 1, "node": self.get_name(), "stamp": time.time(), "mode_since": self._mode_since,
              "in_control": "autonomy" if commanding and self.nav_state in ("offboard", "auto_land") else "pilot"}
        self.pub_status.publish(String(data=json.dumps(st)))

    def _command(self, command, p1, p2, ts_us):
        msg = VehicleCommand()
        msg.timestamp = ts_us
        msg.command = command
        msg.param1, msg.param2 = float(p1), float(p2)
        msg.target_system, msg.target_component = self.target_system, 1
        msg.source_system, msg.source_component = 1, 1
        msg.from_external = True
        self.pub_cmd.publish(msg)


def main():  # pragma: no cover
    rclpy.init()
    node = PX4BridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":  # pragma: no cover
    main()
