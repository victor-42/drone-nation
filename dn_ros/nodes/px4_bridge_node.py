"""ROS 2 <-> PX4 bridge node (Tier 2/3). DRAFT: not yet run against PX4 SITL.

Subscribes  /fmu/out/vehicle_odometry, /fmu/out/vehicle_status   (px4_msgs, via XRCE-DDS)
            /dn/velocity_setpoint                                  (geometry_msgs/TwistStamped, world ENU;
                                                                    angular.z = yaw rate, NaN yaw convention below)
            /dn/yaw_setpoint                                       (std_msgs/Float64, ENU yaw; optional)
Publishes   /fmu/in/offboard_control_mode, /fmu/in/trajectory_setpoint, /fmu/in/vehicle_command

All logic lives in dn_ros.executive.MissionExecutive (unit-tested); this file only
translates messages and runs the 50 Hz timer. Requires rclpy + px4_msgs (PX4 v1.14 message set).
"""
from __future__ import annotations

import math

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
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import Float64
except ImportError as err:  # pragma: no cover - exercised only on ROS machines
    raise ImportError("dn_ros.nodes.px4_bridge_node needs rclpy and px4_msgs (see docs/SETUP.md)") from err

from dn_core.interfaces import Frame, VelocitySetpoint
from dn_ros.executive import ExecConfig, MissionExecutive
from dn_ros.px4_frames import ned_to_enu, quat_ned_frd_to_enu_flu, trajectory_setpoint_fields

PX4_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)


class PX4BridgeNode(Node):
    def __init__(self):
        super().__init__("dn_px4_bridge")
        self.exec = MissionExecutive(ExecConfig())
        self.position = None
        self.yaw = None
        self.est_stamp = None
        self.armed = False
        self.offboard = False
        self.rc_override = False
        self.sp: VelocitySetpoint | None = None
        self.yaw_sp: float | None = None
        self.create_subscription(VehicleOdometry, "/fmu/out/vehicle_odometry", self._on_odom, PX4_QOS)
        self.create_subscription(VehicleStatus, "/fmu/out/vehicle_status", self._on_status, PX4_QOS)
        self.create_subscription(TwistStamped, "/dn/velocity_setpoint", self._on_sp, 10)
        self.create_subscription(Float64, "/dn/yaw_setpoint", self._on_yaw_sp, 10)
        self.pub_mode = self.create_publisher(OffboardControlMode, "/fmu/in/offboard_control_mode", PX4_QOS)
        self.pub_traj = self.create_publisher(TrajectorySetpoint, "/fmu/in/trajectory_setpoint", PX4_QOS)
        self.pub_cmd = self.create_publisher(VehicleCommand, "/fmu/in/vehicle_command", PX4_QOS)
        self.create_timer(0.02, self._tick)
        self.exec.start(self._now())

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_odom(self, msg):
        self.position = ned_to_enu(np.array(msg.position, dtype=float))
        q = quat_ned_frd_to_enu_flu(np.array(msg.q, dtype=float))
        w, x, y, z = q
        self.yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        self.est_stamp = self._now()

    def _on_status(self, msg):
        self.armed = msg.arming_state == VehicleStatus.ARMING_STATE_ARMED
        self.offboard = msg.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD
        # PX4 >= 1.14 reports RC override via rc_signal_lost / manual mode switches; treat any non-offboard
        # nav state after we were in mission as an override.
        self.rc_override = self.exec.mode.value == "mission" and not self.offboard

    def _on_sp(self, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        v = np.array([msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z])
        self.sp = VelocitySetpoint(stamp=t, velocity=v, frame=Frame.WORLD, yaw=self.yaw_sp,
                                   yaw_rate=float(msg.twist.angular.z))

    def _on_yaw_sp(self, msg):
        self.yaw_sp = None if math.isnan(msg.data) else float(msg.data)

    def _tick(self):
        now = self._now()
        cmd = self.exec.tick(now, est_stamp=self.est_stamp, position=self.position, yaw=self.yaw,
                             armed=self.armed, offboard=self.offboard, rc_override=self.rc_override,
                             autonomy_sp=self.sp)
        ts_us = int(now * 1e6)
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

    def _command(self, command, p1, p2, ts_us):
        msg = VehicleCommand()
        msg.timestamp = ts_us
        msg.command = command
        msg.param1, msg.param2 = float(p1), float(p2)
        msg.target_system, msg.target_component = 1, 1
        msg.source_system, msg.source_component = 1, 1
        msg.from_external = True
        self.pub_cmd.publish(msg)


def main():  # pragma: no cover
    rclpy.init()
    node = PX4BridgeNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":  # pragma: no cover
    main()
