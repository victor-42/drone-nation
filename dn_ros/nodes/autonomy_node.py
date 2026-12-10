"""Autonomy node: world model + behaviours + switchable local avoidance layer (dn_demo.autonomy.AutonomyCore).

Subscribes  /fmu/out/vehicle_odometry    px4_msgs/VehicleOdometry (state estimate, PX4 local frame)
            /dn/sensor/depth             sensor_msgs/PointCloud2 (dn_demo.sensing layout, PX4 local ENU frame)
            /dn/sensor/detections        std_msgs/String JSON list of {"class", "confidence", "position"}
                                         (PX4 local frame) - from the sim's dn_ros.nodes.sim_depth_node or a
                                         real detector; fused into the belief map (see AutonomyCore.objects())
            /dn/autonomy/command         std_msgs/String JSON, e.g. {"op": "set_avoidance", "id": "vfh"},
                                         {"op": "set_behaviour", "name": "search"}, {"op": "goto", "x": 2, "y": 1}
Publishes   /dn/velocity_setpoint        geometry_msgs/TwistStamped (world ENU) at 20 Hz -> px4_bridge_node
            /dn/yaw_setpoint             std_msgs/Float64 (ENU yaw, NaN = none)
            /dn/autonomy/status          std_msgs/String JSON at 4 Hz (also lists the available modules)
            /dn/autonomy/map             nav_msgs/OccupancyGrid at 1 Hz (world model, for the UI / rviz)
            /dn/autonomy/coverage        nav_msgs/OccupancyGrid at 0.5 Hz (100 = seen by the camera)
            /dn/autonomy/objects         std_msgs/String JSON at 1 Hz (object belief hypotheses)
            /dn/gcs/pong                 std_msgs/String JSON, reply to {"op": "ping"} (GCS link RTT)
The status/objects/coverage/pong formats are the GCS interface v1 (docs/GCS_INTERFACE.md).

The node never talks to PX4 directly: the bridge's executive decides whether the setpoints are used
(only in OFFBOARD). Run:  python -m dn_ros.nodes.autonomy_node
"""
from __future__ import annotations

import json
import time

import numpy as np

try:
    import rclpy
    from geometry_msgs.msg import TwistStamped
    from nav_msgs.msg import OccupancyGrid
    from px4_msgs.msg import VehicleOdometry
    from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import Float64, String
except ImportError as err:  # pragma: no cover
    raise ImportError("dn_ros.nodes.autonomy_node needs rclpy and px4_msgs (see docs/DEMO.md)") from err

from dn_core.interfaces import Detection, StateEstimate
from dn_demo.autonomy import GCS_IFACE, AutonomyConfig, AutonomyCore
from dn_demo.sensing import unpack_depth_frames
from dn_ros.nodes.px4_bridge_node import PX4_SUB_QOS
from dn_ros.px4_frames import frd_to_flu, ned_to_enu, quat_ned_frd_to_enu_flu


class AutonomyNode(Node):
    def __init__(self):
        super().__init__("dn_autonomy")
        self.declare_parameter("avoidance", "vfh")
        self.declare_parameter("cruise_z", 1.3)
        self.declare_parameter("fmu_prefix", "/fmu")     # PX4 SITL instance i > 0: /px4_i/fmu
        fmu = str(self.get_parameter("fmu_prefix").value).rstrip("/")
        self.core = AutonomyCore(AutonomyConfig(cruise_z=float(self.get_parameter("cruise_z").value)))
        fast, slow = MutuallyExclusiveCallbackGroup(), MutuallyExclusiveCallbackGroup()
        # the global planner gets its own group: a slow plan must not delay the status, ping replies and
        # GCS commands (it did: 5-7 s status gaps at every go-to)
        planning = MutuallyExclusiveCallbackGroup()
        self.create_subscription(VehicleOdometry, f"{fmu}/out/vehicle_odometry", self._on_odom, PX4_SUB_QOS,
                                 callback_group=fast)
        self.create_subscription(PointCloud2, "/dn/sensor/depth", self._on_depth, 5, callback_group=fast)
        self.create_subscription(String, "/dn/sensor/detections", self._on_detections, 5, callback_group=fast)
        self.create_subscription(String, "/dn/autonomy/command", self._on_command, 10, callback_group=slow)
        self.pub_vel = self.create_publisher(TwistStamped, "/dn/velocity_setpoint", 10)
        self.pub_yaw = self.create_publisher(Float64, "/dn/yaw_setpoint", 10)
        self.pub_status = self.create_publisher(String, "/dn/autonomy/status", 10)
        self.pub_map = self.create_publisher(OccupancyGrid, "/dn/autonomy/map", 1)
        # GCS interface v1 (docs/GCS_INTERFACE.md): coverage grid, object hypotheses, ping replies
        self.pub_coverage = self.create_publisher(OccupancyGrid, "/dn/autonomy/coverage", 1)
        self.pub_objects = self.create_publisher(String, "/dn/autonomy/objects", 1)
        self.pub_pong = self.create_publisher(String, "/dn/gcs/pong", 10)
        self.create_timer(0.05, self._step, callback_group=fast)
        self.create_timer(0.5, self._plan, callback_group=planning)
        self.create_timer(0.25, self._status, callback_group=slow)
        self.create_timer(1.0, self._map, callback_group=slow)
        self.create_timer(2.0, self._coverage, callback_group=slow)
        self.create_timer(1.0, self._objects, callback_group=slow)
        self.create_timer(10.0, self._refresh, callback_group=slow)
        self.n_depth = 0
        self.step_ms = 0.0
        self.last_odom = None
        self._refresh()
        av = str(self.get_parameter("avoidance").value)
        if av != "vfh":
            self.core.set_avoidance(av)

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_odom(self, msg):
        if msg.pose_frame != VehicleOdometry.POSE_FRAME_NED:
            return
        p = np.array(msg.position, dtype=float)
        v = np.array(msg.velocity, dtype=float)
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(v))):
            return
        if msg.velocity_frame not in (VehicleOdometry.VELOCITY_FRAME_NED, VehicleOdometry.VELOCITY_FRAME_UNKNOWN):
            return
        w = np.array(msg.angular_velocity, dtype=float)
        st = StateEstimate(stamp=self._now(), position=ned_to_enu(p), velocity=ned_to_enu(v),
                           orientation=quat_ned_frd_to_enu_flu(np.array(msg.q, dtype=float)),
                           angular_velocity=frd_to_flu(np.nan_to_num(w)))
        self.core.on_state(st)
        self.last_odom = st.stamp

    def _on_depth(self, msg):
        self.core.on_depth(unpack_depth_frames(msg.data, self._now()))
        self.n_depth += 1

    def _on_detections(self, msg):
        try:
            items = json.loads(msg.data)
        except ValueError:
            return
        now = self._now()
        dets = [Detection(stamp=now, class_name=str(d["class"]), confidence=float(d["confidence"]),
                          position=np.array(d["position"], dtype=float)) for d in items]
        self.core.on_detections(dets)

    def _on_command(self, msg):
        try:
            cmd = json.loads(msg.data)
        except ValueError:
            return
        if cmd.get("op") in ("engage", "disengage", "start", "land"):
            return                          # executive commands, handled by the bridge
        if cmd.get("op") == "ping":         # GCS round-trip measurement (GCS interface v1)
            self.pub_pong.publish(String(data=json.dumps(
                {"iface": GCS_IFACE, "id": cmd.get("id"), "t": cmd.get("t"), "node": self.get_name()})))
            return
        res = self.core.command(cmd)
        self.get_logger().info(f"command {cmd} -> {res}")

    def _step(self):
        now = self._now()
        if self.last_odom is None or now - self.last_odom > self.core.cfg.max_state_age:
            return                          # no setpoints without a fresh estimate (bridge goes to failsafe)
        t0 = time.perf_counter()
        sp = self.core.step(now)
        self.step_ms = 1000 * (time.perf_counter() - t0)
        if sp is None:
            return
        self.pub_yaw.publish(Float64(data=float("nan") if sp.yaw is None else float(sp.yaw)))
        tw = TwistStamped()
        tw.header.stamp = self.get_clock().now().to_msg()
        tw.header.frame_id = "dn_local"
        tw.twist.linear.x, tw.twist.linear.y, tw.twist.linear.z = (float(x) for x in sp.velocity)
        tw.twist.angular.z = float(sp.yaw_rate)
        self.pub_vel.publish(tw)

    def _plan(self):
        try:
            self.core.plan(self._now())
        except Exception as err:  # noqa: BLE001 - never kill the node on a planning error
            self.get_logger().error(f"plan failed: {err!r}")
            self.core._event(f"plan failed: {err!r}")

    def _status(self):
        st = self.core.status()
        st.update({"n_depth": self.n_depth, "step_ms": round(self.step_ms, 2),
                   "odom_age": None if self.last_odom is None else round(self._now() - self.last_odom, 3),
                   "modules": self.core.modules, "node": self.get_name(), "stamp": time.time()})
        self.pub_status.publish(String(data=json.dumps(st, default=float)))

    def _grid_msg(self, g: dict) -> OccupancyGrid:
        m = OccupancyGrid()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = "dn_local"
        m.info.resolution = float(g["resolution"])
        m.info.width, m.info.height = int(g["shape"][0]), int(g["shape"][1])
        m.info.origin.position.x, m.info.origin.position.y = (float(v) for v in g["origin"])
        m.info.origin.orientation.w = 1.0
        m.data = g["data"].T.reshape(-1).astype(np.int8).tolist()     # row-major, x fastest
        return m

    def _map(self):
        self.pub_map.publish(self._grid_msg(self.core.map_grid()))

    def _coverage(self):
        self.pub_coverage.publish(self._grid_msg(self.core.coverage_grid()))

    def _objects(self):
        self.pub_objects.publish(String(data=json.dumps(
            {"iface": GCS_IFACE, "stamp": time.time(), "frame": "dn_local", "objects": self.core.objects()})))

    def _refresh(self):
        try:
            self.core.refresh_modules()
        except Exception as err:  # noqa: BLE001
            self.get_logger().warning(f"registry scan failed: {err!r}")


def main():  # pragma: no cover
    rclpy.init()
    node = AutonomyNode()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":  # pragma: no cover
    main()
