"""Simulated range-sensor + detector node (simulator side, NOT part of the deployable autonomy).

Receives the vehicle's ground-truth pose from the Isaac simulator (UDP JSON, dn_demo.session.GT_PORTS[0]),
ray-casts the Tier-1 sensor-rig model (AOS 7: front ToF + 3x VL53L5CX, ADR 0010) in the current scene
(regenerated from the session's seed/split) and publishes one rig frame in the PX4 local frame on
/dn/sensor/depth (sensor_msgs/PointCloud2, per-sensor layout in dn_demo.sensing) at 20 Hz. On hardware the
ToF / VL53L5CX drivers (zone returns) replace this node.

Also runs the front RGB camera's detector against the same true scene (NoisyGTDetector.visible: in the
camera's cone/range and not obstructed - the same geometry the GCS's ground-truth "should have seen" layer
uses) and publishes any bear in view on /dn/sensor/detections (std_msgs/String JSON list of
{"class", "confidence", "position"}, PX4 local frame) at 5 Hz. The deployable autonomy (dn_ros.nodes.
autonomy_node) only ever sees these messages, never the true scene - same as it would see a real YOLO
backend's output. On hardware a real detector replaces this half of the node too.

    python -m dn_ros.nodes.sim_depth_node
"""
from __future__ import annotations

import json
import socket
import time

import numpy as np

try:
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import PointCloud2, PointField
    from std_msgs.msg import String
except ImportError as err:  # pragma: no cover
    raise ImportError("dn_ros.nodes.sim_depth_node needs rclpy") from err

from dn_demo.autonomy import body_rotation
from dn_demo.sensing import (
    FIELDS,
    POINT_STEP,
    local_frame_offset,
    pack_depth,
    shift_depth,
    tier1_range_rig,
)
from dn_demo.session import GT_PORTS, read_session
from dn_ros.px4_frames import ned_to_enu
from dn_sim.scenes.indoor import IndoorSceneGenerator
from dn_sim.sensors.detector import DetectorConfig, NoisyGTDetector


class SimDepthNode(Node):
    def __init__(self):
        super().__init__("dn_sim_depth")
        self.declare_parameter("rate_hz", 20.0)
        # place the cloud with the vehicle's own position estimate (like a real body-mounted camera), see
        # dn_demo.sensing.local_frame_offset; false = scene minus spawn (true pose, ignores estimator errors)
        self.declare_parameter("estimate_frame", True)
        self.declare_parameter("fmu_prefix", "/fmu")     # PX4 SITL instance i > 0: /px4_i/fmu
        self.est = None                                  # (monotonic time, ENU position)
        if bool(self.get_parameter("estimate_frame").value):
            from px4_msgs.msg import VehicleOdometry

            from dn_ros.nodes.px4_bridge_node import PX4_SUB_QOS
            fmu = str(self.get_parameter("fmu_prefix").value).rstrip("/")
            self.create_subscription(VehicleOdometry, f"{fmu}/out/vehicle_odometry", self._on_odom, PX4_SUB_QOS)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", GT_PORTS[0]))
        self.sock.setblocking(False)
        self.rig = tier1_range_rig()
        self.rng = np.random.default_rng(0)
        self.det = NoisyGTDetector(DetectorConfig())
        self.session = None
        self.scene = None
        self.offset = None
        self.gt = None
        self.n_pub = 0
        self.n_det = 0
        self.pub = self.create_publisher(PointCloud2, "/dn/sensor/depth", 5)
        self.pub_det = self.create_publisher(String, "/dn/sensor/detections", 5)
        self.create_timer(1.0 / float(self.get_parameter("rate_hz").value), self._tick)
        self.create_timer(0.2, self._tick_detect)        # 5 Hz: a modern detector's rate, not 20 Hz depth
        self.create_timer(1.0, self._check_session)
        self.create_timer(10.0, lambda: self.get_logger().info(
            f"session={self.session} published={self.n_pub} detections={self.n_det} gt={'yes' if self.gt else 'no'}"))

    def _check_session(self):
        info = read_session()
        if not info or not info.get("ready") or info.get("session") == self.session:
            return
        self.scene = IndoorSceneGenerator().generate(int(info["seed"]), info.get("split"))
        self.offset = np.asarray(info["spawn"], dtype=float)
        self.session = info["session"]
        self.get_logger().info(f"scene seed={info['seed']} split={info.get('split')} origin={self.offset.tolist()}")

    def _on_odom(self, msg):
        p = np.array(msg.position, dtype=float)
        if np.all(np.isfinite(p)):
            self.est = (time.monotonic(), ned_to_enu(p))

    def _drain(self):
        while True:
            try:
                data = self.sock.recv(4096)
            except BlockingIOError:
                return
            try:
                self.gt = json.loads(data)
            except ValueError:
                pass

    def _tick(self):
        self._drain()
        if self.scene is None or self.gt is None or self.gt.get("s") != self.session:
            return
        p = np.asarray(self.gt["p"], dtype=float)
        rot = body_rotation(self.gt["q"])
        yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
        now = self.get_clock().now()
        frames = self.rig.capture(self.scene, p, yaw, stamp=now.nanoseconds * 1e-9, rng=self.rng, body_rot=rot)
        est = self.est[1] if self.est is not None and time.monotonic() - self.est[0] < 0.3 else None
        frames = shift_depth(frames, local_frame_offset(self.offset, p, est))
        n_pts = sum(len(f.points) for f in frames)
        msg = PointCloud2()
        msg.header.stamp = now.to_msg()
        msg.header.frame_id = "dn_local"
        msg.height, msg.width = 1, n_pts
        msg.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                      for i, n in enumerate(FIELDS)]
        msg.is_bigendian, msg.point_step = False, POINT_STEP
        msg.row_step = POINT_STEP * n_pts
        msg.data = pack_depth(frames)
        msg.is_dense = True
        self.pub.publish(msg)
        self.n_pub += 1

    def _tick_detect(self):
        self._drain()
        if self.scene is None or self.gt is None or self.gt.get("s") != self.session:
            return
        p = np.asarray(self.gt["p"], dtype=float)
        rot = body_rotation(self.gt["q"])
        yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
        items = []
        for v in self.det.visible(self.scene, p, yaw, body_rot=rot):
            if not v["visible"]:
                continue
            obj = self.scene.objects[v["index"]]
            # true position (no sensor noise modelled here - see dn_sim.sensors.detector.NoisyGTDetector.
            # visible), in the PX4 local frame (scene minus spawn, like the GCS's own ground-truth layer)
            local_pos = (obj.position - self.offset).tolist()
            items.append({"class": obj.class_name, "confidence": 0.9, "position": local_pos})
        if items:
            self.pub_det.publish(String(data=json.dumps(items)))
            self.n_det += len(items)


def main():  # pragma: no cover
    rclpy.init()
    node = SimDepthNode()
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
