"""Autonomy console client for the web app: a small rclpy node in a background thread that publishes
operator commands on /dn/autonomy/command and caches the autonomy / executive status and the world-model
map. Optional: without rclpy the web app still works as a pure MAVLink GCS (autonomy panel disabled).

This is the ONLY place the web app touches ROS; flight control (arm, modes, sticks) never goes through it.
"""
from __future__ import annotations

import base64
import json
import threading
import time


class AutonomyClient:
    def __init__(self):
        import rclpy
        from nav_msgs.msg import OccupancyGrid
        from rclpy.executors import SingleThreadedExecutor
        from std_msgs.msg import String
        self._rclpy = rclpy
        self._String = String
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("dn_web_console")
        self.pub = self.node.create_publisher(String, "/dn/autonomy/command", 10)
        self.autonomy: dict | None = None
        self.executive: dict | None = None
        self.map: dict | None = None
        self.t_autonomy = self.t_executive = self.t_map = 0.0
        self.map_version = 0
        self.node.create_subscription(String, "/dn/autonomy/status", self._on_autonomy, 10)
        self.node.create_subscription(String, "/dn/executive/status", self._on_executive, 10)
        self.node.create_subscription(OccupancyGrid, "/dn/autonomy/map", self._on_map, 1)
        self.ex = SingleThreadedExecutor()
        self.ex.add_node(self.node)
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()

    def _spin(self):
        try:
            self.ex.spin()
        except Exception:  # noqa: BLE001 - shutdown races
            pass

    def _on_autonomy(self, msg):
        self.autonomy, self.t_autonomy = json.loads(msg.data), time.time()

    def _on_executive(self, msg):
        self.executive, self.t_executive = json.loads(msg.data), time.time()

    def _on_map(self, msg):
        data = bytes((v + 256) % 256 for v in msg.data)
        self.map = {"width": msg.info.width, "height": msg.info.height, "resolution": msg.info.resolution,
                    "origin": [msg.info.origin.position.x, msg.info.origin.position.y],
                    "data": base64.b64encode(data).decode()}
        self.t_map = time.time()
        self.map_version += 1

    def send(self, cmd: dict):
        self.pub.publish(self._String(data=json.dumps(cmd)))

    def snapshot(self) -> dict:
        now = time.time()
        return {"available": True,
                "autonomy": self.autonomy if now - self.t_autonomy < 3 else None,
                "executive": self.executive if now - self.t_executive < 3 else None,
                "map_version": self.map_version}

    def close(self):
        try:
            self.ex.shutdown()
            self.node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
