"""MAVLink ground-station link to PX4 (the pilot's side of the demo; no ROS involved).

Behaves like a minimal QGroundControl: sends a GCS heartbeat, decodes telemetry, sends arm/disarm,
takeoff, land, return, hold, flight-mode changes and parameter writes, and streams MANUAL_CONTROL
(virtual joystick: keyboard or gamepad in the browser) - PX4 SITL uses COM_RC_IN_MODE=1, i.e. MAVLink
manual control is its "RC". If the browser stops sending sticks, the link falls back to neutral sticks
(it keeps streaming, so PX4 only sees an RC loss if this GCS process itself dies - like a real RC).

PX4 SITL instance i runs its GCS link on udp 18570+i and sends to udp 14550 (QGroundControl's port) until
a GCS talks to it. Every SITL instance on the machine sends to 14550 with the same MAV_SYS_ID (1), so a GCS
listening on 14550 would mix vehicles (e.g. a headless evaluation PX4 next to the demo). This link
therefore connects to instance 0's own port (`udpout:127.0.0.1:18570`): PX4 adopts the first sender as its
GCS partner and from then on talks only to us. A QGroundControl can still be used instead of this link
(start the demo with --no-gcs and let QGC connect, see docs/DEMO.md).

The link is thread-safe: `run()` polls in its own thread, the web server calls the command methods.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field

from pymavlink import mavutil

from dn_demo import px4_modes

mavlink = mavutil.mavlink

# Indoor safety profile applied with one click (and optionally on connect): PX4 defaults are made
# for outdoor flight (RTL climbs to 60 m, manual speed 10 m/s, take-off to 2.5 m).
INDOOR_PROFILE: dict[str, float] = {
    "MIS_TAKEOFF_ALT": 1.3,
    "RTL_RETURN_ALT": 1.3,
    "RTL_DESCEND_ALT": 1.3,
    "MPC_VEL_MANUAL": 1.5,
    "MPC_XY_VEL_MAX": 2.0,
    "MPC_Z_VEL_MAX_UP": 1.0,
    "MPC_Z_VEL_MAX_DN": 0.7,
    "MPC_TKO_SPEED": 0.8,
    "MPC_LAND_SPEED": 0.5,
    "NAV_MC_ALT_RAD": 0.15,      # take-off counts as done within this of the target (default 0.8 m!)
}

SEVERITY = ["EMERGENCY", "ALERT", "CRITICAL", "ERROR", "WARNING", "NOTICE", "INFO", "DEBUG"]


def _enum_name(enum: str, value: int) -> str:
    e = mavlink.enums.get(enum, {})
    return e[value].name if value in e else str(value)


@dataclass
class Telemetry:
    connected: bool = False
    last_heartbeat: float | None = None
    armed: bool = False
    mode: str = "unknown"
    custom_mode: int = 0
    system_status: str = ""
    landed_state: str = ""
    roll: float = 0.0                 # rad, FRD/NED as PX4 reports it
    pitch: float = 0.0
    heading_deg: float = 0.0          # compass heading (0 = north, CW)
    yaw_enu: float = 0.0              # ENU yaw (CCW from east), the repo convention
    position_enu: list[float] | None = None   # local position (origin = EKF origin = take-off spot)
    velocity_enu: list[float] | None = None
    lat: float | None = None
    lon: float | None = None
    alt_amsl: float | None = None
    alt_rel: float | None = None
    battery_v: float | None = None
    battery_pct: float | None = None
    gps_fix: int | None = None
    satellites: int | None = None
    home_enu: list[float] | None = None
    params: dict[str, float] = field(default_factory=dict)


class GcsLink:
    HEARTBEAT_PERIOD = 1.0
    MANUAL_PERIOD = 0.05          # 20 Hz
    STICK_TIMEOUT = 0.5           # browser sticks older than this -> neutral
    LINK_TIMEOUT = 3.0

    def __init__(self, url: str = "udpout:127.0.0.1:18570", *, conn=None, clock=time.monotonic,
                 source_system: int = 255, source_component: int = 190, auto_profile: dict | None = None):
        """auto_profile: parameters written on every (re)connect. PX4 SITL under Pegasus starts from a
        fresh temp dir each time (no saved parameters), so this emulates parameters stored on a real
        vehicle; every write is logged in the events."""
        self.conn = conn if conn is not None else mavutil.mavlink_connection(
            url, source_system=source_system, source_component=source_component)
        self.clock = clock
        self.tel = Telemetry()
        self.status_text: deque[dict] = deque(maxlen=60)
        self.acks: deque[dict] = deque(maxlen=20)
        self.events: deque[dict] = deque(maxlen=60)   # what the pilot did (audit log for the UI)
        self.sticks_enabled = True
        self._sticks = (0.0, 0.0, 0.5, 0.0)          # x fwd, y right, z thrust 0..1, r yaw (-1..1)
        self._sticks_t = -1e9
        self._last_hb = -1e9
        self._last_manual = -1e9
        self._lock = threading.RLock()
        self.target_system, self.target_component = 1, 1
        self.auto_profile = auto_profile
        self.raw: dict[str, tuple[float, object]] = {}

    # ------------------------------------------------------------------ receive
    def poll(self, max_msgs: int = 500):
        with self._lock:
            for _ in range(max_msgs):
                msg = self.conn.recv_match(blocking=False)
                if msg is None:
                    break
                self.handle(msg)
            now = self.clock()
            if self.tel.last_heartbeat is not None and now - self.tel.last_heartbeat > self.LINK_TIMEOUT:
                if self.tel.connected:
                    self._event(f"link lost (no heartbeat for {self.LINK_TIMEOUT:.0f} s)")
                self.tel.connected = False

    def handle(self, msg):
        t = msg.get_type()
        tel = self.tel
        if t != "BAD_DATA":
            self.raw[t] = (time.time(), msg)          # MAVLink inspector (latest message of each type)
        if t == "HEARTBEAT":
            if msg.type == mavlink.MAV_TYPE_GCS or msg.autopilot != mavlink.MAV_AUTOPILOT_PX4:
                return
            just_connected = not tel.connected
            self.target_system = msg.get_srcSystem()
            self.target_component = msg.get_srcComponent()
            tel.connected = True
            if just_connected:
                self._event(f"connected to PX4 (system {msg.get_srcSystem()})")
                if self.auto_profile:
                    self.apply_profile(self.auto_profile)
            tel.last_heartbeat = self.clock()
            tel.armed = bool(msg.base_mode & px4_modes.MAV_MODE_FLAG_SAFETY_ARMED)
            tel.custom_mode = int(msg.custom_mode)
            tel.mode = px4_modes.mode_name(msg.custom_mode)
            tel.system_status = _enum_name("MAV_STATE", msg.system_status).replace("MAV_STATE_", "")
        elif t == "ATTITUDE":
            tel.roll, tel.pitch = float(msg.roll), float(msg.pitch)
            tel.heading_deg = math.degrees(msg.yaw) % 360.0
            tel.yaw_enu = math.atan2(math.sin(math.pi / 2 - msg.yaw), math.cos(math.pi / 2 - msg.yaw))
        elif t == "LOCAL_POSITION_NED":
            tel.position_enu = [float(msg.y), float(msg.x), float(-msg.z)]
            tel.velocity_enu = [float(msg.vy), float(msg.vx), float(-msg.vz)]
        elif t == "GLOBAL_POSITION_INT":
            tel.lat, tel.lon = msg.lat * 1e-7, msg.lon * 1e-7
            tel.alt_amsl, tel.alt_rel = msg.alt * 1e-3, msg.relative_alt * 1e-3
        elif t == "SYS_STATUS":
            if msg.voltage_battery not in (0, 65535):
                tel.battery_v = msg.voltage_battery * 1e-3
            if msg.battery_remaining >= 0:
                tel.battery_pct = float(msg.battery_remaining)
        elif t == "BATTERY_STATUS":
            if msg.battery_remaining >= 0:
                tel.battery_pct = float(msg.battery_remaining)
        elif t == "EXTENDED_SYS_STATE":
            tel.landed_state = _enum_name("MAV_LANDED_STATE", msg.landed_state).replace("MAV_LANDED_STATE_", "")
        elif t == "GPS_RAW_INT":
            tel.gps_fix, tel.satellites = int(msg.fix_type), int(msg.satellites_visible)
        elif t == "HOME_POSITION":
            tel.home_enu = [float(msg.y), float(msg.x), float(-msg.z)]
        elif t == "STATUSTEXT":
            sev = SEVERITY[msg.severity] if 0 <= msg.severity < len(SEVERITY) else str(msg.severity)
            self.status_text.append({"t": time.time(), "severity": sev, "text": msg.text})
        elif t == "COMMAND_ACK":
            self.acks.append({"t": time.time(), "command": _enum_name("MAV_CMD", msg.command).replace("MAV_CMD_", ""),
                              "result": _enum_name("MAV_RESULT", msg.result).replace("MAV_RESULT_", "")})
        elif t == "PARAM_VALUE":
            tel.params[msg.param_id] = float(msg.param_value)

    # ------------------------------------------------------------------ periodic send
    def tick(self):
        now = self.clock()
        with self._lock:
            if now - self._last_hb >= self.HEARTBEAT_PERIOD:
                self.conn.mav.heartbeat_send(mavlink.MAV_TYPE_GCS, mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)
                self._last_hb = now
            if self.sticks_enabled and self.tel.connected and now - self._last_manual >= self.MANUAL_PERIOD:
                x, y, z, r = self.current_sticks(now)
                self.conn.mav.manual_control_send(self.target_system, int(round(x * 1000)), int(round(y * 1000)),
                                                  int(round(z * 1000)), int(round(r * 1000)), 0)
                self._last_manual = now

    def current_sticks(self, now: float | None = None) -> tuple[float, float, float, float]:
        now = self.clock() if now is None else now
        if now - self._sticks_t > self.STICK_TIMEOUT:
            return 0.0, 0.0, 0.5, 0.0
        return self._sticks

    def set_sticks(self, x: float, y: float, z: float, r: float):
        """x forward, y right, r yaw right in [-1, 1]; z thrust in [0, 1] (0.5 = hold altitude in
        Position/Altitude mode)."""
        def c(v, lo=-1.0, hi=1.0):
            v = float(v)
            return min(hi, max(lo, v)) if math.isfinite(v) else (0.5 if lo == 0.0 else 0.0)
        with self._lock:
            self._sticks = (c(x), c(y), c(z, 0.0, 1.0), c(r))
            self._sticks_t = self.clock()

    def run(self, stop: threading.Event, period: float = 0.01):
        while not stop.is_set():
            try:
                self.poll()
                self.tick()
            except Exception as err:  # keep the GCS alive on malformed packets  # noqa: BLE001
                self._event(f"link error: {err!r}")
            stop.wait(period)

    # ------------------------------------------------------------------ commands
    def command(self, cmd: int, *params: float, note: str = ""):
        p = [float(v) for v in params] + [0.0] * (7 - len(params))
        with self._lock:
            self.conn.mav.command_long_send(self.target_system, self.target_component, cmd, 0, *p)
            self._event(note or _enum_name("MAV_CMD", cmd))

    def arm(self):
        self.command(mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 1, note="arm")

    def disarm(self, force: bool = False):
        self.command(mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 21196 if force else 0,
                     note="force disarm" if force else "disarm")

    def takeoff(self, alt_rel: float | None = None):
        """PX4 Takeoff mode; altitude relative to home (default MIS_TAKEOFF_ALT). Arm first."""
        nan = float("nan")
        alt = nan
        if alt_rel is not None and self.tel.alt_amsl is not None and self.tel.alt_rel is not None:
            alt = self.tel.alt_amsl - self.tel.alt_rel + float(alt_rel)
        self.command(mavlink.MAV_CMD_NAV_TAKEOFF, -1, 0, 0, nan, nan, nan, alt,
                     note=f"takeoff to {alt_rel if alt_rel is not None else 'MIS_TAKEOFF_ALT'} m")

    def touchdown_disarm(self, max_z: float = 0.15, max_speed: float = 0.15) -> bool:
        """Force-disarm, but only when the telemetry shows the vehicle resting on the ground. Workaround for
        the Pegasus X500 in SITL: contact jitter keeps PX4's land detector in LANDING, so PX4 never
        auto-disarms after a landing (docs/DEMO.md, known issues)."""
        p, v = self.tel.position_enu, self.tel.velocity_enu
        if p is None or v is None or p[2] > max_z or math.hypot(*v) > max_speed:
            self._event("touchdown disarm refused: not resting on the ground")
            return False
        self.disarm(force=True)
        return True

    def land(self):
        self.set_mode("Land")

    def rtl(self):
        self.set_mode("Return")

    def hold(self):
        self.set_mode("Hold")

    def set_mode(self, name: str):
        self.command(mavlink.MAV_CMD_DO_SET_MODE, *px4_modes.set_mode_params(name), note=f"mode -> {name}")

    def set_param(self, name: str, value: float):
        with self._lock:
            self.conn.mav.param_set_send(self.target_system, self.target_component, name.encode(), float(value),
                                         mavlink.MAV_PARAM_TYPE_REAL32)
            self._event(f"param {name} = {value}")

    def request_param(self, name: str):
        with self._lock:
            self.conn.mav.param_request_read_send(self.target_system, self.target_component, name.encode(), -1)

    def apply_profile(self, params: dict[str, float] | None = None):
        for k, v in (params or INDOOR_PROFILE).items():
            self.set_param(k, v)

    # ------------------------------------------------------------------ state
    def inspector(self) -> dict:
        """Latest message of every type received (like QGC's MAVLink inspector)."""
        with self._lock:
            items = list(self.raw.items())
        out = {}
        for k, (t, m) in sorted(items):
            d = m.to_dict()
            d.pop("mavpackettype", None)
            out[k] = {"age": round(time.time() - t, 2),
                      **{f: (v.decode(errors="replace") if isinstance(v, bytes | bytearray) else v) for f, v in d.items()}}
        return out

    def _event(self, text: str):
        self.events.append({"t": time.time(), "text": text})

    def snapshot(self) -> dict:
        with self._lock:
            d = asdict(self.tel)
            d["heartbeat_age"] = None if self.tel.last_heartbeat is None else self.clock() - self.tel.last_heartbeat
            x, y, z, r = self.current_sticks()
            d["sticks"] = {"x": x, "y": y, "z": z, "r": r, "enabled": self.sticks_enabled}
            d["status_text"] = list(self.status_text)[-25:]
            d["acks"] = list(self.acks)[-8:]
            d["events"] = list(self.events)[-25:]
            return d
