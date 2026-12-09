"""Offboard mission executive: a pure-Python state machine (no ROS imports, unit-testable).

It sits between the autonomy stack and PX4 and owns everything safety-related
that must not depend on learning (principle 6):
  * PX4 offboard handshake: stream setpoints >= `prestream_s` before requesting
    offboard, keep streaming >= 2 Hz (PX4 drops out of offboard otherwise);
  * staleness checks on the state estimate and on the autonomy setpoint;
  * geofence (box) on velocity commands;
  * failsafe: hover on stale autonomy input, land on stale estimate or after a
    hover timeout, hand-over on RC override.

The ROS 2 node (dn_ros.nodes.px4_bridge_node) only translates messages in and out.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass, field

import numpy as np


class Mode(str, enum.Enum):
    IDLE = "idle"
    PRESTREAM = "prestream"
    ARMING = "arming"
    TAKEOFF = "takeoff"
    MISSION = "mission"
    HOVER_FAILSAFE = "hover_failsafe"
    LANDING = "landing"
    MANUAL = "manual"          # RC override: we stop commanding
    DONE = "done"
    STANDBY = "standby"        # engaged by the operator: stream hold setpoints so the PILOT can switch
                               # PX4 into offboard; nothing is commanded until PX4 is in offboard


@dataclass
class ExecConfig:
    prestream_s: float = 1.0
    takeoff_z: float = 1.3
    takeoff_speed: float = 0.5
    max_estimate_age: float = 0.2
    max_setpoint_age: float = 0.5
    hover_timeout: float = 5.0
    geofence_min: tuple[float, float, float] = (-50.0, -50.0, 0.3)
    geofence_max: tuple[float, float, float] = (50.0, 50.0, 2.5)
    geofence_margin: float = 0.5
    land_speed: float = 0.4
    request_period: float = 0.5       # re-send mode/arm/land requests at most this often
    request_timeout: float = 5.0      # give up if offboard / arming is not granted within this time
    takeoff_timeout: float = 15.0
    airborne_z: float = 0.3           # STANDBY: above this height an offboard switch goes straight to MISSION


@dataclass
class Command:
    """What the bridge should send to PX4 this tick."""
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))   # world ENU
    yaw: float | None = None
    yaw_rate: float = 0.0
    request_offboard: bool = False
    request_arm: bool = False
    request_land: bool = False
    stream: bool = True


class MissionExecutive:
    """Call `start(now)` only on an explicit operator command; `tick` at >= 20 Hz.

    nav_state: "offboard" (PX4 in offboard), "auto_land" (PX4 landing on our request) or "other"
    (anything else, e.g. the pilot switched to position/manual mode = hand-over).
    """

    def __init__(self, cfg: ExecConfig | None = None):
        self.cfg = cfg or ExecConfig()
        self.mode = Mode.IDLE
        self.mode_since = 0.0
        self.events: list[tuple[float, str]] = []
        self._hold_yaw: float | None = None
        self._last_request = -1e9
        self.engaged = False          # operator engaged pilot-in-command operation (see engage())

    def _set(self, mode: Mode, now: float, why: str):
        if mode != self.mode:
            self.events.append((now, f"{self.mode.value} -> {mode.value}: {why}"))
            self.mode, self.mode_since = mode, now

    def start(self, now: float):
        if self.mode in (Mode.IDLE, Mode.STANDBY, Mode.DONE):
            self._set(Mode.PRESTREAM, now, "start requested")

    def engage(self, now: float):
        """Pilot-in-command operation (demo / real flights with a safety pilot): keep a hold setpoint
        stream alive so the pilot can hand control to the autonomy by switching PX4 to offboard. We never
        request a mode or arm from STANDBY; leaving offboard hands control back (MANUAL -> STANDBY)."""
        self.engaged = True
        if self.mode in (Mode.IDLE, Mode.MANUAL, Mode.DONE):
            self._set(Mode.STANDBY, now, "engaged: waiting for the pilot to switch to offboard")

    def disengage(self, now: float):
        """Stop streaming (PX4 then refuses offboard). In flight under our control this is a hand-over
        to PX4's offboard-loss failsafe, so it is only allowed when we are not commanding."""
        self.engaged = False
        if self.mode in (Mode.STANDBY, Mode.MANUAL, Mode.DONE, Mode.PRESTREAM):
            self._set(Mode.IDLE, now, "disengaged by the operator")

    def geofence(self, position: np.ndarray, velocity: np.ndarray) -> np.ndarray:
        """Zero any velocity component that pushes further out of (or within margin of) the fence."""
        c = self.cfg
        v = np.asarray(velocity, dtype=float).copy()
        lo = np.asarray(c.geofence_min) + c.geofence_margin
        hi = np.asarray(c.geofence_max) - c.geofence_margin
        p = np.asarray(position, dtype=float)
        v = np.where((p <= lo) & (v < 0), 0.0, v)
        v = np.where((p >= hi) & (v > 0), 0.0, v)
        return v

    @staticmethod
    def _to_world(sp, yaw: float | None) -> np.ndarray:
        from dn_core.interfaces import Frame
        v = np.asarray(sp.velocity, dtype=float)
        if sp.frame == Frame.HEADING:
            if yaw is None:
                return np.zeros(3)
            c, s = np.cos(yaw), np.sin(yaw)
            return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])
        return v

    def tick(self, now: float, *, est_stamp: float | None, position: np.ndarray | None, yaw: float | None,
             armed: bool, nav_state: str, autonomy_sp=None, mission_complete: bool = False) -> Command:
        """autonomy_sp: dn_core.interfaces.VelocitySetpoint (WORLD or HEADING frame) or None."""
        c = self.cfg
        cmd = Command()
        offboard = nav_state == "offboard"
        # hand-over: once we fly under offboard control, any other nav state except our own landing
        # request means the pilot (or PX4 failsafe) took over -> stop commanding immediately
        if self.mode in (Mode.TAKEOFF, Mode.MISSION, Mode.HOVER_FAILSAFE) and not offboard:
            self._set(Mode.MANUAL, now, f"nav state {nav_state}: hand-over")
        elif self.mode == Mode.LANDING and nav_state == "other":
            self._set(Mode.MANUAL, now, "pilot took over during landing")
        if self.engaged and self.mode in (Mode.MANUAL, Mode.DONE) and not offboard:
            self._set(Mode.STANDBY, now, "back to standby (pilot has control)")
        if self.mode == Mode.STANDBY:
            return self._standby(now, est_stamp, position, yaw, armed, offboard, cmd)
        if self.mode in (Mode.MANUAL, Mode.IDLE, Mode.DONE):
            cmd.stream = False          # not commanding PX4 in these modes
            return cmd
        est_ok = (est_stamp is not None and 0.0 <= now - est_stamp <= c.max_estimate_age and position is not None
                  and bool(np.all(np.isfinite(position))) and yaw is not None and np.isfinite(yaw))
        if not est_ok and self.mode in (Mode.TAKEOFF, Mode.MISSION, Mode.HOVER_FAILSAFE):
            self._set(Mode.LANDING, now, "state estimate stale or invalid")
        if self._hold_yaw is None and est_ok:
            self._hold_yaw = yaw

        if self.mode == Mode.PRESTREAM:
            if not est_ok:
                self.mode_since = now               # keep streaming, but never request offboard blind
            elif now - self.mode_since >= c.prestream_s:
                cmd.request_offboard = True
                if offboard:
                    self._set(Mode.ARMING, now, "offboard active")
            if now - self.mode_since > c.request_timeout and self.mode == Mode.PRESTREAM and est_ok:
                self._set(Mode.IDLE, now, "offboard not granted (timeout)")
                cmd.stream = False
                return cmd
        elif self.mode == Mode.ARMING:
            if not est_ok or not offboard:
                # never arm unless PX4 is (still) in offboard: otherwise it would arm in the pilot's mode
                self._set(Mode.IDLE, now, "estimate lost or offboard left before arming")
                cmd.stream = False
                return cmd
            cmd.request_arm = True
            cmd.yaw = self._hold_yaw
            if armed:
                self._set(Mode.TAKEOFF, now, "armed")
            elif now - self.mode_since > c.request_timeout:
                self._set(Mode.IDLE, now, "arming refused (timeout)")
                cmd.stream = False
                return cmd
        elif self.mode == Mode.TAKEOFF:
            assert position is not None
            err = c.takeoff_z - float(position[2])
            cmd.velocity = np.array([0.0, 0.0, float(np.clip(err, -c.takeoff_speed, c.takeoff_speed))])
            cmd.yaw = self._hold_yaw
            if abs(err) < 0.1:
                self._set(Mode.MISSION, now, "takeoff altitude reached")
            elif now - self.mode_since > c.takeoff_timeout:
                self._set(Mode.LANDING, now, "takeoff timeout")
        elif self.mode == Mode.MISSION:
            if mission_complete:
                self._set(Mode.LANDING, now, "mission complete")
            elif autonomy_sp is None or autonomy_sp.is_stale(now, c.max_setpoint_age):
                self._set(Mode.HOVER_FAILSAFE, now, "autonomy setpoint stale")
            else:
                assert position is not None
                cmd.velocity = self.geofence(position, self._to_world(autonomy_sp, yaw))
                cmd.yaw = autonomy_sp.yaw
                cmd.yaw_rate = autonomy_sp.yaw_rate
                if yaw is not None:
                    self._hold_yaw = yaw
        if self.mode == Mode.HOVER_FAILSAFE:
            cmd.velocity = np.zeros(3)
            cmd.yaw = self._hold_yaw
            if autonomy_sp is not None and not autonomy_sp.is_stale(now, c.max_setpoint_age):
                self._set(Mode.MISSION, now, "autonomy setpoint resumed")
            elif now - self.mode_since > c.hover_timeout:
                self._set(Mode.LANDING, now, "hover timeout")
        if self.mode == Mode.LANDING:
            cmd.request_land = True
            cmd.velocity = np.array([0.0, 0.0, -c.land_speed])
            if not armed:
                self._set(Mode.DONE, now, "disarmed after landing")
        return self._rate_limit(now, cmd)

    def _standby(self, now, est_stamp, position, yaw, armed, offboard, cmd: Command) -> Command:
        c = self.cfg
        est_ok = (est_stamp is not None and 0.0 <= now - est_stamp <= c.max_estimate_age and position is not None
                  and bool(np.all(np.isfinite(position))) and yaw is not None and np.isfinite(yaw))
        if not est_ok:
            cmd.stream = False              # never offer offboard on a stale estimate
            return cmd
        self._hold_yaw = yaw if not offboard or self._hold_yaw is None else self._hold_yaw
        cmd.velocity, cmd.yaw = np.zeros(3), self._hold_yaw
        if offboard and armed:
            if float(position[2]) >= c.airborne_z:
                self._set(Mode.MISSION, now, "pilot switched to offboard in flight")
            else:
                self._set(Mode.TAKEOFF, now, "pilot switched to offboard on the ground (armed)")
        return cmd

    def _rate_limit(self, now: float, cmd: Command) -> Command:
        c = self.cfg
        # rate-limit vehicle commands (PX4 acks each one; spamming floods the link)
        if cmd.request_offboard or cmd.request_arm or cmd.request_land:
            if now - self._last_request < c.request_period:
                cmd.request_offboard = cmd.request_arm = cmd.request_land = False
            else:
                self._last_request = now
        return cmd
