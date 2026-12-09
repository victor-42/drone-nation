"""Airframe parameters (PLAN §3.1: use a real airframe, never tune the sim to suit the policy).

Default = Holybro X500 v2 as modelled in PX4's Gazebo `x500` model
(PX4-gazebo-models, model.sdf): mass, inertia, rotor positions, motor and
moment constants, motor time constants, max rotor speed. Drag values are
placeholders until fitted from Tier 2 step responses (dn_sim.vehicle.sysid).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class AirframeParams:
    name: str = "x500_v2"
    mass: float = 2.0                                     # kg
    inertia: tuple[float, float, float] = (0.02167, 0.02167, 0.04)   # kg m^2 (diag)
    # rotor positions (x, y) in FLU body frame and spin direction (+1 = CCW seen from above)
    rotor_xy: tuple[tuple[float, float], ...] = ((0.174, -0.174), (-0.174, 0.174), (0.174, 0.174), (-0.174, -0.174))
    rotor_dir: tuple[float, ...] = (1.0, 1.0, -1.0, -1.0)
    motor_constant: float = 8.54858e-06                   # N / (rad/s)^2
    moment_constant: float = 0.016                        # m  (yaw torque = moment_constant * thrust)
    max_rot_velocity: float = 1000.0                      # rad/s
    motor_tau_up: float = 0.0125                          # s
    motor_tau_down: float = 0.025                         # s
    thrust_model_factor: float = 0.0                      # PX4 THR_MDL_FAC: 0 = thrust linear in command
    drag_linear: tuple[float, float, float] = (0.10, 0.10, 0.15)     # N / (m/s), placeholder
    drag_quadratic: tuple[float, float, float] = (0.05, 0.05, 0.08)  # N / (m/s)^2, placeholder
    angular_drag: tuple[float, float, float] = (0.002, 0.002, 0.005)  # N m / (rad/s), rotor drag; placeholder
    radius: float = 0.38                                  # horizontal footprint incl. props (m)

    @property
    def max_motor_thrust(self) -> float:
        return self.motor_constant * self.max_rot_velocity ** 2

    @property
    def thrust_to_weight(self) -> float:
        return 4 * self.max_motor_thrust / (self.mass * 9.81)

    @property
    def hover_thrust(self) -> float:
        """Normalised collective thrust that holds hover (what PX4 calls MPC_THR_HOVER)."""
        per_motor = self.mass * 9.81 / 4 / self.max_motor_thrust
        k = self.thrust_model_factor
        if k <= 1e-9:
            return per_motor
        # solve (1-k) u + k u^2 = per_motor
        return (-(1 - k) + ((1 - k) ** 2 + 4 * k * per_motor) ** 0.5) / (2 * k)


@dataclass
class PX4Gains:
    """PX4 v1.14 multicopter defaults (parameter names in comments)."""
    vel_xy_p: float = 1.8          # MPC_XY_VEL_P_ACC
    vel_xy_i: float = 0.4          # MPC_XY_VEL_I_ACC
    vel_xy_d: float = 0.2          # MPC_XY_VEL_D_ACC
    vel_z_p: float = 4.0           # MPC_Z_VEL_P_ACC
    vel_z_i: float = 2.0           # MPC_Z_VEL_I_ACC
    vel_z_d: float = 0.0           # MPC_Z_VEL_D_ACC
    tilt_max_deg: float = 45.0     # MPC_TILTMAX_AIR
    thr_min: float = 0.08          # MPC_THR_MIN
    thr_max: float = 1.0           # MPC_THR_MAX
    vel_xy_max: float = 12.0       # MPC_XY_VEL_MAX
    vel_z_max_up: float = 3.0      # MPC_Z_VEL_MAX_UP
    vel_z_max_down: float = 1.5    # MPC_Z_VEL_MAX_DN
    att_roll_p: float = 6.5        # MC_ROLL_P
    att_pitch_p: float = 6.5       # MC_PITCH_P
    att_yaw_p: float = 2.8         # MC_YAW_P
    yaw_weight: float = 0.4        # MC_YAW_WEIGHT
    rate_max_rp_deg: float = 220.0   # MC_ROLLRATE_MAX / MC_PITCHRATE_MAX
    rate_max_yaw_deg: float = 200.0  # MC_YAWRATE_MAX
    rate_rp_p: float = 0.15        # MC_ROLLRATE_P / MC_PITCHRATE_P
    rate_rp_i: float = 0.2
    rate_rp_d: float = 0.003
    rate_yaw_p: float = 0.2        # MC_YAWRATE_P
    rate_yaw_i: float = 0.1
    rate_yaw_d: float = 0.0
    rate_i_lim: float = 0.3        # MC_RR_INT_LIM etc.


@dataclass
class VehicleRandomization:
    """Domain randomisation ranges around the (later: fitted) nominal values. PLAN §3.1."""
    enabled: bool = False
    mass_scale: tuple[float, float] = (0.85, 1.15)
    inertia_scale: tuple[float, float] = (0.8, 1.2)
    motor_tau_scale: tuple[float, float] = (0.7, 1.3)
    hover_thrust_error: tuple[float, float] = (-0.05, 0.05)   # estimator error of MPC_THR_HOVER
    command_delay_s: tuple[float, float] = (0.02, 0.08)
    drag_scale: tuple[float, float] = (0.5, 2.0)


@dataclass
class VehicleConfig:
    airframe: AirframeParams = field(default_factory=AirframeParams)
    gains: PX4Gains = field(default_factory=PX4Gains)
    randomization: VehicleRandomization = field(default_factory=VehicleRandomization)
    physics_dt: float = 0.002            # 500 Hz rigid body + rate/attitude loop
    velocity_loop_decimation: int = 2    # velocity loop at 250 Hz
    command_delay_s: float = 0.04        # nominal setpoint transport delay (ROS 2 -> XRCE -> PX4)
