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
    # ESC/motor map from the normalised motor command u in [0, 1] to rotor speed:
    #   omega = esc_omega_scale * u + esc_omega_offset  (Pegasus/Gazebo SITL convention), thrust = k omega^2.
    # esc_omega_scale = 0 means thrust linear in u (thrust = u * max_motor_thrust), i.e. what PX4 assumes
    # with THR_MDL_FAC = 0.
    esc_omega_scale: float = 0.0
    esc_omega_offset: float = 0.0
    # yaw-moment coefficient PX4's control allocation assumes (CA_ROTORi_KM); None = the physical one
    alloc_moment_constant: float | None = None
    # rotor positions PX4's control allocation assumes (CA_ROTORi_PX/PY, FLU); None = the physical ones
    alloc_rotor_xy: tuple[tuple[float, float], ...] | None = None

    @property
    def max_motor_thrust(self) -> float:
        return self.motor_constant * self.max_rot_velocity ** 2

    @property
    def thrust_to_weight(self) -> float:
        return 4 * self.max_motor_thrust / (self.mass * 9.81)

    def hover_command(self, mass: float | None = None) -> float:
        """Normalised motor command u that holds hover for the given mass (physical, incl. ESC map)."""
        m = self.mass if mass is None else mass
        if self.esc_omega_scale > 0:
            omega = (m * 9.81 / 4 / self.motor_constant) ** 0.5
            return (omega - self.esc_omega_offset) / self.esc_omega_scale
        return m * 9.81 / 4 / self.max_motor_thrust

    @property
    def hover_thrust(self) -> float:
        """Normalised collective thrust that holds hover (what PX4 calls MPC_THR_HOVER)."""
        if self.esc_omega_scale > 0:
            return self.hover_command()
        per_motor = self.mass * 9.81 / 4 / self.max_motor_thrust
        k = self.thrust_model_factor
        if k <= 1e-9:
            return per_motor
        # solve (1-k) u + k u^2 = per_motor
        return (-(1 - k) + ((1 - k) ** 2 + 4 * k * per_motor) ** 0.5) / (2 * k)


def pegasus_iris() -> AirframeParams:
    """3DR Iris as simulated by Pegasus v5.1 (Tier 2): body mass/inertia from iris.usd, Pegasus
    QuadraticThrustCurve (k = 8.54858e-6, rolling moment 1e-6 * omega^2, omega = 1000 u + 100, max 1100 rad/s,
    no motor lag), LinearDrag (0.5, 0.3, 0) in the body frame, rotor positions from PX4's
    10015_gazebo-classic_iris (CA_ROTORi_PX/PY, KM 0.05). Values dumped by tools/pegasus_sysid."""
    return AirframeParams(
        name="pegasus_iris", mass=1.5, inertia=(0.029125, 0.029125, 0.055225),
        rotor_xy=((0.1515, -0.245), (-0.1515, 0.1875), (0.1515, 0.245), (-0.1515, -0.1875)),
        rotor_dir=(1.0, 1.0, -1.0, -1.0), motor_constant=8.54858e-06, moment_constant=1e-6 / 8.54858e-06,
        max_rot_velocity=1100.0, motor_tau_up=1e-3, motor_tau_down=1e-3,
        drag_linear=(0.5, 0.3, 0.0), drag_quadratic=(0.0, 0.0, 0.0), angular_drag=(0.0, 0.0, 0.0),
        radius=0.35, esc_omega_scale=1000.0, esc_omega_offset=100.0, alloc_moment_constant=0.05)


def pegasus_x500() -> AirframeParams:
    """Holybro X500 as simulated by our Pegasus setup (tools/pegasus_sysid --vehicle x500), mirroring PX4's
    Gazebo x500 model.sdf: 2.0 kg, I = (0.02167, 0.02167, 0.04), rotors at (+-0.174, +-0.174),
    k = 8.54858e-6, moment constant 0.016, 1000 rad/s, ESC map omega = 150 + 850 u (SIM_GZ_EC_MIN/MAX).
    PX4 side: airframe 22001_dn_x500 = 4001_gz_x500 parameters (its CA rotor positions 0.13/0.22 differ
    from the physical ones - kept, that is what PX4 really flies with). Pegasus has no motor lag and no
    rotor drag; the Gazebo model has both (tau 12.5/25 ms), so this is the Pegasus vehicle, not Gazebo's."""
    return AirframeParams(
        name="pegasus_x500", mass=2.0, inertia=(0.02167, 0.02167, 0.04),
        rotor_xy=((0.174, -0.174), (-0.174, 0.174), (0.174, 0.174), (-0.174, -0.174)),
        rotor_dir=(1.0, 1.0, -1.0, -1.0), motor_constant=8.54858e-06, moment_constant=0.016,
        max_rot_velocity=1000.0, motor_tau_up=1e-3, motor_tau_down=1e-3,
        drag_linear=(0.0, 0.0, 0.0), drag_quadratic=(0.0, 0.0, 0.0), angular_drag=(0.0, 0.0, 0.0),
        radius=0.38, esc_omega_scale=850.0, esc_omega_offset=150.0, alloc_moment_constant=0.05,
        alloc_rotor_xy=((0.13, -0.22), (-0.13, 0.20), (0.13, 0.22), (-0.13, -0.20)))


def aos7_evo() -> AirframeParams:
    """iFlight AOS 7 EVO V1.2 (293 mm wheelbase, 7040 props, XING 2806.5 1300KV, 6S) as the DroneNation
    indoor build (ADR 0008): + Pixhawk 6C Mini, Raspberry Pi 5, Arducam ToF, 3x VL53L5CX, TF-Luna, MTF-01.

    ESTIMATES until the build is measured (ADR 0008 'measure'): take-off mass 1.0 kg (FPV BNF 652 g
    - FPV FC/VTX + our electronics); inertia from a point-mass model (4 x 55 g motors+props at the motor
    positions + 0.78 kg central body/battery); max static thrust ~15 N per motor for 2806.5 1300KV + 7040
    on 6S (typical thrust-stand values 1.4-1.7 kgf) -> T/W ~6; rotor speed at full throttle ~2600 rad/s
    (1300 KV x 22.2 V under load); yaw moment coefficient 0.012 m (7" two-blade props). Rotor positions:
    true X with a 293 mm motor-to-motor diagonal. Footprint radius = 146.5 mm + 3.5" prop radius = 0.24 m."""
    a = 0.293 / 2 / 2 ** 0.5                      # 0.1036 m
    return AirframeParams(
        name="aos7_evo", mass=1.0, inertia=(0.0030, 0.0034, 0.0058),
        rotor_xy=((a, -a), (-a, a), (a, a), (-a, -a)), rotor_dir=(1.0, 1.0, -1.0, -1.0),
        motor_constant=15.0 / 2600.0 ** 2, moment_constant=0.012, max_rot_velocity=2600.0,
        motor_tau_up=0.020, motor_tau_down=0.035,
        drag_linear=(0.05, 0.05, 0.08), drag_quadratic=(0.03, 0.03, 0.05), angular_drag=(0.0006, 0.0006, 0.0012),
        radius=0.24)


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
    # latency inside PX4 between the vehicle state and the motor output (estimator + control/actuator
    # pipeline + simulator I/O). Measured from Tier 2 step responses (ADR 0005); 0 = ideal.
    actuator_delay_s: float = 0.02
