"""Batched (torch) "PX4-like" multicopter: PX4's velocity -> attitude -> rate cascade on a
rigid body with motor lag, drag and setpoint delay (PLAN §3.1, Tier 1).

This is NOT PX4. It imitates the structure and default gains of PX4's
mc_pos_control (velocity PID -> thrust vector), mc_att_control (quaternion P with
yaw weight) and mc_rate_control (PID), and a control allocator with yaw-first
desaturation. It must be calibrated against PX4 SITL step responses (sysID gate,
phase 1) before any policy trained on it is trusted.

All tensors are batched over N vehicles. Units SI, world frame ENU (z up), body FLU.
The controller *believes* `hover_thrust_est`; the plant uses the true airframe,
so hover errors are integrated out like on the real vehicle.
"""
from __future__ import annotations

import math

import torch

from dn_sim.vehicle.airframe import VehicleConfig
from dn_sim.vehicle.torch_math import (
    bodyz_yaw_to_quat,
    quat_conj,
    quat_from_axis_angle,
    quat_from_yaw,
    quat_mul,
    quat_normalize,
    quat_rotate,
    quat_rotate_inv,
    quat_shortest_arc,
    wrap_to_pi,
    yaw_of,
)

G = 9.81


class PX4LikeQuad:
    def __init__(self, cfg: VehicleConfig, num_envs: int, device: str | torch.device = "cpu",
                 dtype: torch.dtype = torch.float32, seed: int = 0):
        self.cfg = cfg
        self.n = num_envs
        self.device = torch.device(device)
        self.dtype = dtype
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        af, g = cfg.airframe, cfg.gains
        kw = {"device": self.device, "dtype": dtype}
        self._kw = kw

        xy = torch.tensor(af.rotor_xy, **kw)
        dirs = torch.tensor(af.rotor_dir, **kw)
        # effectiveness: [thrust, tau_x, tau_y, tau_z] = B @ f   (f = per-motor thrust, N)
        # B: physics (plant). B_alloc: what PX4's control allocation assumes (CA_ROTORi_KM may differ).
        self.B = torch.stack([torch.ones(4, **kw), xy[:, 1], -xy[:, 0], -dirs * af.moment_constant])
        km_alloc = af.moment_constant if af.alloc_moment_constant is None else af.alloc_moment_constant
        xy_a = xy if af.alloc_rotor_xy is None else torch.tensor(af.alloc_rotor_xy, **kw)
        self.B_alloc = torch.stack([torch.ones(4, **kw), xy_a[:, 1], -xy_a[:, 0], -dirs * km_alloc])
        self.B_inv = torch.linalg.inv(self.B_alloc)
        self.f_max = af.max_motor_thrust
        # torque produced by a normalised torque command of 1, following PX4 v1.14's
        # ControlAllocationPseudoInverse::updateControlAllocationMatrixScale: the roll and pitch columns of the
        # mix matrix (pinv of the effectiveness w.r.t. normalised motor commands) share the scale
        # max(sqrt(||col||^2 / (n_nonzero / 2))) over roll/pitch; the yaw column is scaled by its max entry.
        # (X frame: roll/pitch 2*sqrt(2)*arm*f_max; yaw 4*km*f_max.)
        mix = torch.linalg.pinv(self.B_alloc * self.f_max)                 # (4 motors, 4 axes)
        cols = mix[:, 1:3]
        nnz = (cols.abs() > 1e-3).sum(dim=0).clamp_min(1).to(dtype)
        rp_scale = torch.sqrt((cols ** 2).sum(dim=0) / (nnz / 2)).max()
        yaw_scale = mix[:, 3].max()
        self.tau_max = 1.0 / torch.stack([rp_scale, rp_scale, yaw_scale])

        self.kp_vel = torch.tensor([g.vel_xy_p, g.vel_xy_p, g.vel_z_p], **kw)
        self.ki_vel = torch.tensor([g.vel_xy_i, g.vel_xy_i, g.vel_z_i], **kw)
        self.kd_vel = torch.tensor([g.vel_xy_d, g.vel_xy_d, g.vel_z_d], **kw)
        # PX4 AttitudeControl::setProportionalGain: the yaw gain is divided by the yaw weight, because the
        # yaw part of the attitude target is itself scaled by the weight (reduced-attitude mixing below);
        # for small errors the yaw rate setpoint is MC_YAW_P * yaw error.
        self.yaw_w = min(max(g.yaw_weight, 0.0), 1.0)
        self.kp_att = torch.tensor([g.att_roll_p, g.att_pitch_p,
                                    g.att_yaw_p / self.yaw_w if self.yaw_w > 1e-4 else g.att_yaw_p], **kw)
        self.kp_rate = torch.tensor([g.rate_rp_p, g.rate_rp_p, g.rate_yaw_p], **kw)
        self.ki_rate = torch.tensor([g.rate_rp_i, g.rate_rp_i, g.rate_yaw_i], **kw)
        self.kd_rate = torch.tensor([g.rate_rp_d, g.rate_rp_d, g.rate_yaw_d], **kw)
        self.rate_max = torch.tensor([math.radians(g.rate_max_rp_deg)] * 2 + [math.radians(g.rate_max_yaw_deg)], **kw)
        self.tilt_max = math.radians(g.tilt_max_deg)

        self._g_vec = torch.tensor([0.0, 0.0, G], **kw)
        self.dt = cfg.physics_dt
        self.max_delay_steps = int(round(max(cfg.command_delay_s, cfg.randomization.command_delay_s[1]) / self.dt)) + 1
        self.act_delay_steps = int(round(cfg.actuator_delay_s / self.dt))
        self._alloc_state()
        self.sample_params(torch.arange(self.n, device=self.device))
        self.reset(torch.arange(self.n, device=self.device))

    # ------------------------------------------------------------------ state
    def _alloc_state(self):
        n, kw = self.n, self._kw
        self.pos = torch.zeros(n, 3, **kw)
        self.vel = torch.zeros(n, 3, **kw)
        self.quat = torch.zeros(n, 4, **kw)
        self.quat[:, 0] = 1
        self.omega = torch.zeros(n, 3, **kw)
        self.motor_f = torch.zeros(n, 4, **kw)
        self.vel_int = torch.zeros(n, 3, **kw)
        self.vel_prev = torch.zeros(n, 3, **kw)
        self.rate_int = torch.zeros(n, 3, **kw)
        self.omega_prev = torch.zeros(n, 3, **kw)
        self.q_sp = self.quat.clone()
        self.thrust_n_sp = torch.zeros(n, **kw)
        self.rate_sp = torch.zeros(n, 3, **kw)
        self.yaw_rate_ff = torch.zeros(n, **kw)
        self.cmd_buf = torch.zeros(self.max_delay_steps, n, 6, **kw)   # vx vy vz yaw yaw_rate use_yaw
        self.act_buf = torch.zeros(self.act_delay_steps + 1, n, 4, **kw)  # motor command pipeline
        self.act_idx = 0
        self.buf_idx = 0
        self.step_count = 0
        # per-env physical parameters
        self.mass = torch.zeros(n, **kw)
        self.inertia = torch.zeros(n, 3, **kw)
        self.tau_up = torch.zeros(n, **kw)
        self.tau_down = torch.zeros(n, **kw)
        self.hover_thrust_est = torch.zeros(n, **kw)
        self.drag_lin = torch.zeros(n, 3, **kw)
        self.drag_quad = torch.zeros(n, 3, **kw)
        self.ang_drag = torch.zeros(n, 3, **kw)
        self.delay_steps = torch.zeros(n, dtype=torch.long, device=self.device)

    def _u(self, k, lo, hi):
        return lo + (hi - lo) * torch.rand(k, generator=self.gen).to(**self._kw)

    def sample_params(self, ids: torch.Tensor):
        af, r = self.cfg.airframe, self.cfg.randomization
        k = len(ids)
        one = torch.ones(k, **self._kw)
        if r.enabled:
            ms, isc = self._u(k, *r.mass_scale), self._u(k, *r.inertia_scale)
            ts, ds = self._u(k, *r.motor_tau_scale), self._u(k, *r.drag_scale)
            he = self._u(k, *r.hover_thrust_error)
            delay = self._u(k, *r.command_delay_s)
        else:
            ms = isc = ts = ds = one
            he = torch.zeros(k, **self._kw)
            delay = one * self.cfg.command_delay_s
        self.mass[ids] = af.mass * ms
        self.inertia[ids] = torch.tensor(af.inertia, **self._kw) * isc[:, None]
        self.tau_up[ids] = af.motor_tau_up * ts
        self.tau_down[ids] = af.motor_tau_down * ts
        self.drag_lin[ids] = torch.tensor(af.drag_linear, **self._kw) * ds[:, None]
        self.drag_quad[ids] = torch.tensor(af.drag_quadratic, **self._kw) * ds[:, None]
        self.ang_drag[ids] = torch.tensor(af.angular_drag, **self._kw) * ds[:, None]
        true_hover = self._true_hover(self.mass[ids])
        self.hover_thrust_est[ids] = (true_hover + he).clamp(0.1, 0.9)
        self.delay_steps[ids] = (delay / self.dt).round().long().clamp(0, self.max_delay_steps - 1)

    def reset(self, ids: torch.Tensor, pos: torch.Tensor | None = None, yaw: torch.Tensor | None = None,
              vel: torch.Tensor | None = None, resample: bool = True):
        k = len(ids)
        if resample:
            self.sample_params(ids)
        self.pos[ids] = torch.zeros(k, 3, **self._kw) if pos is None else pos.to(**self._kw)
        self.vel[ids] = torch.zeros(k, 3, **self._kw) if vel is None else vel.to(**self._kw)
        yaw = torch.zeros(k, **self._kw) if yaw is None else yaw.to(**self._kw)
        self.quat[ids] = quat_from_yaw(yaw)
        self.omega[ids] = 0
        hover_f = (self.mass[ids] * G / 4)[:, None].expand(k, 4)
        self.motor_f[ids] = hover_f
        # the actuator pipeline holds allocator commands (thrust the allocator *assumes*, u * f_max): with an ESC
        # map the hover command is u_hover * f_max, not the physical hover thrust m g / 4
        self.act_buf[:, ids] = (self._true_hover(self.mass[ids]) * self.f_max)[:, None].expand(k, 4)
        # PX4's hover-thrust estimator has converged by the time a mission starts: preload the
        # vertical integrator so the controller's hover-thrust error is compensated at t=0.
        self.vel_int[ids] = 0
        true_hover = self._true_hover(self.mass[ids])
        ki_z = self.ki_vel[..., 2]
        if ki_z.dim() > 0:                       # per-env gains (tools/tune_px4_gains)
            ki_z = ki_z[ids]
        self.vel_int[ids, 2] = G * (true_hover / self.hover_thrust_est[ids] - 1.0) / ki_z
        self.vel_prev[ids] = self.vel[ids]
        self.rate_int[ids] = 0
        self.omega_prev[ids] = 0
        self.q_sp[ids] = self.quat[ids]
        self.thrust_n_sp[ids] = self.hover_thrust_est[ids]
        self.rate_sp[ids] = 0
        self.yaw_rate_ff[ids] = 0
        hold = torch.zeros(k, 6, **self._kw)
        hold[:, 3] = yaw
        hold[:, 5] = 1.0
        self.cmd_buf[:, ids] = hold

    # ------------------------------------------------------------------ public step
    def step(self, vel_sp: torch.Tensor, yaw_sp: torch.Tensor | None = None,
             yaw_rate_sp: torch.Tensor | None = None, duration: float = 0.02) -> None:
        """Hold a velocity(+yaw / yaw-rate) setpoint for `duration` seconds.
        yaw_sp: (N,) or None; NaN entries mean "use yaw_rate_sp" (PX4 TrajectorySetpoint semantics)."""
        n_sub = max(1, int(round(duration / self.dt)))
        cmd = self.make_command(vel_sp, yaw_sp, yaw_rate_sp)
        if self._graph_enabled:
            self._step_graph(cmd, n_sub)
            return
        for _ in range(n_sub):
            force_b, torque_b = self.control_substep(cmd)
            self._integrate(force_b, torque_b)

    # ------------------------------------------------------------------ CUDA graph (optional, cuda only)
    _GRAPH_STATE = ("pos", "vel", "quat", "omega", "motor_f", "vel_int", "vel_prev", "rate_int", "omega_prev",
                    "q_sp", "thrust_n_sp", "rate_sp", "yaw_rate_ff")
    _graph_enabled = False

    def enable_cuda_graph(self) -> bool:
        """Replay `step` (all physics sub-steps of one control step) as a captured CUDA graph: the model is
        launch-bound (~150 small kernels per 2 ms sub-step). Same arithmetic as the eager path (tested).
        State tensors become fixed buffers updated in place; reset()/sample_params() keep working (they
        write in place). Only for the built-in integrator (not with Isaac's external PhysX state)."""
        if self.device.type != "cuda":
            return False
        for a in self._GRAPH_STATE:
            setattr(self, a, getattr(self, a).clone().contiguous())
        self._fixed = {a: getattr(self, a) for a in self._GRAPH_STATE}
        self._buf_idx_t = torch.tensor(self.buf_idx, device=self.device)
        self._act_idx_t = torch.tensor(self.act_idx, device=self.device)
        self._static_cmd = torch.zeros(self.n, 6, **self._kw)
        self._graphs: dict = {}
        self._graph_enabled = True
        return True

    def _control_substep_t(self, cmd: torch.Tensor, vel_loop: bool):
        """control_substep with device-side ring-buffer indices (graph-capturable)."""
        self.cmd_buf.index_copy_(0, self._buf_idx_t.view(1), cmd[None])
        read = (self._buf_idx_t - self.delay_steps) % self.max_delay_steps
        delayed = self.cmd_buf[read, torch.arange(self.n, device=self.device)]
        self._buf_idx_t.add_(1).remainder_(self.max_delay_steps)
        if vel_loop:
            self._velocity_loop(delayed, self.dt * self.cfg.velocity_loop_decimation)
        self._attitude_loop()
        torque_n = self._rate_loop()
        f_cmd = self._allocate(self.thrust_n_sp, torque_n)
        if self.act_delay_steps > 0:
            self.act_buf.index_copy_(0, self._act_idx_t.view(1), f_cmd[None])
            self._act_idx_t.add_(1).remainder_(self.act_delay_steps + 1)
            f_cmd = self.act_buf.index_select(0, self._act_idx_t.view(1))[0]
        return self._motor_wrench(f_cmd)

    def _graph_body(self, n_sub: int, parity: int):
        dec = self.cfg.velocity_loop_decimation
        for k in range(n_sub):
            force_b, torque_b = self._control_substep_t(self._static_cmd, (parity + k) % dec == 0)
            self._integrate(force_b, torque_b)
        for a in self._GRAPH_STATE:
            self._fixed[a].copy_(getattr(self, a))
            setattr(self, a, self._fixed[a])

    def _step_graph(self, cmd: torch.Tensor, n_sub: int):
        dec = self.cfg.velocity_loop_decimation
        key = (n_sub, self.step_count % dec)
        self._static_cmd.copy_(cmd)
        if key not in self._graphs:
            snap = {a: t.clone() for a, t in self._fixed.items()}
            snap_b = (self.cmd_buf.clone(), self.act_buf.clone(), self._buf_idx_t.clone(), self._act_idx_t.clone())
            s = torch.cuda.Stream(self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                for _ in range(2):                       # warm-up (cuBLAS handles, allocator)
                    self._graph_body(n_sub, key[1])
            torch.cuda.current_stream(self.device).wait_stream(s)
            for a, t in snap.items():                    # undo the warm-up
                self._fixed[a].copy_(t)
            self.cmd_buf.copy_(snap_b[0])
            self.act_buf.copy_(snap_b[1])
            self._buf_idx_t.copy_(snap_b[2])
            self._act_idx_t.copy_(snap_b[3])
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._graph_body(n_sub, key[1])
            self._graphs[key] = g
        self._graphs[key].replay()
        self.step_count += n_sub

    def make_command(self, vel_sp: torch.Tensor, yaw_sp: torch.Tensor | None = None,
                     yaw_rate_sp: torch.Tensor | None = None) -> torch.Tensor:
        """Pack a TrajectorySetpoint-like command (N, 6): vx vy vz yaw yaw_rate use_yaw."""
        cmd = torch.zeros(self.n, 6, **self._kw)
        cmd[:, :3] = vel_sp
        if yaw_sp is not None:
            use = ~torch.isnan(yaw_sp)
            cmd[:, 3] = torch.where(use, yaw_sp, torch.zeros_like(yaw_sp))
            cmd[:, 5] = use.to(self.dtype)
        if yaw_rate_sp is not None:
            cmd[:, 4] = yaw_rate_sp
        return cmd

    def control_substep(self, cmd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One physics step of the controller + motors, WITHOUT integrating the rigid body.

        Returns the body-frame (FLU) force and torque acting on the vehicle (rotor thrust + drag, no
        gravity). The CPU model integrates them itself (`_integrate`); Tier 1 in Isaac Lab applies them
        to a PhysX rigid body and writes the resulting state back with `set_state` before the next call.
        """
        self.cmd_buf[self.buf_idx] = cmd
        read = (self.buf_idx - self.delay_steps) % self.max_delay_steps
        delayed = self.cmd_buf[read, torch.arange(self.n, device=self.device)]
        self.buf_idx = (self.buf_idx + 1) % self.max_delay_steps
        if self.step_count % self.cfg.velocity_loop_decimation == 0:
            self._velocity_loop(delayed, self.dt * self.cfg.velocity_loop_decimation)
        self._attitude_loop()
        torque_n = self._rate_loop()
        f_cmd = self._allocate(self.thrust_n_sp, torque_n)
        if self.act_delay_steps > 0:
            self.act_buf[self.act_idx] = f_cmd
            self.act_idx = (self.act_idx + 1) % (self.act_delay_steps + 1)
            f_cmd = self.act_buf[self.act_idx].clone()          # oldest entry = command from N steps ago
        self.step_count += 1
        return self._motor_wrench(f_cmd)

    def set_state(self, pos: torch.Tensor, vel: torch.Tensor, quat: torch.Tensor, omega_b: torch.Tensor):
        """Overwrite the rigid-body state (world ENU pos/vel, quat wxyz body->world, body rates FLU)."""
        self.pos, self.vel = pos.to(**self._kw), vel.to(**self._kw)
        self.quat, self.omega = quat.to(**self._kw), omega_b.to(**self._kw)

    # ------------------------------------------------------------------ controllers
    def _velocity_loop(self, cmd: torch.Tensor, dt: float):
        g = self.cfg.gains
        v_sp = cmd[:, :3].clone()
        vxy = v_sp[:, :2].norm(dim=1, keepdim=True)
        v_sp[:, :2] = v_sp[:, :2] * torch.clamp(g.vel_xy_max / vxy.clamp_min(1e-6), max=1.0)
        v_sp[:, 2] = v_sp[:, 2].clamp(-g.vel_z_max_down, g.vel_z_max_up)
        err = v_sp - self.vel
        vel_dot = (self.vel - self.vel_prev) / dt
        self.vel_prev = self.vel.clone()
        acc = self.kp_vel * err + self.ki_vel * self.vel_int - self.kd_vel * vel_dot
        # thrust direction (specific force) and tilt limit
        f = acc + self._g_vec
        f[:, 2] = f[:, 2].clamp_min(0.1 * G)
        fxy = f[:, :2].norm(dim=1)
        max_xy = f[:, 2] * math.tan(self.tilt_max)
        scale = torch.clamp(max_xy / fxy.clamp_min(1e-6), max=1.0)
        tilt_limited = scale < 1.0
        f[:, :2] = f[:, :2] * scale[:, None]
        body_z = f / f.norm(dim=1, keepdim=True)
        # collective thrust (PX4: vertical thrust = (az + g) * hover / g, projected on body z)
        thr_z = (acc[:, 2] + G) * self.hover_thrust_est / G
        thr = thr_z / body_z[:, 2].clamp_min(0.1)
        sat = (thr > g.thr_max) | (thr < g.thr_min)
        self.thrust_n_sp = thr.clamp(g.thr_min, g.thr_max)
        # per-axis anti-windup (PX4-like): vertical integrator frozen on thrust saturation,
        # horizontal integrator frozen while the tilt limit is active
        freeze = torch.stack([tilt_limited, tilt_limited, sat], dim=1)
        self.vel_int = self.vel_int + torch.where(freeze, torch.zeros_like(err), err) * dt
        self.vel_int = self.vel_int.clamp(-5.0, 5.0)
        # yaw target
        use_yaw = cmd[:, 5] > 0.5
        cur_yaw = yaw_of(self.quat)
        yaw_target = torch.where(use_yaw, cmd[:, 3], cur_yaw)
        self.yaw_rate_ff = torch.where(use_yaw, torch.zeros_like(cmd[:, 4]), cmd[:, 4])
        self.q_sp = bodyz_yaw_to_quat(body_z, yaw_target)

    def _attitude_loop(self):
        """PX4 AttitudeControl::update: prioritise tilt (reduced attitude), then add a yaw_w fraction of the
        remaining yaw rotation, quaternion error, P gain per axis, plus yaw-rate feed-forward."""
        ez_w = torch.zeros(self.n, 3, **self._kw)
        ez_w[:, 2] = 1.0
        e_z = quat_rotate(self.quat, ez_w)
        e_z_d = quat_rotate(self.q_sp, ez_w)
        qd_red = quat_mul(quat_shortest_arc(e_z, e_z_d), self.quat)
        degenerate = (qd_red[:, 1].abs() > 1 - 1e-5) | (qd_red[:, 2].abs() > 1 - 1e-5)
        q_mix = quat_mul(quat_conj(qd_red), self.q_sp)
        q_mix = torch.where(q_mix[:, :1] < 0, -q_mix, q_mix)
        w = q_mix[:, 0].clamp(-1.0, 1.0)
        z = q_mix[:, 3].clamp(-1.0, 1.0)
        yaw_part = torch.zeros(self.n, 4, **self._kw)
        yaw_part[:, 0] = torch.cos(self.yaw_w * torch.acos(w))
        yaw_part[:, 3] = torch.sin(self.yaw_w * torch.asin(z))
        qd = torch.where(degenerate[:, None], self.q_sp, quat_mul(qd_red, yaw_part))
        q_err = quat_mul(quat_conj(self.quat), qd)
        q_err = torch.where(q_err[:, :1] < 0, -q_err, q_err)
        e = 2.0 * q_err[:, 1:]
        rate_sp = self.kp_att * e
        ff_world = torch.zeros(self.n, 3, **self._kw)
        ff_world[:, 2] = self.yaw_rate_ff
        rate_sp = rate_sp + quat_rotate_inv(self.quat, ff_world)
        self.rate_sp = torch.maximum(torch.minimum(rate_sp, self.rate_max), -self.rate_max)

    def _rate_loop(self) -> torch.Tensor:
        g = self.cfg.gains
        err = self.rate_sp - self.omega
        d = (self.omega - self.omega_prev) / self.dt
        self.omega_prev = self.omega.clone()
        out = self.kp_rate * err + self.ki_rate * self.rate_int - self.kd_rate * d
        self.rate_int = (self.rate_int + err * self.dt).clamp(-g.rate_i_lim, g.rate_i_lim)
        return out.clamp(-1.0, 1.0)

    def _allocate(self, thrust_n: torch.Tensor, torque_n: torch.Tensor) -> torch.Tensor:
        """Normalised collective thrust + torques -> per-motor thrust (N), PX4-like desaturation:
        roll/pitch first (collective shifted to fit, airmode-like), then as much yaw torque as still fits
        (yaw is scaled down, not dropped), finally clipped."""
        T = thrust_n * 4 * self.f_max
        tau = torque_n * self.tau_max
        w_rp = torch.cat([T[:, None], tau[:, :2], torch.zeros_like(T)[:, None]], dim=1)
        f_rp = w_rp @ self.B_inv.T                                       # (N,4) without yaw
        lo, hi = f_rp.min(dim=1).values, f_rp.max(dim=1).values
        shift = torch.where(lo < 0, -lo, torch.where(hi > self.f_max, self.f_max - hi, torch.zeros_like(lo)))
        f_rp = f_rp + shift[:, None]
        f_y = tau[:, 2:3] * self.B_inv[:, 3][None, :]                    # (N,4) yaw contribution
        room_up = (self.f_max - f_rp).clamp_min(0.0)
        room_dn = f_rp.clamp_min(0.0)
        lim = torch.where(f_y > 0, room_up / f_y.clamp_min(1e-9),
                          torch.where(f_y < 0, room_dn / (-f_y).clamp_min(1e-9), torch.full_like(f_y, 1e9)))
        scale = lim.min(dim=1).values.clamp(0.0, 1.0)
        return (f_rp + scale[:, None] * f_y).clamp(0.0, self.f_max)

    # ------------------------------------------------------------------ plant
    def _true_hover(self, mass: torch.Tensor) -> torch.Tensor:
        """Normalised collective command that really holds hover (through the ESC map, if any)."""
        af = self.cfg.airframe
        if af.esc_omega_scale > 0:
            omega = torch.sqrt(mass * G / 4 / af.motor_constant)
            return (omega - af.esc_omega_offset) / af.esc_omega_scale
        return mass * G / (4 * self.f_max)

    def _motor_wrench(self, f_cmd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """ESC map + first-order motor lag, then body force (thrust + drag) and torque (rotors - angular
        drag). `f_cmd` is the allocator's per-motor thrust; PX4 outputs u = f_cmd / f_max."""
        af = self.cfg.airframe
        if af.esc_omega_scale > 0:
            u = f_cmd / self.f_max
            omega = (af.esc_omega_scale * u + af.esc_omega_offset).clamp(0.0, af.max_rot_velocity)
            f_cmd = af.motor_constant * omega ** 2
        tau = torch.where(f_cmd > self.motor_f, self.tau_up[:, None], self.tau_down[:, None])
        self.motor_f = self.motor_f + (f_cmd - self.motor_f) * (self.dt / tau).clamp(max=1.0)
        wrench = self.motor_f @ self.B.T                                    # (N,4)
        force_b = torch.zeros(self.n, 3, **self._kw)
        force_b[:, 2] = wrench[:, 0]
        v_b = quat_rotate_inv(self.quat, self.vel)
        force_b = force_b - (self.drag_lin * v_b + self.drag_quad * v_b.abs() * v_b)
        torque_b = wrench[:, 1:] - self.ang_drag * self.omega
        return force_b, torque_b

    def _integrate(self, force_b: torch.Tensor, torque_b: torch.Tensor):
        """Semi-implicit Euler rigid body with a flat ground at z=0 (CPU stand-in for PhysX)."""
        dt = self.dt
        force_w = quat_rotate(self.quat, force_b)
        force_w[:, 2] -= self.mass * G
        self.vel = self.vel + force_w / self.mass[:, None] * dt
        self.pos = self.pos + self.vel * dt
        # unconditional (no `ground.any()` host sync per physics step; identical result)
        ground = self.pos[:, 2] < 0
        self.pos[:, 2] = self.pos[:, 2].clamp_min(0.0)
        self.vel[:, 2] = torch.where(ground, self.vel[:, 2].clamp_min(0.0), self.vel[:, 2])
        inertia = self.inertia
        omega_dot = (torque_b - torch.cross(self.omega, inertia * self.omega, dim=-1)) / inertia
        self.omega = self.omega + omega_dot * dt
        dq = quat_from_axis_angle(self.omega * dt)
        self.quat = quat_normalize(quat_mul(self.quat, dq))

    def _plant(self, f_cmd: torch.Tensor):
        self._integrate(*self._motor_wrench(f_cmd))

    # ------------------------------------------------------------------ views
    @property
    def yaw(self) -> torch.Tensor:
        return yaw_of(self.quat)

    def body_velocity(self) -> torch.Tensor:
        return quat_rotate_inv(self.quat, self.vel)

    def gravity_body(self) -> torch.Tensor:
        g = torch.zeros(self.n, 3, **self._kw)
        g[:, 2] = -1.0
        return quat_rotate_inv(self.quat, g)


class ReducedVelocityModel:
    """First-order + delay + accel-limit velocity response; fast stand-in fitted to the full model or
    to PX4 SITL logs (dn_sim.vehicle.sysid). Same step() signature as PX4LikeQuad (yaw handled kinematically).
    `tau_scale` > 0 randomises the time constants per env on every reset (+- tau_scale, relative)."""

    def __init__(self, num_envs: int, tau_xy: float = 0.35, tau_z: float = 0.25, tau_yaw: float = 0.15,
                 acc_max: float = 6.0, yaw_rate_max: float = 3.5, delay: float = 0.04, dt: float = 0.01,
                 tau_scale: float = 0.0, device="cpu", dtype=torch.float32, seed: int = 0):
        kw = {"device": torch.device(device), "dtype": dtype}
        self._kw = kw
        self.n = num_envs
        self.tau_nominal = torch.tensor([tau_xy, tau_xy, tau_z], **kw)
        self.tau = self.tau_nominal.expand(num_envs, 3).clone()
        self.tau_scale = tau_scale
        self.gen = torch.Generator(device=kw["device"]).manual_seed(seed)
        self.tau_yaw, self.acc_max, self.yaw_rate_max, self.dt = tau_yaw, acc_max, yaw_rate_max, dt
        self.delay_steps = int(round(delay / dt))
        self.pos = torch.zeros(num_envs, 3, **kw)
        self.vel = torch.zeros(num_envs, 3, **kw)
        self.yaw_ = torch.zeros(num_envs, **kw)
        self.yaw_rate = torch.zeros(num_envs, **kw)
        self.buf = torch.zeros(self.delay_steps + 1, num_envs, 5, **kw)
        self.idx = 0

    def reset(self, ids, pos=None, yaw=None, vel=None, resample=True):
        k = len(ids)
        self.pos[ids] = torch.zeros(k, 3, **self._kw) if pos is None else pos.to(**self._kw)
        self.vel[ids] = torch.zeros(k, 3, **self._kw) if vel is None else vel.to(**self._kw)
        self.yaw_[ids] = torch.zeros(k, **self._kw) if yaw is None else yaw.to(**self._kw)
        self.yaw_rate[ids] = 0
        self.buf[:, ids] = 0
        self.buf[:, ids, 3] = self.yaw_[ids]
        if resample and self.tau_scale > 0:
            u = torch.rand(k, 1, generator=self.gen, **self._kw) * 2 - 1
            self.tau[ids] = self.tau_nominal * (1 + self.tau_scale * u)

    def step(self, vel_sp, yaw_sp=None, yaw_rate_sp=None, duration: float = 0.02):
        n_sub = max(1, int(round(duration / self.dt)))
        cmd = torch.zeros(self.n, 5, **self._kw)
        cmd[:, :3] = vel_sp
        if yaw_sp is not None:
            use = ~torch.isnan(yaw_sp)
            cmd[:, 3] = torch.where(use, yaw_sp, self.yaw_)
            cmd[:, 4] = torch.where(use, torch.full_like(yaw_sp, float("nan")), cmd[:, 4])
        if yaw_rate_sp is not None:
            cmd[:, 4] = torch.where(torch.isnan(cmd[:, 4]), cmd[:, 4], yaw_rate_sp)
        for _ in range(n_sub):
            self.buf[self.idx] = cmd
            c = self.buf[(self.idx - self.delay_steps) % (self.delay_steps + 1)]
            self.idx = (self.idx + 1) % (self.delay_steps + 1)
            acc = (c[:, :3] - self.vel) / self.tau
            acc = acc * torch.clamp(self.acc_max / acc.norm(dim=1, keepdim=True).clamp_min(1e-6), max=1.0)
            self.vel = self.vel + acc * self.dt
            self.pos = self.pos + self.vel * self.dt
            yaw_mode = torch.isnan(c[:, 4])
            rate_target = torch.where(yaw_mode, wrap_to_pi(c[:, 3] - self.yaw_) / self.tau_yaw,
                                      torch.nan_to_num(c[:, 4]))
            rate_target = rate_target.clamp(-self.yaw_rate_max, self.yaw_rate_max)
            self.yaw_rate = self.yaw_rate + (rate_target - self.yaw_rate) * min(1.0, self.dt / self.tau_yaw)
            self.yaw_ = wrap_to_pi(self.yaw_ + self.yaw_rate * self.dt)

    @property
    def yaw(self):
        return self.yaw_

    @property
    def quat(self):
        return quat_from_yaw(self.yaw_)

    @property
    def omega(self):
        w = torch.zeros(self.n, 3, **self._kw)
        w[:, 2] = self.yaw_rate
        return w

    def body_velocity(self):
        return quat_rotate_inv(self.quat, self.vel)

    def gravity_body(self):
        g = torch.zeros(self.n, 3, **self._kw)
        g[:, 2] = -1.0
        return g
