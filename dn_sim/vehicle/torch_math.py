"""Batched torch quaternion / rotation helpers (wxyz, Hamilton, body->world)."""
from __future__ import annotations

import torch


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    # no host->device constant (allowed inside CUDA graph capture); identical result
    return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)


def quat_normalize(q: torch.Tensor) -> torch.Tensor:
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-9)


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vectors v (...,3) by q (body->world)."""
    w = q[..., :1]
    u = q[..., 1:]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def quat_rotate_inv(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return quat_rotate(quat_conj(q), v)


def quat_from_axis_angle(axis_angle: torch.Tensor) -> torch.Tensor:
    angle = axis_angle.norm(dim=-1, keepdim=True)
    half = 0.5 * angle
    small = angle < 1e-8
    axis = torch.where(small, torch.zeros_like(axis_angle), axis_angle / angle.clamp_min(1e-12))
    w = torch.cos(half)
    xyz = axis * torch.sin(half)
    xyz = torch.where(small, 0.5 * axis_angle, xyz)
    return quat_normalize(torch.cat([w, xyz], dim=-1))


def quat_from_yaw(yaw: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(yaw)
    return torch.stack([torch.cos(yaw / 2), z, z, torch.sin(yaw / 2)], dim=-1)


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], dim=-2)


def yaw_of(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def tilt_of(q: torch.Tensor) -> torch.Tensor:
    """Angle between body z and world z (rad)."""
    w, x, y, z = q.unbind(-1)
    cos_tilt = 1 - 2 * (x * x + y * y)
    return torch.acos(cos_tilt.clamp(-1.0, 1.0))


def wrap_to_pi(a: torch.Tensor) -> torch.Tensor:
    return torch.remainder(a + torch.pi, 2 * torch.pi) - torch.pi



def quat_shortest_arc(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Quaternion rotating unit vector a onto unit vector b (batched). Antiparallel -> 180 deg about x."""
    d = (a * b).sum(-1, keepdim=True)
    c = torch.cross(a, b, dim=-1)
    q = torch.cat([1.0 + d, c], dim=-1)
    anti = (1.0 + d) < 1e-6
    fallback = torch.zeros_like(q)
    fallback[..., 1] = 1.0
    q = torch.where(anti, fallback, q)
    return quat_normalize(q)


def rotmat_to_quat(R: torch.Tensor) -> torch.Tensor:
    """Batched rotation matrix -> quaternion (wxyz, w >= 0), branch-selected for numerical robustness."""
    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]
    tr = m00 + m11 + m22
    s0 = torch.sqrt(torch.clamp(tr + 1.0, min=1e-12)) * 2
    q0 = torch.stack([0.25 * s0, (m21 - m12) / s0, (m02 - m20) / s0, (m10 - m01) / s0], -1)
    s1 = torch.sqrt(torch.clamp(1.0 + m00 - m11 - m22, min=1e-12)) * 2
    q1 = torch.stack([(m21 - m12) / s1, 0.25 * s1, (m01 + m10) / s1, (m02 + m20) / s1], -1)
    s2 = torch.sqrt(torch.clamp(1.0 + m11 - m00 - m22, min=1e-12)) * 2
    q2 = torch.stack([(m02 - m20) / s2, (m01 + m10) / s2, 0.25 * s2, (m12 + m21) / s2], -1)
    s3 = torch.sqrt(torch.clamp(1.0 + m22 - m00 - m11, min=1e-12)) * 2
    q3 = torch.stack([(m10 - m01) / s3, (m02 + m20) / s3, (m12 + m21) / s3, 0.25 * s3], -1)
    c0 = (tr > 0)[..., None]
    c1 = ((m00 >= m11) & (m00 >= m22))[..., None]
    c2 = (m11 >= m22)[..., None]
    q = torch.where(c0, q0, torch.where(c1, q1, torch.where(c2, q2, q3)))
    q = quat_normalize(q)
    return torch.where(q[..., :1] < 0, -q, q)


def bodyz_yaw_to_quat(body_z: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """PX4 bodyzToAttitude (ENU/FLU version): attitude whose body z is `body_z` and whose heading
    (projection of body x on the horizontal plane) equals `yaw`."""
    y_c = torch.stack([-torch.sin(yaw), torch.cos(yaw), torch.zeros_like(yaw)], -1)
    body_x = torch.cross(y_c, body_z, dim=-1)
    # body_z vertical-ish always in flight; guard the degenerate case anyway
    body_x = body_x / body_x.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    body_y = torch.cross(body_z, body_x, dim=-1)
    R = torch.stack([body_x, body_y, body_z], dim=-1)      # columns
    return rotmat_to_quat(R)
