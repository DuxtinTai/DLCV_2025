# Minimal roma substitute implementing the few features required by HW4.
# Provides quaternion utilities and a weighted rigid registration helper.

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch

_EPS = 1e-9


def _normalize_quaternion(quat: torch.Tensor) -> torch.Tensor:
    norm = torch.linalg.norm(quat, dim=-1, keepdim=True).clamp_min(_EPS)
    return quat / norm


def unitquat_to_rotmat(quat: torch.Tensor) -> torch.Tensor:
    """
    Convert normalized quaternions (..., 4) -> rotation matrices (..., 3, 3).
    Accepts non-normalized quaternions and normalizes internally.
    """
    q = _normalize_quaternion(quat)
    x, y, z, w = q.unbind(-1)

    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    xz = x * z
    yz = y * z
    wx = w * x
    wy = w * y
    wz = w * z

    m00 = 1 - 2 * (yy + zz)
    m01 = 2 * (xy - wz)
    m02 = 2 * (xz + wy)
    m10 = 2 * (xy + wz)
    m11 = 1 - 2 * (xx + zz)
    m12 = 2 * (yz - wx)
    m20 = 2 * (xz - wy)
    m21 = 2 * (yz + wx)
    m22 = 1 - 2 * (xx + yy)

    row0 = torch.stack((m00, m01, m02), dim=-1)
    row1 = torch.stack((m10, m11, m12), dim=-1)
    row2 = torch.stack((m20, m21, m22), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def rotmat_to_unitquat(rotm: torch.Tensor) -> torch.Tensor:
    """
    Rotation matrix (..., 3, 3) -> quaternion (..., 4) with XYZW order.
    Implementation mirrors the standard Shoemake method with numerical guards.
    """
    if rotm.shape[-2:] != (3, 3):
        raise ValueError("rotmat_to_unitquat expects (..., 3, 3) tensors.")

    m00 = rotm[..., 0, 0]
    m11 = rotm[..., 1, 1]
    m22 = rotm[..., 2, 2]
    trace = m00 + m11 + m22

    def _stack(a, b, c, d):
        return torch.stack((a, b, c, d), dim=-1)

    cond = trace > 0
    quat = torch.empty(rotm.shape[:-2] + (4,), dtype=rotm.dtype, device=rotm.device)

    if cond.any():
        t = trace[cond]
        s = torch.sqrt(t + 1.0) * 2.0
        qw = 0.25 * s
        qx = (rotm[..., 2, 1][cond] - rotm[..., 1, 2][cond]) / s
        qy = (rotm[..., 0, 2][cond] - rotm[..., 2, 0][cond]) / s
        qz = (rotm[..., 1, 0][cond] - rotm[..., 0, 1][cond]) / s
        quat[cond] = _stack(qx, qy, qz, qw)

    mask = (~cond) & (m00 > torch.maximum(m11, m22))
    if mask.any():
        s = torch.sqrt(1.0 + m00[mask] - m11[mask] - m22[mask]) * 2.0
        qw = (rotm[..., 2, 1][mask] - rotm[..., 1, 2][mask]) / s
        qx = 0.25 * s
        qy = (rotm[..., 0, 1][mask] + rotm[..., 1, 0][mask]) / s
        qz = (rotm[..., 0, 2][mask] + rotm[..., 2, 0][mask]) / s
        quat[mask] = _stack(qx, qy, qz, qw)

    mask = (~cond) & (~mask) & (m11 > m22)
    if mask.any():
        s = torch.sqrt(1.0 + m11[mask] - m00[mask] - m22[mask]) * 2.0
        qw = (rotm[..., 0, 2][mask] - rotm[..., 2, 0][mask]) / s
        qx = (rotm[..., 0, 1][mask] + rotm[..., 1, 0][mask]) / s
        qy = 0.25 * s
        qz = (rotm[..., 1, 2][mask] + rotm[..., 2, 1][mask]) / s
        quat[mask] = _stack(qx, qy, qz, qw)

    mask = ~(cond | ((m00 > torch.maximum(m11, m22)) | (m11 > m22)))
    if mask.any():
        s = torch.sqrt(1.0 + m22[mask] - m00[mask] - m11[mask]) * 2.0
        qw = (rotm[..., 1, 0][mask] - rotm[..., 0, 1][mask]) / s
        qx = (rotm[..., 0, 2][mask] + rotm[..., 2, 0][mask]) / s
        qy = (rotm[..., 1, 2][mask] + rotm[..., 2, 1][mask]) / s
        qz = 0.25 * s
        quat[mask] = _stack(qx, qy, qz, qw)

    return _normalize_quaternion(quat)


def rotmat_geodesic_distance(r1: torch.Tensor, r2: torch.Tensor) -> torch.Tensor:
    """
    Geodesic distance between rotation matrices (in radians).
    """
    rel = r1.transpose(-1, -2) @ r2
    cos_theta = ((torch.diagonal(rel, dim1=-2, dim2=-1).sum(dim=-1) - 1.0) / 2.0).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return torch.acos(cos_theta)


@dataclass
class RigidUnitQuat:
    quat: torch.Tensor
    translation: torch.Tensor

    def normalize(self) -> "RigidUnitQuat":
        self.quat = _normalize_quaternion(self.quat)
        return self

    def to_homogeneous(self) -> torch.Tensor:
        rot = unitquat_to_rotmat(self.quat)
        batch_shape = rot.shape[:-2]
        t = self.translation
        if t.dim() == rot.dim() - 1:
            t = t.unsqueeze(-1)
        elif t.dim() == rot.dim():
            pass
        else:
            raise ValueError("Unexpected translation shape.")
        mat = torch.zeros(batch_shape + (4, 4), dtype=rot.dtype, device=rot.device)
        mat[..., :3, :3] = rot
        mat[..., :3, 3:4] = t
        mat[..., 3, 3] = 1.0
        return mat


def rigid_points_registration(
    src: torch.Tensor,
    dst: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
    compute_scaling: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Weighted Procrustes alignment between src and dst (both N x 3).
    Returns rotation matrix, translation vector, and scale.
    """
    if src.shape != dst.shape:
        raise ValueError("Point sets must share shape.")
    if src.ndim != 2 or src.size(-1) != 3:
        raise ValueError("Points must be shaped (N, 3).")

    device = src.device
    dtype = src.dtype

    if weights is None:
        weights = torch.ones(src.shape[0], device=device, dtype=dtype)
    weights = weights.reshape(-1, 1)
    wsum = weights.sum().clamp_min(_EPS)
    wnorm = weights / wsum

    mu_src = (wnorm * src).sum(dim=0)
    mu_dst = (wnorm * dst).sum(dim=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    cov = (wnorm * src_c).T @ dst_c
    U, S, Vt = torch.linalg.svd(cov, full_matrices=True)
    R = Vt @ U.T
    if torch.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt @ U.T

    if compute_scaling:
        var_src = (wnorm.squeeze(-1) * (src_c * src_c).sum(dim=1)).sum().clamp_min(_EPS)
        scale = S.sum() / var_src
    else:
        scale = torch.tensor(1.0, device=device, dtype=dtype)

    T = mu_dst - scale * (R @ mu_src)
    return R, T, scale
