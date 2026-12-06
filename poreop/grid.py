"""Standalone permeability-conditioned multiscale 3-D pressure/gradient operator."""

import math
import torch
from torch import nn
from torch.nn import functional as F

SIZE = (32, 40, 64)
ORIGIN = (-1.0, -0.6, 0.0)
STEP = (2.0 / 64, 1.2 / 40, 0.58 / 32)


def controls(row):
    return [float(row[k]) for k in ("period_s", "burial_bD", "beta_rad", "kwave_m_inv")]


def grid(device, shape=SIZE):
    axes = [
        (torch.arange(n, device=device, dtype=torch.float32) + 0.5) * (n0 * ds / n)
        + origin
        for n, n0, ds, origin in zip(shape[::-1], SIZE[::-1], STEP, ORIGIN)
    ]
    z, y, x = torch.meshgrid(*axes[::-1], indexing="ij")
    return x, y, z


def neighbors(v):
    vals = []
    for axis in (3, 2, 1):
        ix = torch.arange(v.shape[axis], device=v.device)
        for offset in (-1, 1):
            vals.append(
                v.index_select(axis, (ix + offset).clamp(0, v.shape[axis] - 1)) - v
            )
    return vals


def physics(logk, par):
    """Raw nearest-voxel conductivity and a closed-form vertical attenuation feature."""
    t, b, beta, k = [v[:, None, None, None] for v in par.T]
    x, y, z = grid(logk.device, logk.shape[1:])
    zc = 0.58 - 0.1 * b
    rad = torch.hypot(x, z - zc)
    gap = rad - 0.05
    mask = gap > 0
    mu = (logk * mask).sum((1, 2, 3), keepdim=True) / mask.sum((1, 2, 3), keepdim=True)
    dev = logk - mu
    jumps = neighbors(logk)
    bed = 0.58 - z
    wavephase = k * (x * beta.cos() + y * beta.sin())
    prop = 10.0**logk
    storage = 0.396 * (1 / 1.95e9 + 0.001 / (1000 * 9.81 * 0.4)) + 1 / (
        2e7 * (1 - 0.32) / (1 - 2 * 0.32)
    )
    rate = torch.sqrt(
        torch.complex(
            k.square().expand_as(logk), (2 * math.pi / t) * 9810 * storage / prop
        )
    )
    optical = (rate.flip(1).cumsum(1).flip(1) - 0.5 * rate) * (0.58 / logk.shape[1])
    base = torch.exp(-optical)
    rz = rate * base
    feature = [
        dev,
        mu + 4.55,
        logk + 4.55,
        *jumps,
        x,
        y / 0.6,
        z / 0.58,
        (bed / 0.1).neg().exp(),
        torch.tanh(gap / 0.10),
        (-gap.abs() / 0.045).exp(),
        x / rad.clamp_min(0.015),
        (z - zc) / rad.clamp_min(0.015),
        (t - 1.5) * 3,
        (b - 1.1) * 3,
        beta.sin(),
        beta.cos(),
        k - 2.5,
        wavephase.sin(),
        wavephase.cos(),
        base.real,
        base.imag,
        0.035 * rz.real,
        0.035 * rz.imag,
        (-(1 - x.abs()) / 0.13).exp(),
        (-(0.6 - y.abs()) / 0.13).exp(),
    ]
    feat = torch.stack([a.expand_as(logk) for a in feature], 1)
    known = torch.stack(
        [base, -1j * k * beta.cos() * base, -1j * k * beta.sin() * base, rz], 1
    )
    return feat, known


def residual_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.GroupNorm(4, out_ch),
        nn.SiLU(),
        nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.GroupNorm(4, out_ch),
        nn.SiLU(),
    )


def join(low, high):
    return torch.cat(
        [
            F.interpolate(
                low, size=high.shape[2:], mode="trilinear", align_corners=False
            ),
            high,
        ],
        1,
    )
