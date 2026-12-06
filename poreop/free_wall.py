"""Free wall correction evaluated through the radial map."""

import numpy as np
import torch
from . import spline as base
from .grid import SIZE, STEP, ORIGIN

D, R, H = 0.10, 0.05, 0.58


def warp(q, row):
    """Return mapped xyz and the xz block of its Jacobian in physical metres."""
    zc = H - D * float(row["burial_bD"])
    delta = min(0.06 * H, 0.5 * (H - zc - R), 0.5 * (zc - R), 0.5 * (1.0 - R))
    radial = q[:, [0, 2]] - [0.0, zc]
    radius = np.linalg.norm(radial, axis=1)
    phi = radius - R
    # Extend through the cylinder by a constant-in-radius trace; inside points are masked.
    s = np.clip(phi / delta, 0, 1)
    rhat = R + delta * s**2 * (3 - 3 * s + s**2)
    dr = s * (6 - 9 * s + 4 * s**2)
    rhat = np.where(phi >= delta, radius, rhat)
    n = radial / np.maximum(radius[:, None], 1.0e-12)
    tang = rhat / np.maximum(radius, 1.0e-12)
    jac = tang[:, None, None] * np.eye(2) + (dr - tang)[:, None, None] * (
        n[:, :, None] * n[:, None, :]
    )
    mapped = q.copy()
    mapped[:, [0, 2]] = n * rhat[:, None] + [0.0, zc]
    outside = phi >= delta
    jac[outside] = np.eye(2)
    mapped[outside] = q[outside]
    return mapped, jac, (phi >= -1e-10) & (~outside)


def envelope(mapped, jac, row):
    x, y, z = mapped.T
    beta, kw = float(row["beta_rad"]), float(row["kwave_m_inv"])
    phase = 0.2 * np.exp(-1j * kw * (x * np.cos(beta) + y * np.sin(beta)))
    top = -np.expm1(-(H - z) / 0.055)
    e = phase * top
    grad = np.array(
        [
            -1j * kw * np.cos(beta) * e,
            -1j * kw * np.sin(beta) * e,
            -phase * np.exp(-(H - z) / 0.055) / 0.055,
        ]
    ).T
    grad[:, [0, 2]] = np.einsum("ni,nij->nj", grad[:, [0, 2]], jac)
    return np.column_stack((e, grad))


def basis(u, spacing):
    base_index = np.floor(u).astype(int)
    t = u - base_index
    b = (
        np.stack(
            (
                (1 - t) ** 3,
                3 * t**3 - 6 * t**2 + 4,
                -3 * t**3 + 3 * t**2 + 3 * t + 1,
                t**3,
            ),
            axis=1,
        )
        / 6
    )
    db = (
        np.stack(
            (
                -((1 - t) ** 2) / 2,
                (3 * t * t - 4 * t) / 2,
                (-3 * t * t + 2 * t + 1) / 2,
                t * t / 2,
            ),
            axis=1,
        )
        / spacing
    )
    return base_index[:, None] + np.arange(-1, 3), b, db


def geometry(row, device="cpu"):
    # Column indices (z,x); one 2D stencil applies to all 40 axial positions.
    axes = [
        (np.arange(n) + 0.5) * ds + org for n, ds, org in zip(SIZE[::-1], STEP, ORIGIN)
    ]
    z, y, x = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    xyz = np.stack((x, y, z), axis=-1)
    q = xyz[:, 0, :, :].reshape(-1, 3)
    mapped, jac, near = warp(q, row)
    take = np.flatnonzero(near)
    zc = H - D * float(row["burial_bD"])
    dummy = np.argmin(np.hypot(q[:, 0], q[:, 2] - zc))
    assert np.hypot(q[dummy, 0], q[dummy, 2] - zc) < R and len(take) < 64
    take = np.pad(take, (0, 64 - len(take)), constant_values=dummy)
    mx = mapped[take]
    ix, bx, dx = basis((mx[:, 0] - ORIGIN[0]) / STEP[0] - 0.5, STEP[0])
    iz, bz, dz = basis((mx[:, 2] - ORIGIN[2]) / STEP[2] - 0.5, STEP[2])
    ids = (
        np.clip(iz, 0, 31)[:, :, None] * 64 + np.clip(ix, 0, 63)[:, None, :]
    ).reshape(-1, 16)
    w = bz[:, :, None] * bx[:, None, :]
    wx = bz[:, :, None] * dx[:, None, :]
    wz = dz[:, :, None] * bx[:, None, :]
    J = jac[take]
    gx = wx * J[:, 0, 0, None, None] + wz * J[:, 1, 0, None, None]
    gz = wx * J[:, 0, 1, None, None] + wz * J[:, 1, 1, None, None]
    weights = np.stack((w, gx, gz), axis=1).reshape(64, 3, 16)
    full = np.broadcast_to(mapped.reshape(32, 1, 64, 3), xyz.shape).copy()
    full[:, :, :, 1] = xyz[:, :, :, 1]
    jac3 = np.broadcast_to(jac.reshape(32, 1, 64, 2, 2), (32, 40, 64, 2, 2))
    env = envelope(full.reshape(-1, 3), jac3.reshape(-1, 2, 2), row).T.reshape(4, *SIZE)
    return {
        k: torch.as_tensor(a, device=device)
        for k, a in {
            "columns": take,
            "neighbors": ids,
            "weights": weights.astype(np.float32),
            "e": np.ascontiguousarray(env.astype(np.complex64)),
        }.items()
    }


def lattice(net, c, e, columns, neighbors, weights):
    # Most query centres are unaffected by the map and use the fast cardinal-grid operator.
    standard = net.lattice(c, e)
    batch = len(c)
    coef = c.permute(0, 1, 2, 4, 3).reshape(batch, 2, 32 * 64, 40)
    sel = neighbors.reshape(batch, 1, -1, 1).expand(-1, 2, -1, 40)
    stencils = torch.gather(coef, 2, sel).reshape(batch, 2, 64, 16, 40)
    vals = torch.einsum("bclky,bldk->bcldy", stencils, weights)
    left = torch.cat((vals[..., :1], vals[..., :-1]), dim=-1)
    right = torch.cat((vals[..., 1:], vals[..., -1:]), dim=-1)
    smooth = (left + 4 * vals + right) / 6
    dy = (right[:, :, :, 0] - left[:, :, :, 0]) / (2 * STEP[1])
    comp = torch.stack(
        (smooth[:, :, :, 0], smooth[:, :, :, 1], dy, smooth[:, :, :, 2]), dim=2
    )
    v = torch.complex(comp[:, 0], comp[:, 1])
    to_cols = lambda t: t.permute(0, 1, 2, 4, 3).reshape(batch, 4, 32 * 64, 40)
    idx = columns[:, None, :, None].expand(-1, 4, -1, 40)
    env = torch.gather(to_cols(e), 2, idx)
    delta = torch.cat(
        (env[:, :1] * v[:, :1], env[:, :1] * v[:, 1:] + env[:, 1:] * v[:, :1]), dim=1
    )
    out = torch.scatter(to_cols(standard), 2, idx, delta)
    return out.reshape(batch, 4, 32, 64, 40).permute(0, 1, 2, 4, 3)


def arbitrary(coefficient, q, row):
    mapped, jac, _ = warp(np.asarray(q, dtype=float), row)
    value = base.continuous(coefficient, mapped)
    value[:, [1, 3]] = np.einsum("ni,nij->nj", value[:, [1, 3]], jac)
    env = envelope(mapped, jac, row)
    return np.column_stack(
        (env[:, 0] * value[:, 0], env[:, :1] * value[:, 1:] + env[:, 1:] * value[:, :1])
    )
