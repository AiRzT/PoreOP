"""Continuous column-wise attenuation and its physical-coordinate gradient."""

import numpy as np

from .free_wall import H, warp


def profile(field, row, points):
    xyz, jac, _ = warp(np.asarray(points, dtype=np.float64), row)
    x, y, z = xyz.T
    field = np.asarray(field, dtype=np.float64).reshape(16, 20, 32)
    nz, ny, nx = field.shape
    dx, dy, dz = 2 / nx, 1.2 / ny, H / nz
    wave = float(row["kwave_m_inv"])
    angle = float(row["beta_rad"])
    storage = 0.396 * (1 / 1.95e9 + 0.001 / (1000 * 9.81 * 0.4)) + 1 / (
        2e7 * (1 - 0.32) / (1 - 2 * 0.32)
    )
    rate = np.sqrt(
        wave**2 + 1j * (2 * np.pi / float(row["period_s"])) * 9810 * storage / 10**field
    )
    upper = np.zeros((nz + 1, ny, nx), dtype=rate.dtype)
    upper[:-1] = np.cumsum(rate[::-1], axis=0)[::-1] * dz
    iz = np.clip(np.floor(z / dz).astype(int), 0, nz - 1)

    def bracket(u, n):
        i = np.floor(u).astype(int)
        return np.clip(i, 0, n - 1), np.clip(i + 1, 0, n - 1), u - i

    ix, jx, a = bracket((x + 1) / dx - 0.5, nx)
    iy, jy, b = bracket((y + 0.6) / dy - 0.5, ny)

    def layer(i, j):
        local = rate[iz, j, i]
        return upper[iz + 1, j, i] + ((iz + 1) * dz - z) * local, local

    v00, r00 = layer(ix, iy)
    v10, r10 = layer(jx, iy)
    v01, r01 = layer(ix, jy)
    v11, r11 = layer(jx, jy)

    def bilinear(v00, v10, v01, v11):
        return (1 - b) * ((1 - a) * v00 + a * v10) + b * ((1 - a) * v01 + a * v11)

    optical = bilinear(v00, v10, v01, v11)
    ox = ((1 - b) * (v10 - v00) + b * (v11 - v01)) / dx
    oy = ((1 - a) * (v01 - v00) + a * (v11 - v10)) / dy
    slope = bilinear(r00, r10, r01, r11)
    p = np.exp(-optical - 1j * wave * (x * np.cos(angle) + y * np.sin(angle)))
    g = (
        np.column_stack(
            (-ox - 1j * wave * np.cos(angle), -oy - 1j * wave * np.sin(angle), slope)
        )
        * p[:, None]
    )
    g[:, [0, 2]] = np.einsum("ni,nij->nj", g[:, [0, 2]], jac)
    return p, g
