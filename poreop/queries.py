"""Benchmark sampling, controls and cylindrical pressure integration."""

import numpy as np


def soil_grid(burial):
    axes = [
        lo + (np.arange(n) + 0.5) * span / n
        for lo, span, n in ((-1.0, 2.0, 64), (-0.6, 1.2, 40), (0.0, 0.58, 32))
    ]
    x, y, z = np.meshgrid(*axes, indexing="ij")
    keep = np.hypot(x, z - (0.58 - 0.1 * burial)) > 0.05
    return np.column_stack((x[keep], y[keep], z[keep]))


def physical_row(log10k, row):
    """Exclude run identifiers, lens labels, response files and other metadata from inference."""
    control = {
        key: float(row[key])
        for key in ("period_s", "burial_bD", "beta_rad", "kwave_m_inv")
    }
    z = (np.arange(16) + 0.5) * 0.58 / 16
    x = (np.arange(32) + 0.5) * 2 / 32 - 1
    zc = 0.58 - 0.1 * control["burial_bD"]
    soil = np.hypot(z[:, None] - zc, x[None, :]) > 0.05
    control["mu_log10k"] = round(
        float(np.asarray(log10k, dtype=float).mean(1)[soil].mean()), 6
    )
    return control


def evaluation_sites(burial):
    """Wall angular/axial midpoints and the staggered interior lattice used in the paper."""
    nt, ny = 128, 32
    centre_z = 0.58 - 0.1 * burial
    theta = 2 * np.pi * (np.arange(nt) + 0.5) / nt
    axial = -0.6 + 1.2 * (np.arange(ny) + 0.5) / ny
    th, y = np.meshgrid(theta, axial, indexing="ij")
    wall = np.column_stack(
        (0.05 * np.cos(th.ravel()), y.ravel(), centre_z + 0.05 * np.sin(th.ravel()))
    )
    axes = [
        origin + np.arange(1, count) * dx
        for origin, count, dx in zip(
            (-1.0, -0.6, 0.0), (64, 40, 32), (2.0 / 64, 1.2 / 40, 0.58 / 32)
        )
    ]
    xx, yy, zz = np.meshgrid(*axes, indexing="ij")
    soil = np.hypot(xx, zz - centre_z) > 0.05
    return {"wall": wall, "staggered": np.column_stack((xx[soil], yy[soil], zz[soil]))}


def pressure_loads(wall_pressure, wall_points, burial):
    """Integrate complex normalized pressure on the 128-by-32 cylindrical midpoint grid."""
    nt, ny = 128, 32
    radius, length = 0.05, 1.2
    centre_z = 0.58 - 0.1 * burial
    normals = (
        np.column_stack(
            (
                wall_points[:, 0],
                np.zeros(len(wall_points)),
                wall_points[:, 2] - centre_z,
            )
        )
        / radius
    )
    traction = -wall_pressure[:, None] * normals
    section = 2 * np.pi * radius * traction.reshape(nt, ny, 3).mean(axis=0)
    total = section.sum(axis=0) * (length / ny)
    return {
        "section_y_m": wall_points[:ny, 1],
        "section_load_over_P0_m": section,
        "segment_force_over_P0_m2": total,
        "mean_load_over_P0_m": total / length,
    }
