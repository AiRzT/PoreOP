"""Frozen PoreOP inference with continuous wall and soil pressure readouts."""

from pathlib import Path
from types import SimpleNamespace
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

from . import column, free_wall, grid, spline
from .queries import soil_grid

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
BASE = WEIGHTS / "column.pt"
NT, NY = 48, 41
R, H = 0.05, 0.58
THETAS = 2 * np.pi * np.arange(NT) / NT
YS = np.linspace(-0.6, 0.6, NY)
ORIGIN, STEP = np.array(spline.ORIGIN), np.array(spline.STEP)


class MatchedQuery:
    """Specialized fixed-column branch of the shared case query."""

    def __init__(self, engine, cid, row, field, grid_points):
        self.engine, self.cid, self.row, self.field, self.grid = (
            engine,
            cid,
            row,
            field,
            np.asarray(grid_points),
        )
        self.par = torch.tensor(
            [grid.controls(row)], device=self.engine.device, dtype=torch.float32
        )
        self.field_tensor = torch.as_tensor(
            field, device=self.engine.device, dtype=torch.float32
        ).reshape(1, 16, 20, 32)
        self.order = tuple(
            np.rint((self.grid - ORIGIN) / STEP - 0.5).astype(int).T[::-1]
        )
        self.mask = np.zeros(spline.SIZE, bool)
        self.mask[self.order] = True
        self.scalar = {}

    def _scalar(self, m):
        if m not in self.scalar:
            p, g = column.profile(self.field, self.row, self.grid)
            volume = np.zeros((4, *spline.SIZE), dtype=np.complex64)
            volume[(slice(None), *self.order)] = np.column_stack((p, g)).T
            with torch.inference_mode():
                features, _ = spline.encode(
                    self.field_tensor,
                    self.par,
                    torch.as_tensor(volume, device=self.engine.device)[None],
                    torch.as_tensor(self.mask, device=self.engine.device)[None],
                )
                with torch.autocast(self.engine.device.type, dtype=torch.bfloat16):
                    c = self.engine.heads[m](features.to(torch.bfloat16))
                geometry = {
                    k: t[None]
                    for k, t in free_wall.geometry(self.row, self.engine.device).items()
                }
                lattice = free_wall.lattice(self.engine.heads[m], c, **geometry)
                drift = lattice[0].cpu().numpy()[(slice(None), *self.order)].T
                coef = c[0].cpu().numpy()
            self.scalar[m] = (
                coef[0] + 1j * coef[1],
                (p + drift[:, 0], g + drift[:, 1:]),
            )
        return self.scalar[m]

    def _continuous(self, m, points):
        coef, lattice = self._scalar(m)
        if np.array_equal(self.grid, points):
            return lattice
        drift = free_wall.arbitrary(coef, points, self.row)
        p, g = column.profile(self.field, self.row, points)
        return p + drift[:, 0], g + drift[:, 1:]


def surface_points(row, r):
    t, y = np.meshgrid(THETAS, YS, indexing="ij")
    zc = H - 0.1 * float(row["burial_bD"])
    return np.column_stack(
        (r * np.cos(t.ravel()), y.ravel(), zc + r * np.sin(t.ravel()))
    )


def incidence(q, row):
    a = float(row["beta_rad"])
    return np.exp(
        -1j * float(row["kwave_m_inv"]) * (q[:, 0] * np.cos(a) + q[:, 1] * np.sin(a))
    )


def chart(q, row):
    dz = q[:, 2] - (H - 0.1 * float(row["burial_bD"]))
    angle = np.mod(np.arctan2(dz, q[:, 0]), 2 * np.pi)
    return angle, q[:, 1], np.hypot(dz, q[:, 0]) - R


def features(case):
    row = case.row
    field = case.field
    q = surface_points(row, R)
    t, y, gap = chart(q, row)
    raw = [
        np.cos(t),
        np.sin(t),
        np.cos(2 * t),
        np.sin(2 * t),
        y / 0.6,
        np.exp(-(0.6 - np.abs(y)) / 0.06),
        np.sign(y) * np.exp(-(0.6 - np.abs(y)) / 0.06),
    ]

    def add_complex(v):
        raw.extend((v.real, v.imag))

    # Local conductivity/attenuation sampled on concentric radial surfaces around the pipe.
    for r in (0.035, 0.05, 0.065, 0.085, 0.11, 0.15, 0.20):
        s = surface_points(row, r)
        dims = [
            s[:, 2] / (0.58 / 16) - 0.5,
            (s[:, 1] + 0.6) / (0.12 / 2) - 0.5,
            (s[:, 0] + 1) / (2 / 32) - 0.5,
        ]
        raw.append(map_coordinates(field, dims, order=1, mode="nearest") + 4.55)
        if r in (0.05, 0.085, 0.15):
            s[:, 2] = np.clip(s[:, 2], 0, H)
            p, g = column.profile(field, row, s)
            phase = incidence(s, row)
            add_complex(p / phase)
            add_complex(g[:, 2] / (phase * 12))
    for r in (0.05, 0.075, 0.11):
        s = surface_points(row, r)
        s[:, 2] = np.clip(s[:, 2], 0, H)
        p, g = case._continuous("seakan_free", s)
        phase = incidence(s, row)
        add_complex(p / phase)
        for component in range(3):
            add_complex(g[:, component] / (phase * 12))
    for value in (
        float(row["period_s"]),
        float(row["burial_bD"]),
        float(row["kwave_m_inv"]),
        np.sin(float(row["beta_rad"])),
        np.cos(float(row["beta_rad"])),
        float(field.mean()) + 4.55,
        float(field.std()),
    ):
        raw.append(np.full_like(t, value))
    return np.array(raw, dtype=np.float32).reshape(-1, NT, NY)


class Block(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.conv = nn.Conv2d(width, width, (3, 3), dilation=dilation)
        self.linear = nn.Conv2d(width, width, 1)
        self.dilation = dilation

    def forward(self, x):
        d = self.dilation
        z = F.pad(x, (d, d, 0, 0), mode="replicate")
        z = F.pad(z, (0, 0, d, d), mode="circular")
        return x + self.linear(F.silu(self.conv(z)))


class Harmonics(nn.Module):
    def __init__(self, nchannels, width=36, modes=12):
        super().__init__()
        self.input = nn.Conv2d(nchannels, width, 1)
        self.blocks = nn.Sequential(*[Block(width, d) for d in (1, 2, 4, 1, 2)])
        self.output = nn.Conv2d(width, 2, 1)
        self.modes = modes
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x):
        raw = self.output(self.blocks(F.silu(self.input(x)))) * 0.05
        f = torch.fft.rfft(raw.float(), dim=-2)
        keep = torch.arange(f.shape[-2], device=x.device) <= self.modes
        return torch.fft.irfft(f * keep[None, None, :, None], n=NT, dim=-2)


def context(case):
    zc = H - 0.1 * float(case.row["burial_bD"])
    # The material at nearby and far-field x-z sections is available before inference.
    xnodes = np.array([-0.7, -0.32, -0.16, -0.08, -0.025, 0.025, 0.08, 0.16, 0.32, 0.7])
    znodes = np.minimum(
        zc + np.array([-0.32, -0.18, -0.09, -0.04, 0, 0.04, 0.09, 0.16]), H - 1e-5
    )
    z0, x0, y0 = np.meshgrid(znodes, xnodes, YS, indexing="ij")
    coarse = np.array(
        [z0 / (H / 16) - 0.5, (y0 + 0.6) / 0.06 - 0.5, (x0 + 1) / 0.0625 - 0.5]
    )
    section = (
        map_coordinates(case.field, coarse, order=1, mode="nearest").reshape(-1, 1, NY)
        + 4.55
    )
    sec = np.broadcast_to(section, (len(section), NT, NY))
    p, g = case._scalar("seakan_free")[1]
    shape = case.mask.shape
    step = np.array([H / 32, 0.03, 0.03125])
    pressure = np.empty(shape, dtype=np.complex64)
    pressure[case.order] = p
    grad = np.empty((3, *shape), dtype=np.complex64)
    grad[(slice(None), *case.order)] = g.T
    fill = tuple(
        distance_transform_edt(~case.mask, return_distances=False, return_indices=True)
    )
    pressure = pressure[fill]
    grad = grad[(slice(None), *fill)]
    logk = (
        np.asarray(case.field, dtype=np.float32).repeat(2, 0).repeat(2, 1).repeat(2, 2)
    )
    k = 10 ** (logk + 4.55)
    # Conservative face flux using the harmonic conductivity on neighbouring soil cells.
    div = np.zeros(shape, dtype=np.complex64)
    for a in range(3):
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[a] = slice(0, -1)
        hi[a] = slice(1, None)
        lo, hi = tuple(lo), tuple(hi)
        face = (
            (2 * k[lo] * k[hi] / (k[lo] + k[hi]))
            * (pressure[hi] - pressure[lo])
            / step[a]
        )
        face *= case.mask[lo] & case.mask[hi]
        div[lo] += face / step[a]
        div[hi] -= face / step[a]
        for idx, sign in ((0, -1), (-1, 1)):
            end = [slice(None)] * 3
            end[a] = idx
            end = tuple(end)
            div[end] += sign * (k * grad[2 - a])[end] / step[a]
    # Demodulate before filtering so axial wave phase does not cancel in broad kernels.
    x = (np.arange(shape[2], dtype=np.float32) + 0.5) * step[2] - 1
    y = (np.arange(shape[1], dtype=np.float32) + 0.5) * step[1] - 0.6
    ang = float(case.row["beta_rad"])
    ph = np.exp(
        1j
        * float(case.row["kwave_m_inv"])
        * (x[None, :] * np.cos(ang) + y[:, None] * np.sin(ang))
    )
    channels = [logk + 4.55, np.log1p(k)]
    for v in (
        pressure,
        *[gi * 0.055 for gi in grad],
        np.clip(abs(div) * 0.004, 0, 12) * np.exp(1j * np.angle(div)),
    ):
        v = v * ph
        channels.extend((v.real, v.imag))
    raw = np.array(channels, dtype=np.float32)
    raw *= case.mask
    coords = {}
    for rad in (0.05, 0.10, 0.17):
        sites = surface_points(case.row, rad)
        coords[rad] = np.array(
            [
                sites[:, 2] / step[0] - 0.5,
                (sites[:, 1] + 0.6) / step[1] - 0.5,
                (sites[:, 0] + 1) / step[2] - 0.5,
            ]
        )
    extra = []
    for sig in (0.032, 0.075, 0.15):
        sigma = sig / step
        smooth = gaussian_filter(raw, (0, *sigma), mode="nearest", truncate=2.8)
        den = gaussian_filter(
            case.mask.astype(np.float32), sigma, mode="nearest", truncate=2.8
        ).clip(0.05)
        smooth /= den
        for rad in (0.05, 0.10, 0.17):
            for ch in smooth:
                extra.append(
                    map_coordinates(ch, coords[rad], order=1, mode="nearest").reshape(
                        NT, NY
                    )
                )
    return np.concatenate([sec, np.array(extra)], axis=0).astype(np.float32)


@lru_cache(maxsize=1)
def geometry_table():
    with np.load(WEIGHTS / "geometry_table.npz") as raw:
        return {k: raw[k] for k in raw}


def trace_features(case):
    lookup = geometry_table()
    b = float(case.row["burial_bD"])
    depths = lookup["burial"]
    if b < depths[0] - 1.0e-12 or b > depths[-1] + 1.0e-12:
        raise ValueError(
            "The calibrated burial interval is 0.80 to 1.45 pipe diameters"
        )
    hi = np.searchsorted(depths, b, side="right").clip(1, len(depths) - 1)
    lo = hi - 1
    frac = (b - depths[lo]) / (depths[hi] - depths[lo])
    p = case._scalar("seakan_free")[1][0]
    cube = np.zeros(spline.SIZE, dtype=np.complex64)
    cube[case.order] = p
    cube = cube.transpose(0, 2, 1).reshape(-1, spline.SIZE[1])
    wall = surface_points(case.row, R)
    native = case._continuous("seakan_free", wall)[0].reshape(NT, NY)
    demod = incidence(wall, case.row).reshape(NT, NY)
    results = []
    for left, right in ((0, 12), (12, 34), (34, 70)):
        surfaces = []
        for index in (lo, hi):
            j = lookup["indices"][index, :, left:right]
            w = lookup["weights"][index, :, left:right]
            surfaces.append(np.einsum("ac,acy->ay", w, cube[j]))
        interpolated = ((1 - frac) * surfaces[0] + frac * surfaces[1]) @ lookup[
            "trace_axis"
        ].T
        change = (interpolated - native) / demod
        results.extend((change.real, change.imag))
    return np.array(results, dtype=np.float32)


def interpolate(surface, points, row, modes, band):
    t, y, dist = chart(points, row)
    width = min(float(band), 0.1 * float(row["burial_bD"]) - R)
    u = np.clip(dist / width, 0, 1)
    active = u < 1
    change = np.zeros(len(points), dtype=np.complex128)
    if not active.any():
        return change
    xx = y[active]
    cell = np.searchsorted(YS, xx, side="right").clip(1, len(YS) - 1) - 1
    dx = xx - YS[cell]
    f = np.fft.fft(surface, axis=0) / NT
    # Fixed-grid polynomial coefficients, precomputed once for the cardinal basis.
    # Only small matrix products and Horner evaluation are used at deployment.
    coeff = np.einsum("qij,mj->mqi", geometry_table()["wall_axis"], f)
    vals = np.zeros(len(xx), dtype=np.complex128)
    for m in range(-modes, modes + 1):
        a, b, c, d = coeff[m][:, cell]
        vals += np.exp(1j * m * t[active]) * (((a * dx + b) * dx + c) * dx + d)
    wall = np.column_stack(
        (
            R * np.cos(t[active]),
            xx,
            H - 0.1 * float(row["burial_bD"]) + R * np.sin(t[active]),
        )
    )
    change[active] = (1 - u[active] ** 2) ** 3 * incidence(wall, row) * vals
    return change


def extract(case):
    p, g = case._scalar("seakan_free")[1]
    vol = np.zeros((4, *spline.SIZE), dtype=np.complex64)
    vol[(slice(None), *case.order)] = np.column_stack((p, g)).T
    x = case.field_tensor
    mask = torch.as_tensor(case.mask, device=case.engine.device)
    with torch.no_grad():
        features, _ = spline.encode(
            x,
            case.par,
            torch.as_tensor(vol, device=case.engine.device)[None],
            mask[None],
        )
        pp = torch.as_tensor(vol[0], device=case.engine.device)
        fine = (
            x[0].repeat_interleave(2, 0).repeat_interleave(2, 1).repeat_interleave(2, 2)
        )
        k = 10 ** (fine + 4.55)
        div = torch.zeros_like(pp)
        for axis, step in enumerate((0.58 / 32, 0.03, 0.03125)):
            lo = [slice(None)] * 3
            hi = [slice(None)] * 3
            lo[axis] = slice(0, -1)
            hi[axis] = slice(1, None)
            lo, hi = tuple(lo), tuple(hi)
            flux = (2 * k[lo] * k[hi] / (k[lo] + k[hi])) * (pp[hi] - pp[lo]) / (step**2)
            flux *= mask[lo] & mask[hi]
            div[lo] += flux
            div[hi] -= flux
            grad = torch.as_tensor(vol[3 - axis], device=case.engine.device)
            for idx, s in [(0, -1), (-1, 1)]:
                edge = [slice(None)] * 3
                edge[axis] = idx
                edge = tuple(edge)
                div[edge] += s * (k * grad)[edge] / step
        gx, gy, _ = grid.grid(case.engine.device)
        ang = case.par[:, 2, None, None, None]
        demod = torch.exp(
            1j * case.par[:, 3, None, None, None] * (gx * ang.cos() + gy * ang.sin())
        )
        forcing = div * demod
        add = torch.cat([forcing.real[:, None], forcing.imag[:, None]], 1)
        add = F.avg_pool3d(add, 2) * 0.002
        features = torch.cat([features, torch.asinh(add)], 1)
    return features[0], p


class BulkNet(nn.Module):
    def __init__(self, width=24):
        super().__init__()
        self.a = grid.residual_block(40, width)
        self.b = grid.residual_block(width, width + 8)
        self.c = grid.residual_block(width + 8, width + 16)
        self.upb = grid.residual_block(2 * width + 24, width + 8)
        self.upa = grid.residual_block(2 * width + 8, width)
        self.out = nn.Conv3d(width, 16, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        tap = torch.tensor([1 / 6, 2 / 3, 1 / 6])
        self.register_buffer(
            "kernel", torch.einsum("i,j,k->ijk", tap, tap, tap)[None, None]
        )

    def forward(self, inputs):
        a = self.a(inputs)
        b = self.b(F.avg_pool3d(a, 2))
        c = self.c(F.avg_pool3d(b, 2))
        b = self.upb(grid.join(c, b))
        a = self.upa(grid.join(b, a))
        bsz = len(a)
        values = 0.08 * self.out(a).float().reshape(bsz, 2, 2, 2, 2, 16, 20, 32)
        return values.permute(0, 1, 5, 2, 6, 3, 7, 4).reshape(bsz, 2, *spline.SIZE)

    def lattice(self, coef):
        n = len(coef)
        grid_values = F.conv3d(
            F.pad(
                coef.reshape(2 * n, 1, *spline.SIZE),
                (1, 1, 1, 1, 1, 1),
                mode="replicate",
            ),
            self.kernel,
        )
        return grid_values.reshape(n, 2, *spline.SIZE)


def arbitrary(coef, points, row):
    xyz = ((points - np.array(spline.ORIGIN)) / spline.STEP - 0.5).T[::-1]
    c = np.complex64(1j) * map_coordinates(
        coef[1], xyz, order=3, mode="nearest", prefilter=False
    )
    c += map_coordinates(coef[0], xyz, order=3, mode="nearest", prefilter=False)
    return c * incidence(points, row) * continuation_weight(points, row)


def parameters(field, row):
    return np.array(
        [
            float(row["period_s"]),
            float(row["burial_bD"]),
            abs(np.sin(float(row["beta_rad"]))),
            float(field.mean()),
            float(field.std()),
        ]
    )


def effective(coef, mean, std, field, row):
    if coef.ndim == 1:
        return coef
    pars = np.clip((parameters(field, row) - mean) / std, -3, 3)
    return np.r_[1.0, pars] @ coef


def columns(case, points, original=None, grid_value=None):
    q = case.grid
    p, g = case._scalar("seakan_free")[1]
    shape = case.mask.shape
    phase = incidence(q, case.row)
    nearest = tuple(
        distance_transform_edt(~case.mask, return_distances=False, return_indices=True)
    )

    def filled(values):
        dest = np.zeros(shape, dtype=np.complex64)
        dest[case.order] = values
        return dest[nearest]

    v = filled(p / phase)
    gz = filled((g[:, 2] * 0.055) / phase)
    k = np.asarray(case.field, dtype=np.float32).repeat(2, 0).repeat(2, 1).repeat(2, 2)
    mu = float(np.asarray(k)[case.mask].mean())
    anomaly = k - mu
    zz = (np.arange(32)[:, None, None] + 0.5) * (0.58 / 32)
    bed = (0.58 - zz) / 0.10
    layers = [
        v,
        v * (mu + 4.55),
        v * np.tanh(bed),
        gz,
        gz * (mu + 4.55),
        gz * np.tanh(bed),
        v * anomaly,
        gz * anomaly,
    ]
    for s in (1, 3):
        for axis in range(3):
            sig = tuple(s if a == axis else 0 for a in range(3))
            layers.append(v - gaussian_filter(v, sig, mode="nearest", truncate=3))
        smooth = gaussian_filter(k, s, mode="nearest", truncate=3)
        layers.extend(((k - smooth) * v, (k - smooth) * gz))
    # The previous and current smooth readouts of the same pressure field address
    # centre-to-corner transfer at subvoxel interfaces. All corrections are zero
    # with zero normal derivative on the impermeable wall.
    base = case._continuous("seakan_free", points)[0] if original is None else original
    cubic = grid_continuation(case, points) if grid_value is None else grid_value
    w = continuation_weight(points, case.row)
    bg = base + w * (cubic - base)
    xx = ((points - np.array(spline.ORIGIN)) / spline.STEP - 0.5).T[::-1]
    ph = incidence(points, case.row)

    def sample(col):
        return map_coordinates(col, xx, order=3, mode="nearest", prefilter=False) * ph

    # Stable cardinal cubic evaluation is C2 also at conductivity cell interfaces.
    vals = [w * (cubic - base), w * (sample(v) - cubic)]
    vals.extend(w * sample(a.astype(np.complex64)) for a in layers)
    return bg, np.column_stack(vals)


def engine(device):
    ck = torch.load(BASE, map_location="cpu", weights_only=True)
    assert not ck.get("spectral", False)
    net = spline.Coefficients(ck["width"]).to(device).eval().requires_grad_(False)
    net.load_state_dict(ck["state"])
    return SimpleNamespace(
        device=device, kind="column", heads={"seakan_free": net}, back=None
    )


def orient(field, row, queries, mirror):
    if not mirror:
        return field, row, queries
    return (
        np.ascontiguousarray(field[:, ::-1, :]),
        dict(row, beta_rad=-float(row["beta_rad"])),
        {name: pts * np.array([1.0, -1.0, 1.0]) for name, pts in queries.items()},
    )


def input_features(case):
    return np.concatenate([features(case), context(case)]).astype(np.float16)


def grid_continuation(case, points):
    # C2 cardinal interpolant of the *same* pressure at the native soil centres.
    # The analytic wall and mudline trace are restored in the adjacent collar.
    p = case._scalar("seakan_free")[1][0]
    vol = np.zeros(spline.SIZE, dtype=np.complex128)
    vol[case.order] = p / incidence(case.grid, case.row)
    closest = tuple(
        distance_transform_edt(~case.mask, return_distances=False, return_indices=True)
    )
    vol = vol[closest]
    # A ghost plane imposes the known demodulated sea-surface trace at z=H.
    extended = np.concatenate([vol, 2 - vol[-1:]], axis=0)
    xyz = ((points - np.array(spline.ORIGIN)) / spline.STEP - 0.5).T[::-1]
    return incidence(points, case.row) * map_coordinates(
        extended, xyz, order=3, mode="nearest", prefilter=True
    )


def continuation_weight(q, row):
    gap = (
        np.hypot(q[:, 0], q[:, 2] - 0.58 + 0.1 * float(row["burial_bD"])) - 0.05
    ).clip(0)
    return -np.expm1(-((gap / 0.040) ** 2)) * (-np.expm1(-(0.58 - q[:, 2]) / 0.025))


def grid_cell_weight(q, row):
    """Restore the analytic boundaries over one horizontal and half a vertical grid cell."""
    gap = (
        np.hypot(q[:, 0], q[:, 2] - 0.58 + 0.1 * float(row["burial_bD"])) - 0.05
    ).clip(0)
    return -np.expm1(-((gap / (2 / 64)) ** 2)) * (
        -np.expm1(-(0.58 - q[:, 2]) / (0.58 / 64))
    )


class Combined:
    def __init__(self, checkpoint, device):
        self.engine = engine(device)
        self.ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.mean, self.scale = self.ck["mean"].to(device), self.ck["scale"].to(device)
        self.net = (
            Harmonics(self.ck["channels"], self.ck["width"], self.ck["modes"])
            .to(device)
            .eval()
        )
        self.net.load_state_dict(self.ck["state"])
        self.bulk = None
        if "bulk_state" in self.ck:
            self.bulk = BulkNet().to(device).eval()
            self.bulk.load_state_dict(self.ck["bulk_state"])

    def __call__(self, field, row, queries):
        needed = {k: np.asarray(points) for k, points in queries.items()}
        totals = {}
        for mirror in range(2 if self.ck["projected"] else 1):
            fld, rr, q = orient(field, row, needed, mirror)
            case = MatchedQuery(
                self.engine, "input", rr, fld, soil_grid(rr["burial_bD"])
            )
            with torch.inference_mode():
                inputs = input_features(case)
                if self.ck.get("traces", False):
                    inputs = np.concatenate(
                        [inputs, trace_features(case).astype(np.float16)]
                    )
                x = torch.as_tensor(
                    inputs.astype(np.float32), device=self.engine.device
                )
                with torch.autocast(
                    self.engine.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.ck.get("amp", False),
                ):
                    rrout = (
                        self.net(((x - self.mean) / self.scale)[None])[0].cpu().numpy()
                    )
                if self.bulk is not None:
                    feat, _ = extract(case)
                    with torch.autocast(self.engine.device.type, dtype=torch.bfloat16):
                        coef = self.bulk(feat[None].to(torch.float16))[0].cpu().numpy()
            surface = rrout[0] + 1j * rrout[1]
            for k, points in q.items():
                p = case._continuous("seakan_free", points)[0]
                original = p
                cubic = None
                w = continuation_weight(points, rr)
                if self.ck.get("calibrated", False):
                    if w.max() > 1.0e-10:
                        cubic = grid_continuation(case, points)
                        p, basis = columns(case, points, original=p, grid_value=cubic)
                        coeff = effective(
                            self.ck["readout_coef"].numpy(),
                            self.ck["controls_mean"].numpy(),
                            self.ck["controls_std"].numpy(),
                            field,
                            row,
                        )
                        p = p + basis @ coeff
                elif self.ck.get("grid", False):
                    if w.max() > 1.0e-10:
                        cubic = grid_continuation(case, points)
                        p = p + w * (cubic - p)
                if self.ck.get("narrow", False) and cubic is not None:
                    p = p + (grid_cell_weight(points, rr) - w) * (cubic - original)
                result = p + interpolate(
                    surface, points, rr, self.ck["modes"], self.ck["band"]
                )
                if self.bulk is not None:
                    result += arbitrary(coef, points, rr)
                totals[k + "_p"] = totals.get(k + "_p", 0) + result
        return {k: v / (2 if self.ck["projected"] else 1) for k, v in totals.items()}


def load_model(device="cuda"):
    """Load both frozen stages of the PoreOP pressure predictor."""
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use a CPU or CUDA device.")
    if device.type == "cuda" and (
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError(
            "A CUDA GPU with bfloat16 support is required in CUDA mode; use --device cpu."
        )
    return Combined(WEIGHTS / "wall_and_soil.pt", device)
