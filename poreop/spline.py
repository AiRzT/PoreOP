"""Material-conditioned cubic B-spline coefficients and pressure reconstruction."""

from itertools import product
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .grid import physics, grid, SIZE, STEP, ORIGIN, residual_block


class Coefficients(nn.Module):
    def __init__(self, width=24):
        super().__init__()
        self.local = residual_block(38, width)
        self.mid = residual_block(width, width + 8)
        self.deep = residual_block(width + 8, width + 16)
        self.up = residual_block(width * 2 + 24, width + 8)
        self.end = residual_block(width * 2 + 8, width)
        self.out = nn.Conv3d(width, 16, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        avg = torch.tensor([1 / 6, 2 / 3, 1 / 6], dtype=torch.float32)
        diff = torch.tensor([-0.5, 0, 0.5])
        kernels = []
        for axis in (-1, 2, 1, 0):  # channels value, d/dx, d/dy, d/dz
            taps = [diff / STEP[2 - j] if j == axis else avg for j in range(3)]
            kernels.append(torch.einsum("i,j,k->ijk", *taps))
        self.register_buffer("kernels", torch.stack(kernels)[:, None])

    def forward(self, x):
        a = self.local(x)
        b = self.mid(F.avg_pool3d(a, 2))
        c = self.deep(F.avg_pool3d(b, 2))
        up = lambda small, large: torch.cat(
            (
                F.interpolate(
                    small, size=large.shape[2:], mode="trilinear", align_corners=False
                ),
                large,
            ),
            1,
        )
        b = self.up(up(c, b))
        a = self.end(up(b, a))
        v = self.out(a).float()
        n, _, z, y, x = v.shape
        v = v.reshape(n, 2, 2, 2, 2, z, y, x).permute(0, 1, 5, 2, 6, 3, 7, 4)
        return v.reshape(n, 2, *SIZE)

    def lattice(self, coefs, envelopes):
        n = coefs.shape[0]
        fields = F.conv3d(
            F.pad(coefs.reshape(2 * n, 1, *SIZE), (1, 1, 1, 1, 1, 1), mode="replicate"),
            self.kernels,
        )
        fields = fields.reshape(n, 2, 4, *SIZE)
        v = torch.complex(fields[:, 0], fields[:, 1])
        return torch.cat(
            (
                envelopes[:, :1] * v[:, :1],
                envelopes[:, :1] * v[:, 1:] + envelopes[:, 1:] * v[:, :1],
            ),
            1,
        )


def envelope(x, y, z, par):
    b = par[:, 1, None, None, None]
    beta = par[:, 2, None, None, None]
    k = par[:, 3, None, None, None]
    zc = 0.58 - 0.1 * b
    rad = torch.hypot(x, z - zc).clamp_min(1e-6)
    phi = (rad - 0.05).clamp_min(0.0)
    # Both the value and its first derivative vanish on the pipe. At the mudline only the value vanishes.
    h = 0.018
    ex = torch.exp(-(phi / h).square())
    wall = 1 - ex
    dw = 2 * phi / h**2 * ex
    top = -torch.expm1(-(0.58 - z) / 0.055)
    dtop = -torch.exp(-(0.58 - z) / 0.055) / 0.055
    inc = torch.exp(-1j * k * (x * beta.cos() + y * beta.sin()))
    e = 0.20 * inc * top * wall
    return torch.stack(
        (
            e,
            0.20 * inc * top * dw * x / rad - 1j * k * beta.cos() * e,
            -1j * k * beta.sin() * e,
            0.20 * inc * (top * dw * (z - zc) / rad + dtop * wall),
        ),
        1,
    )


def encode(field, par, base, mask):
    f, _ = physics(field, par)
    x, y, z = grid(field.device)
    phase = torch.exp(
        1j
        * par[:, 3, None, None, None]
        * (
            x * par[:, 2, None, None, None].cos()
            + y * par[:, 2, None, None, None].sin()
        )
    )
    factor = f.new_tensor([1, 3, 3, 14])[None, :, None, None, None]
    v = base * phase[:, None] / factor
    denom = F.avg_pool3d(mask[:, None].float(), 2).clamp_min(0.125)
    design = torch.cat((f, F.avg_pool3d(torch.cat((v.real, v.imag), 1), 2) / denom), 1)
    return design, envelope(x, y, z, par)


def continuous(coef, xyz):
    """Exact value and xyz derivatives of the same cardinal cubic used on the lattice."""
    u = (xyz - np.array(ORIGIN)) / STEP - 0.5
    base = np.floor(u).astype(int)
    t = u - base
    b = np.stack(
        (
            (1 - t) ** 3 / 6,
            (3 * t**3 - 6 * t**2 + 4) / 6,
            (-3 * t**3 + 3 * t**2 + 3 * t + 1) / 6,
            t**3 / 6,
        ),
        2,
    )
    db = (
        np.stack(
            (
                -((1 - t) ** 2) / 2,
                (3 * t * t - 4 * t) / 2,
                (-3 * t * t + 2 * t + 1) / 2,
                t * t / 2,
            ),
            2,
        )
        / np.array(STEP)[None, :, None]
    )
    v = np.zeros((len(xyz), 4), np.complex128)
    for ox, oy, oz in product(range(4), repeat=3):
        ix = np.clip(base[:, 0] + ox - 1, 0, 63)
        iy = np.clip(base[:, 1] + oy - 1, 0, 39)
        iz = np.clip(base[:, 2] + oz - 1, 0, 31)
        c = coef[iz, iy, ix]
        bx, by, bz = b[:, 0, ox], b[:, 1, oy], b[:, 2, oz]
        v[:, 0] += c * bx * by * bz
        v[:, 1] += c * db[:, 0, ox] * by * bz
        v[:, 2] += c * bx * db[:, 1, oy] * bz
        v[:, 3] += c * bx * by * db[:, 2, oz]
    return v
