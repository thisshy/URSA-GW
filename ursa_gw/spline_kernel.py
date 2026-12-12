"""Fused FP64 spline normalization and three-channel radial inverse."""

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _store_complex(ptr, offset, r, i):
    tl.store(ptr + 2 * offset, r)
    tl.store(ptr + 2 * offset + 1, i)


@triton.jit
def _spline_constants(
    reference,
    phase,
    index,
    weight,
    norm,
    inverse,
    WIDTH: tl.constexpr,
    COUNT: tl.constexpr,
    LOW: tl.constexpr,
    WHITE: tl.constexpr,
    RS: tl.constexpr,
    PS: tl.constexpr,
):
    batch = tl.program_id(1)
    reference += batch * RS
    phase += batch * PS
    norm += batch * COUNT * (3 if LOW else 1)
    inverse += batch * COUNT * 18
    spline = tl.program_id(0)
    lane = tl.arange(0, WIDTH)
    f = tl.load(index + spline * WIDTH + lane)
    w = tl.load(weight + spline * WIDTH + lane)
    rr = tl.load(reference + 2 * f)
    ri = tl.load(reference + 2 * f + 1)
    energy = w * (rr * rr + ri * ri)
    base = tl.sum(energy, 0)
    middle = tl.maximum(tl.sqrt(base), 1e-100)
    if not LOW:
        tl.store(norm + spline, middle)
    else:
        # The middle radial carrier is identically one.
        left = tl.load(phase + 6 * f)
        left_i = tl.load(phase + 6 * f + 1)
        right = tl.load(phase + 6 * f + 4)
        right_i = tl.load(phase + 6 * f + 5)
        ll = tl.sum(energy * (left * left + left_i * left_i), 0)
        pp = tl.sum(energy * (right * right + right_i * right_i), 0)
        l = tl.maximum(tl.sqrt(ll), 1e-100)
        p = tl.maximum(tl.sqrt(pp), 1e-100)
        tl.store(norm + spline, l)
        tl.store(norm + spline + COUNT, middle)
        tl.store(norm + spline + 2 * COUNT, p)
        if WHITE:
            # Coordinates are permuted as [central, left, right].
            g10r = tl.sum(energy * left, 0) / (l * middle)
            g10i = -tl.sum(energy * left_i, 0) / (l * middle)
            g20r = tl.sum(energy * right, 0) / (p * middle)
            g20i = -tl.sum(energy * right_i, 0) / (p * middle)
            g21r = tl.sum(energy * (right * left + right_i * left_i), 0) / (p * l)
            g21i = tl.sum(energy * (right * left_i - right_i * left), 0) / (p * l)
            a = tl.sqrt(base / middle / middle + 1e-6)
            br, bi = g10r / a, g10i / a
            cr, ci = g20r / a, g20i / a
            d = tl.sqrt(ll / l / l + 1e-6 - br * br - bi * bi)
            er = (g21r - cr * br - ci * bi) / d
            ei = (g21i - ci * br + cr * bi) / d
            last = tl.sqrt(pp / p / p + 1e-6 - cr * cr - ci * ci - er * er - ei * ei)
            matrix = inverse + spline * 18
            _store_complex(matrix, 0, 1.0 / a, 0.0)
            _store_complex(matrix, 1, -br / (a * d), bi / (a * d))
            _store_complex(
                matrix,
                2,
                ((br * er - bi * ei) / d - cr) / (a * last),
                ((-br * ei - bi * er) / d + ci) / (a * last),
            )
            _store_complex(matrix, 3, 0.0, 0.0)
            _store_complex(matrix, 4, 1.0 / d, 0.0)
            _store_complex(matrix, 5, -er / (d * last), ei / (d * last))
            _store_complex(matrix, 6, 0.0, 0.0)
            _store_complex(matrix, 7, 0.0, 0.0)
            _store_complex(matrix, 8, 1.0 / last, 0.0)


class SplineConstants:
    def __init__(self, geometry, white):
        self.count = geometry.n
        self.white = white
        self.device = geometry.weights.device
        weights = geometry.weights.cpu().numpy()
        self.bands = {}
        for band in ("LF", "HF"):
            ids = getattr(geometry, band + "_ids").cpu().numpy()
            ix = getattr(geometry, band + "_support").cpu().numpy().reshape(-1)
            w = getattr(geometry, band + "_value").cpu().numpy() ** 2 * weights[ids, None]
            length = triton.next_power_of_2(int(np.bincount(ix, minlength=self.count).max()))
            take = np.zeros((self.count, length), np.int32)
            delta = np.zeros((self.count, length), np.float64)
            order = np.argsort(ix, kind="stable")
            i = ix[order]
            _, starts = np.unique(i, return_index=True)
            start = np.repeat(starts, np.diff(np.r_[starts, len(i)]))
            write = np.arange(len(i)) - start
            take[i, write] = order // 4
            delta[i, write] = w.flatten()[order]
            self.bands[band] = (
                torch.as_tensor(take, device=self.device),
                torch.as_tensor(delta, device=self.device),
                int(ids[0]),
            )

    def __call__(self, reference, phase):
        c = self.count
        batch = len(reference)
        inverse = (
            torch.empty((batch, c, 3, 3), device=self.device, dtype=torch.complex128)
            if self.white
            else None
        )
        norms = {}
        for band, (index, weights, start) in self.bands.items():
            low = band == "LF"
            norm = torch.empty((batch, 3 if low else 1, c), device=self.device, dtype=torch.float64)
            _spline_constants[(c, batch)](
                reference[:, start:].view(torch.float64),
                phase.view(torch.float64),
                index,
                weights,
                norm,
                norm if inverse is None else inverse.view(torch.float64),
                index.shape[-1],
                c,
                low,
                self.white and low,
                2 * reference.stride(0),
                2 * phase.stride(0),
                num_warps=4,
            )
            norms[band] = norm
        return norms, inverse


@triton.jit
def _fine_spline(
    coeff,
    ref,
    phase,
    output_index,
    support,
    weight,
    out,
    N: tl.constexpr,
    C: tl.constexpr,
    S: tl.constexpr,
    BLOCK: tl.constexpr,
):
    mode = tl.program_id(1)
    point = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = point < N
    x = tl.load(output_index + point, active, other=0)
    rr = tl.load(ref + 2 * x, active, other=0)
    ri = tl.load(ref + 2 * x + 1, active, other=0)
    real = tl.full((BLOCK,), 0.0, tl.float64)
    imag = tl.full((BLOCK,), 0.0, tl.float64)
    for channel in tl.static_range(C):
        if C == 1:
            pr = tl.full((BLOCK,), 1.0, tl.float64)
            pi = tl.full((BLOCK,), 0.0, tl.float64)
        else:
            pr = tl.load(phase + 2 * (point * C + channel), active, other=0)
            pi = tl.load(phase + 2 * (point * C + channel) + 1, active, other=0)
        xr = tl.full((BLOCK,), 0.0, tl.float64)
        xi = tl.full((BLOCK,), 0.0, tl.float64)
        for k in tl.static_range(4):
            j = tl.load(support + 4 * point + k, active, other=0)
            b = tl.load(weight + 4 * point + k, active, other=0)
            index = (mode * C + channel) * S + j
            xr = xr + b * tl.load(coeff + 2 * index, active, other=0)
            xi = xi + b * tl.load(coeff + 2 * index + 1, active, other=0)
        real = real + xr * pr - xi * pi
        imag = imag + xr * pi + xi * pr
    tl.store(out + 2 * (mode * N + point), real * rr - imag * ri, active)
    tl.store(out + 2 * (mode * N + point) + 1, real * ri + imag * rr, active)


def expand_fine_splines(coefficients, reference, phase, view):
    """Expand the four-support analytic correction for one query."""
    _, modes, channels, splines = coefficients.shape
    n = len(view["out"])
    out = torch.empty((1, modes, n, 2), device=reference.device, dtype=torch.float64)
    block = 128
    _fine_spline[(triton.cdiv(n, block), modes)](
        coefficients.contiguous().view(torch.float64),
        reference.view(torch.float64),
        phase.view(torch.float64),
        view["out"],
        view["support"],
        view["value"],
        out,
        n,
        channels,
        splines,
        block,
        num_warps=4,
    )
    return torch.view_as_complex(out)
