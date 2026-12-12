"""Restore conditional residual fields directly on the original frequency grid."""

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _coefficient(
    output,
    indices,
    weights,
    row,
    col,
    valid,
    N: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    SUPPORT: tl.constexpr,
):
    if SUPPORT:
        value = tl.full(row.shape, 0.0, tl.float64)
        for k in tl.static_range(SUPPORT):
            source = tl.load(indices + k * N + row, valid, other=0)
            weight = tl.load(weights + k * N + row, valid, other=0.0)
            value += weight * tl.load(output + col * S0 + source * S1, valid, other=0.0)
    else:
        value = tl.load(output + col * S0 + row * S1, valid, other=0.0).to(tl.float64)
    return value


@triton.jit
def _residual(
    output,
    indices,
    weights,
    blend,
    ref_scale,
    phase,
    index,
    m,
    valid,
    br,
    bi,
    rr,
    ri,
    energy,
    N: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    SUPPORT: tl.constexpr,
    LF: tl.constexpr,
    FLOOR: tl.constexpr,
):
    window = tl.load(blend + index, valid, other=0.0)
    a = _coefficient(output, indices, weights, index, m, valid, N, S0, S1, SUPPORT)
    t = _coefficient(output, indices, weights, index, 5 + m, valid, N, S0, S1, SUPPORT)
    enhancement = libdevice.exp(4.0 * libdevice.tanh(a / 4.0) * window)
    angle = t * window
    scale_re = enhancement * libdevice.cos(angle) - 1.0
    scale_im = enhancement * libdevice.sin(angle)
    dr = br * scale_re - bi * scale_im
    di = br * scale_im + bi * scale_re
    scale = tl.load(ref_scale).to(tl.float64)
    if LF:
        a_real = tl.full(index.shape, 0.0, tl.float64)
        a_imag = tl.full(index.shape, 0.0, tl.float64)
        for k in tl.static_range(3):
            cr = _coefficient(
                output, indices, weights, index, 10 + 5 * k + m, valid, N, S0, S1, SUPPORT
            )
            ci = _coefficient(
                output, indices, weights, index, 25 + 5 * k + m, valid, N, S0, S1, SUPPORT
            )
            pr = tl.load(phase + 2 * (3 * index + k), valid, other=0.0)
            pi = tl.load(phase + 2 * (3 * index + k) + 1, valid, other=0.0)
            a_real += cr * pr - ci * pi
            a_imag += cr * pi + ci * pr
        window *= scale
    else:
        a_real = _coefficient(output, indices, weights, index, 10 + m, valid, N, S0, S1, SUPPORT)
        a_imag = _coefficient(output, indices, weights, index, 15 + m, valid, N, S0, S1, SUPPORT)
        magnitude = tl.sqrt(rr * rr + ri * ri)
        floor = tl.full((), FLOOR, tl.float64) * scale * magnitude
        window *= tl.sqrt(energy + floor * floor) / tl.maximum(magnitude, 1.0e-150)
    return dr + window * (a_real * rr - a_imag * ri), di + window * (a_real * ri + a_imag * rr)


@triton.jit
def _restore(
    base,
    reference,
    phase,
    low,
    high,
    low_index,
    low_weight,
    high_index,
    high_weight,
    low_blend,
    high_blend,
    low_scale,
    high_scale,
    anchor,
    result,
    N: tl.constexpr,
    NL: tl.constexpr,
    NH: tl.constexpr,
    HSTART: tl.constexpr,
    LS0: tl.constexpr,
    LS1: tl.constexpr,
    HS0: tl.constexpr,
    HS1: tl.constexpr,
    KL: tl.constexpr,
    KH: tl.constexpr,
    FLOOR: tl.constexpr,
    RS: tl.constexpr,
    PS: tl.constexpr,
    XL: tl.constexpr,
    XH: tl.constexpr,
    A: tl.constexpr,
    B: tl.constexpr,
):
    batch = tl.program_id(2)
    base += batch * 10 * N
    reference += batch * RS
    phase += batch * PS
    low += batch * XL
    high += batch * XH
    low_scale += batch
    high_scale += batch
    anchor += batch * A
    result += batch * 10 * N
    f = tl.program_id(0) * B + tl.arange(0, B)
    m = tl.program_id(1)
    valid = f < N
    row = 2 * (m * N + f)
    br = tl.load(base + row, valid, other=0.0)
    bi = tl.load(base + row + 1, valid, other=0.0)
    rr = tl.load(reference + 2 * f, valid, other=0.0)
    ri = tl.load(reference + 2 * f + 1, valid, other=0.0)
    re, im = br, bi
    if tl.program_id(0) * B < NL:
        dr, di = _residual(
            low,
            low_index,
            low_weight,
            low_blend,
            low_scale,
            phase,
            f,
            m,
            f < NL,
            br,
            bi,
            rr,
            ri,
            0.0,
            NL,
            LS0,
            LS1,
            KL,
            True,
            FLOOR,
        )
        re += tl.where(f < NL, dr, 0.0)
        im += tl.where(f < NL, di, 0.0)
    if (tl.program_id(0) + 1) * B > HSTART:
        hf = valid & (f >= HSTART)
        energy = tl.full((B,), 0.0, tl.float64)
        for k in tl.static_range(5):
            wr = tl.load(base + 2 * (k * N + f), hf, other=0.0)
            wi = tl.load(base + 2 * (k * N + f) + 1, hf, other=0.0)
            energy += wr * wr + wi * wi
        dr, di = _residual(
            high,
            high_index,
            high_weight,
            high_blend,
            high_scale,
            phase,
            f - HSTART,
            m,
            hf,
            br,
            bi,
            rr,
            ri,
            energy,
            NH,
            HS0,
            HS1,
            KH,
            False,
            FLOOR,
        )
        re += tl.where(hf, dr, 0.0)
        im += tl.where(hf, di, 0.0)
    a_real = tl.load(anchor).to(tl.float64)
    a_imag = -tl.load(anchor + 1).to(tl.float64)
    norm = tl.maximum(tl.sqrt(a_real * a_real + a_imag * a_imag), 1.0e-12)
    tl.store(result + row, (re * a_real - im * a_imag) / norm, valid)
    tl.store(result + row + 1, (re * a_imag + im * a_real) / norm, valid)


@triton.jit
def _polarize(modes, weights, output, N: tl.constexpr, B: tl.constexpr):
    batch = tl.program_id(1)
    modes += batch * 10 * N
    weights += batch * 10
    output += batch * 4 * N
    f = tl.program_id(0) * B + tl.arange(0, B)
    hp_r = tl.full((B,), 0.0, tl.float64)
    hp_i = tl.full((B,), 0.0, tl.float64)
    hc_r = tl.full((B,), 0.0, tl.float64)
    hc_i = tl.full((B,), 0.0, tl.float64)
    for m in tl.static_range(5):
        wr = tl.load(weights + 2 * m)
        wi = tl.load(weights + 2 * m + 1)
        s = 1.0 if m % 2 == 0 else -1.0
        mr = tl.load(weights + 2 * (4 - m)) * s
        mi = -tl.load(weights + 2 * (4 - m) + 1) * s
        zr = tl.load(modes + 2 * (m * N + f), f < N, other=0.0)
        zi = tl.load(modes + 2 * (m * N + f) + 1, f < N, other=0.0)
        hp_r += (wr + mr) * zr - (wi + mi) * zi
        hp_i += (wr + mr) * zi + (wi + mi) * zr
        hc_r += (mi - wi) * zr + (mr - wr) * zi
        hc_i += (mi - wi) * zi + (wr - mr) * zr
    tl.store(output + 2 * f, 0.5 * hp_r, f < N)
    tl.store(output + 2 * f + 1, 0.5 * hp_i, f < N)
    tl.store(output + 2 * (N + f), 0.5 * hc_r, f < N)
    tl.store(output + 2 * (N + f) + 1, 0.5 * hc_i, f < N)


class FusedFieldOutput:
    def __init__(self, model, key="full"):
        d = model.geometry.weights.device
        f = model.frequency if key == "full" else model.coarse_frequency
        f0 = model.geometry.f0
        self.interpolate = (
            key == "full" and not model.native_dense_recovery and len(model.selected) != len(f)
        )
        low = 0.5 * (1 + np.cos(np.pi * np.clip(f / f0 - 3.5, 0.0, 1.0)))
        self.n = len(f)
        self.nl = int(np.count_nonzero(f < 4.5 * f0))
        self.hs = int(np.count_nonzero(f <= 3.5 * f0))
        self.floor = model.field.hf_additive_floor
        self.low_blend = torch.as_tensor(low[: self.nl], device=d)
        self.high_blend = torch.as_tensor(1 - low[self.hs :], device=d)
        self.plans = []
        for band in ("LF", "HF"):
            near, weight = model.plans[band]
            self.plans.append((near.T.int().contiguous(), weight.T.contiguous()))

    def __call__(self, core, base, reference, phase, outputs, scales):
        low, high = (outputs[band] for band in ("LF", "HF"))
        result = torch.empty_like(base)
        block = 128
        _restore[(triton.cdiv(self.n, block), 5, len(core))](
            base.view(torch.float64),
            reference.view(torch.float64),
            phase.view(torch.float64),
            low,
            high,
            self.plans[0][0],
            self.plans[0][1],
            self.plans[1][0],
            self.plans[1][1],
            self.low_blend,
            self.high_blend,
            scales["LF"],
            scales["HF"],
            core[:, -2:],
            result.view(torch.float64),
            self.n,
            self.nl,
            self.n - self.hs,
            self.hs,
            low.stride(1),
            low.stride(2),
            high.stride(1),
            high.stride(2),
            self.plans[0][0].shape[0] if self.interpolate else 0,
            self.plans[1][0].shape[0] if self.interpolate else 0,
            self.floor,
            2 * reference.stride(0),
            2 * phase.stride(0),
            low.stride(0),
            high.stride(0),
            core.stride(0),
            block,
            num_warps=4,
        )
        return result


def project_modes(modes, weights):
    n = modes.shape[-1]
    batch = len(modes)
    shape = (2, n) if weights.ndim == 1 else (batch, 2, n)
    output = torch.empty(shape, device=modes.device, dtype=modes.dtype)
    _polarize[(triton.cdiv(n, 128), batch)](
        modes.view(torch.float64),
        weights.view(torch.float64),
        output.view(torch.float64),
        n,
        128,
        num_warps=4,
    )
    return output
