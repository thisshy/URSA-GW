"""Interpolate the carrier-demodulated full waveform and restore its carrier."""

import torch
import triton
import triton.language as tl


@triton.jit
def _interpolate(
    modes,
    coarse,
    reference,
    indices,
    weights,
    output,
    NC: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    RS: tl.constexpr,
    CS: tl.constexpr,
    B: tl.constexpr,
):
    batch = tl.program_id(2)
    modes += batch * 10 * NC
    coarse += batch * CS
    reference += batch * RS
    output += batch * 10 * N
    f = tl.program_id(0) * B + tl.arange(0, B)
    m = tl.program_id(1)
    valid = f < N
    r = tl.full((B,), 0.0, tl.float64)
    i = tl.full((B,), 0.0, tl.float64)
    for k in tl.static_range(K):
        j = tl.load(indices + k * N + f, valid, other=0)
        w = tl.load(weights + k * N + f, valid, other=0.0)
        cr = tl.load(coarse + 2 * j, valid, other=1.0)
        ci = tl.load(coarse + 2 * j + 1, valid, other=0.0)
        a_real = tl.load(modes + 2 * (m * NC + j), valid, other=0.0)
        a_imag = tl.load(modes + 2 * (m * NC + j) + 1, valid, other=0.0)
        factor = w / tl.maximum(cr * cr + ci * ci, 1.0e-300)
        r += factor * (a_real * cr + a_imag * ci)
        i += factor * (a_imag * cr - a_real * ci)
    rr = tl.load(reference + 2 * f, valid, other=0.0)
    ri = tl.load(reference + 2 * f + 1, valid, other=0.0)
    tl.store(output + 2 * (m * N + f), r * rr - i * ri, valid)
    tl.store(output + 2 * (m * N + f) + 1, i * rr + r * ri, valid)


def interpolate_modes(modes, coarse, reference, indices, weights):
    nc, n = coarse.shape[-1], reference.shape[-1]
    batch = len(modes)
    output = torch.empty((batch, 5, n), device=modes.device, dtype=modes.dtype)
    _interpolate[(triton.cdiv(n, 128), 5, batch)](
        modes.view(torch.float64),
        coarse.view(torch.float64),
        reference.view(torch.float64),
        indices,
        weights,
        output.view(torch.float64),
        nc,
        n,
        indices.shape[0],
        2 * reference.stride(0),
        2 * coarse.stride(0),
        128,
        num_warps=4,
    )
    return output
