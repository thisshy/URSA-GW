"""Device sampling and polarization fusion for the BNS postmerger signal."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _terminal(
    fft,
    index,
    weight,
    initial,
    angular,
    tail,
    out,
    N: tl.constexpr,
    FS: tl.constexpr,
    F: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(1)
    fft += batch * 2 * F
    tail += batch * 6
    out += batch * 2 * N
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = p < N
    a_real = tl.full((BLOCK,), 0.0, tl.float64)
    a_imag = tl.full((BLOCK,), 0.0, tl.float64)
    for k in tl.static_range(8):
        i = tl.load(index + 8 * p + k, mask, other=0)
        b = tl.load(weight + 8 * p + k, mask, other=0)
        a_real = a_real + b * tl.load(fft + 2 * i, mask, other=0)
        a_imag = a_imag + b * tl.load(fft + 2 * i + 1, mask, other=0)
    a = tl.load(initial + 2 * p, mask, other=0)
    b = tl.load(initial + 2 * p + 1, mask, other=0)
    rr = a_real * a - a_imag * b
    ri = a_real * b + a_imag * a
    count = tl.load(tail + 1)
    if count > 0:
        start = tl.load(tail)
        g = tl.load(tail + 2) / FS
        t = tl.load(angular + p, mask, other=0)
        z = (tl.load(tail + 3) - t) / FS
        eg = libdevice.exp(g)
        sz = libdevice.sin(0.5 * z)
        xr = libdevice.expm1(g) - 2.0 * eg * sz * sz
        xi = eg * libdevice.sin(z)
        gr = g * count
        if gr <= -39.0:
            yr = tl.full((BLOCK,), -1.0, tl.float64)
            yi = tl.full((BLOCK,), 0.0, tl.float64)
        else:
            u = z * count
            eg = libdevice.exp(gr)
            s = libdevice.sin(0.5 * u)
            yr = libdevice.expm1(gr) - 2.0 * eg * s * s
            yi = eg * libdevice.sin(u)
        length = xr * xr + xi * xi
        re = tl.where(length > 1e-30, (yr * xr + yi * xi) / length, count)
        im = tl.where(length > 1e-30, (yi * xr - yr * xi) / length, 0.0)
        c = libdevice.cos(t * start)
        s = -libdevice.sin(t * start)
        aa = tl.load(tail + 4) / FS
        amplitude_imag = tl.load(tail + 5) / FS
        br = aa * re - amplitude_imag * im
        bi = aa * im + amplitude_imag * re
        rr = rr + br * c - bi * s
        ri = ri + br * s + bi * c
    tl.store(out + 2 * p, rr, mask)
    tl.store(out + 2 * p + 1, ri, mask)


@triton.jit
def _project(
    early,
    terminal,
    frequency,
    blend,
    view,
    lag,
    phase,
    out,
    N: tl.constexpr,
    NT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(1)
    early += batch * 10 * N
    terminal += batch * 4 * NT
    view += batch * 10
    lag += batch
    phase += batch
    out += batch * 4 * N
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = p < N
    terminal_mask = mask & (p >= N - NT)
    angular = tl.load(frequency + p + N, mask, other=0)
    u = tl.load(blend + p + N, mask, other=0)
    dt = tl.load(lag)
    angle = tl.load(phase)
    a = tl.full((BLOCK,), 0.0, tl.float64)
    b = tl.full((BLOCK,), 0.0, tl.float64)
    c = tl.full((BLOCK,), 0.0, tl.float64)
    d = tl.full((BLOCK,), 0.0, tl.float64)
    cosine = libdevice.cos(angular * dt) * (1.0 - u)
    sine = libdevice.sin(angular * dt) * (1.0 - u)
    for m in tl.static_range(5):
        rot_r = libdevice.cos((m - 2) * angle * 0.5)
        rot_i = libdevice.sin((m - 2) * angle * 0.5)
        x = cosine * rot_r - sine * rot_i
        y = sine * rot_r + cosine * rot_i
        s = tl.load(early + 2 * (m * N + p), mask, other=0)
        r = tl.load(early + 2 * (m * N + p) + 1, mask, other=0)
        hr = s * x - r * y
        hi = s * y + r * x
        if m == 0:
            hr = hr + u * tl.load(terminal + 2 * (N - p - 1), terminal_mask, other=0)
            hi = hi - u * tl.load(terminal + 2 * (N - p - 1) + 1, terminal_mask, other=0)
        if m == 4:
            hr = hr + u * tl.load(terminal + 2 * (2 * NT - N + p), terminal_mask, other=0)
            hi = hi + u * tl.load(terminal + 2 * (2 * NT - N + p) + 1, terminal_mask, other=0)
        wr = tl.load(view + 2 * m)
        wi = tl.load(view + 2 * m + 1)
        mr = tl.load(view + 2 * (4 - m))
        mi = -tl.load(view + 2 * (4 - m) + 1)
        parity = 1.0 - 2.0 * (m % 2)
        a = a + hr * wr - hi * wi
        b = b + hr * wi + hi * wr
        c = c + parity * (hr * mr - hi * mi)
        d = d + parity * (hr * mi + hi * mr)
    tl.store(out + 2 * p, (a + c) / 2, mask)
    tl.store(out + 2 * p + 1, (b + d) / 2, mask)
    tl.store(out + 2 * (N + p), (d - b) / 2, mask)
    tl.store(out + 2 * (N + p) + 1, (a - c) / 2, mask)


def terminal_spectrum(fft, index, weight, initial, angular, tail, fs):
    n = len(angular)
    batch = 1 if fft.ndim == 1 else len(fft)
    out = torch.empty((*fft.shape[:-1], n, 2), device=angular.device, dtype=torch.float64)
    block = 128
    _terminal[(triton.cdiv(n, block), batch)](
        torch.view_as_real(fft),
        index,
        weight,
        initial.view(torch.float64),
        angular,
        tail,
        out,
        n,
        fs,
        fft.shape[-1],
        block,
        num_warps=4,
    )
    return torch.view_as_complex(out)


def project(early, terminal, frequency, blend, view, lag, phase):
    n = early.shape[-1]
    batch = 1 if early.ndim == 2 else len(early)
    out = torch.empty((*early.shape[:-2], 2, n, 2), device=early.device, dtype=torch.float64)
    block = 128
    _project[(triton.cdiv(n, block), batch)](
        early.view(torch.float64),
        terminal.view(torch.float64),
        frequency,
        blend,
        view.flatten().contiguous().view(torch.float64),
        lag,
        phase,
        out,
        n,
        terminal.shape[-1] // 2,
        block,
        num_warps=4,
    )
    return torch.view_as_complex(out)
