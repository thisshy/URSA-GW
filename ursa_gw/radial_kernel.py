"""Fused FP64 radial quadrature and monotone PCHIP evaluation."""

import math

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .post_newtonian import MTSUN
from .radial_grid import _grid


@triton.jit
def _pn_mesh(
    p,
    pn,
    f,
    lr,
    vr,
    orbital,
    radial,
    ecc_terms,
    er,
    output,
    N: tl.constexpr,
    F0: tl.constexpr,
    MTSUN_: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(1)
    p += batch * 11
    pn += batch * 16
    output += batch * 4 * N
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = i < N
    q = tl.load(p)
    e = tl.load(p + 1)
    mass = tl.load(p + 8)
    pn_scale = tl.full((), 3.141592653589793 * MTSUN_ * F0, tl.float64)
    third = tl.full((), 0.33333333333333333333333333, tl.float64)
    v0 = libdevice.pow(pn_scale * mass, third)
    logv = libdevice.log(v0)
    logratio = tl.load(lr + i, active, other=0)
    power = 1.0 / (v0 * v0 * v0 * v0 * v0)
    psi = tl.full((BLOCK,), 0.0, tl.float64)
    slope = tl.full((BLOCK,), 0.0, tl.float64)
    curvature = tl.full((BLOCK,), 0.0, tl.float64)
    for k in tl.static_range(8):
        exponent = (k - 5) / 3.0
        logarithmic = power * tl.load(pn + 8 + k)
        fixed = power * tl.load(pn + k) + logv * logarithmic
        term = fixed + logratio * logarithmic
        w = tl.load(orbital + i * 8 + k, active, other=0)
        psi += w * term
        slope += w * (term * exponent + logarithmic / 3.0)
        curvature += w * (
            exponent * (exponent - 1.0) * term + (2 * exponent - 1.0) * logarithmic / 3.0
        )
        power *= v0
    ecc = e * e
    initial_ecc = tl.load(pn) * libdevice.pow(v0, -5.0)
    for k in tl.static_range(4):
        term = 0.0
        ep = ecc
        for a in tl.static_range(4):
            term += ep * tl.load(ecc_terms + a * 4 + k)
            ep *= ecc
        value = term * initial_ecc * tl.load(radial + i * 4 + k, active, other=0)
        exponent = -(5.0 / 3.0 + (k + 1) * 19.0 / 9.0)
        psi += value
        slope += exponent * value
        curvature += exponent * (exponent - 1.0) * value
    x1 = q / (1.0 + q)
    x2 = 1.0 / (1.0 + q)
    chi = x1 * tl.load(p + 4) + x2 * tl.load(p + 7)
    delta = x1 * tl.load(p + 4) - x2 * tl.load(p + 7)
    eta = x1 * x2
    es = e * tl.load(er + i, active, other=0)
    v = v0 * tl.load(vr + i, active, other=0) / tl.sqrt(1.0 - es * es)
    v2 = v * v
    ratio = (
        1.0
        + 3.0 * v2
        + (-3.5 * chi - 0.5 * (x1 - x2) * delta) * v2 * v
        + (13.5 - 7.0 * eta + (12.75 - 6.5 * eta) * es * es) * v2 * v2
    )
    hz = tl.load(f + i, active, other=1.0)
    tl.store(output + i, slope / (tl.full((), 6.283185307179586, tl.float64) * hz), active)
    tl.store(output + N + i, (slope - psi) / 2.0, active)
    tl.store(output + 2 * N + i, 0.5 * curvature / ratio, active)
    tl.store(output + 3 * N + i, ratio, active)


@triton.jit
def _axis(f, mesh, i, N: tl.constexpr, ARM: tl.constexpr):
    value = tl.load(f + i)
    if ARM != 0:
        value = value * (1.0 + ARM / (2.0 * tl.load(mesh + 3 * N + i)))
    return value


@triton.jit
def _find(
    f, mesh, value, N: tl.constexpr, ARM: tl.constexpr, BLOCK: tl.constexpr, STEPS: tl.constexpr
):
    a = tl.full((BLOCK,), 0, tl.int32)
    b = tl.full((BLOCK,), N - 1, tl.int32)
    for _ in range(STEPS):
        m = (a + b) // 2
        x = _axis(f, mesh, m, N, ARM)
        a = tl.where(value >= x, m, a)
        b = tl.where(value >= x, b, m)
    return tl.minimum(a, N - 2)


@triton.jit
def _y(f, mesh, integral, i, N: tl.constexpr, WHICH: tl.constexpr, STEP: tl.constexpr):
    if WHICH == 0:
        return tl.load(f + i)
    if WHICH == 1:
        return tl.load(mesh + i)
    if WHICH == 2:
        return tl.load(mesh + N + i)
    cur = tl.load(mesh + 2 * N + i)
    first = tl.load(mesh + 2 * N)
    return tl.full((), 3.141592653589793, tl.float64) + tl.full((), STEP, tl.float64) * (
        tl.load(integral + i) - 0.5 * (cur + first)
    )


@triton.jit
def _endpoint(h0, h1, m0, m1):
    k = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
    not_sign = ((k <= 0) & (m0 > 0)) | ((k >= 0) & (m0 < 0)) | (m0 == 0)
    sign_change = ((m0 > 0) & (m1 <= 0)) | ((m0 < 0) & (m1 >= 0))
    return tl.where(not_sign, 0.0, tl.where(sign_change & (tl.abs(k) > 3 * tl.abs(m0)), 3 * m0, k))


@triton.jit
def _slopes(a, b, m, n):
    w1 = 2 * b + a
    w2 = b + 2 * a
    return tl.where(m * n > 0, (w1 + w2) * m * n / (w1 * n + w2 * m), 0.0)


@triton.jit
def _hermite(
    f,
    mesh,
    integral,
    at,
    i,
    N: tl.constexpr,
    ARM: tl.constexpr,
    WHICH: tl.constexpr,
    STEP: tl.constexpr,
):
    jm = tl.maximum(i - 1, 0)
    jp = tl.minimum(i + 2, N - 1)
    x0 = _axis(f, mesh, i, N, ARM)
    x1 = _axis(f, mesh, i + 1, N, ARM)
    xm = _axis(f, mesh, jm, N, ARM)
    xp = _axis(f, mesh, jp, N, ARM)
    y0 = _y(f, mesh, integral, i, N, WHICH, STEP)
    y1 = _y(f, mesh, integral, i + 1, N, WHICH, STEP)
    ym = _y(f, mesh, integral, jm, N, WHICH, STEP)
    yp = _y(f, mesh, integral, jp, N, WHICH, STEP)
    h = x1 - x0
    left = x0 - xm
    right = xp - x1
    dy = y1 - y0
    a = dy / h
    b = (y0 - ym) / left
    c = (yp - y1) / right
    k0 = h * tl.where(i == 0, _endpoint(h, right, a, c), _slopes(left, h, b, a))
    k1 = h * tl.where(i == N - 2, _endpoint(h, left, a, b), _slopes(h, right, a, c))
    z = (at - x0) / h
    return y0 + z * (k0 + z * (3.0 * dy - 2.0 * k0 - k1 + z * (k0 + k1 - 2.0 * dy)))


@triton.jit
def _sideband(
    p,
    f,
    mesh,
    integral,
    query,
    out,
    N: tl.constexpr,
    Q: tl.constexpr,
    STEP: tl.constexpr,
    ARM: tl.constexpr,
    BLOCK: tl.constexpr,
    STEPS: tl.constexpr,
):
    batch = tl.program_id(1)
    p += batch * 11
    mesh += batch * 4 * N
    integral += batch * N
    out += batch * Q * 6
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = i < Q
    at = tl.load(query + i, active, other=0.0)
    j = _find(f, mesh, at, N, 0, BLOCK, STEPS)
    t = _hermite(f, mesh, integral, at, j, N, 0, 1, STEP)
    l = _hermite(f, mesh, integral, at, j, N, 0, 2, STEP)
    k = _find(f, mesh, at, N, ARM, BLOCK, STEPS)
    star = _hermite(f, mesh, integral, at, k, N, ARM, 0, STEP)
    r = _find(f, mesh, star, N, 0, BLOCK, STEPS)
    related_t = _hermite(f, mesh, integral, star, r, N, 0, 1, STEP)
    related_l = _hermite(f, mesh, integral, star, r, N, 0, 2, STEP)
    a = _hermite(f, mesh, integral, star, r, N, 0, 3, STEP)
    phase = (
        tl.full((), 6.283185307179586, tl.float64) * at * (related_t - t)
        - 2.0 * (related_l - l)
        - ARM * a
    )
    inside = (
        (at >= _axis(f, mesh, 0, N, ARM))
        & (at <= _axis(f, mesh, N - 1, N, ARM))
        & (at >= tl.load(f))
        & (at <= tl.load(f + N - 1))
    )
    strength = tl.where(inside, tl.load(p + 1) * 5.0, 0.0)
    tl.store(
        out + 6 * i + 2 * (ARM + 1), tl.where(inside, strength * libdevice.cos(phase), 0.0), active
    )
    tl.store(
        out + 6 * i + 2 * (ARM + 1) + 1,
        tl.where(inside, -strength * libdevice.sin(phase), 0.0),
        active,
    )
    if ARM == -1:
        tl.store(out + 6 * i + 2, 1.0, active)
        tl.store(out + 6 * i + 3, 0.0, active)


class FusedDeviceRadialPhase:
    def __init__(self, frequency, f0, device):
        self.f0 = float(f0)
        self.nodes = 8193
        self.steps = math.ceil(math.log2(self.nodes))
        self.log_step = math.log(8) / (self.nodes - 1)
        f, _, lr, vr, op, _, rp, _, ct, er = _grid(self.f0, self.nodes)
        self.tables = tuple(
            torch.as_tensor(np.ascontiguousarray(x), device=device)
            for x in (f, lr, vr, op, rp, ct, er)
        )
        self.frequency = torch.as_tensor(frequency, dtype=torch.float64, device=device)

    def __call__(self, p, pn):
        n = self.nodes
        f, *rest = self.tables
        batch = len(p)
        mesh = torch.empty((batch, 4, n), device=p.device, dtype=torch.float64)
        block = 128
        _pn_mesh[(triton.cdiv(n, block), batch)](
            p, pn, f, *rest, mesh, n, self.f0, float(MTSUN), block, num_warps=4
        )
        integral = mesh[:, 2].cumsum(-1).contiguous()
        count = len(self.frequency)
        result = torch.empty((batch, count, 3, 2), device=p.device, dtype=torch.float64)
        for side in (-1, 1):
            _sideband[(triton.cdiv(count, block), batch)](
                p,
                f,
                mesh,
                integral,
                self.frequency,
                result,
                n,
                count,
                self.log_step,
                side,
                block,
                self.steps,
                num_warps=4,
            )
        return torch.view_as_complex(result)
