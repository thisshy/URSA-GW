"""Apply both spline corrections on the full grid after one PCA decode."""

import torch
import triton
import triton.language as tl


@triton.jit
def _energy(
    base, output, FULL: tl.constexpr, START: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr
):
    batch = tl.program_id(1)
    base += batch * 10 * FULL
    output += batch * N
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = p < N
    ene = tl.full((BLOCK,), 0.0, tl.float64)
    for mode in tl.static_range(5):
        x = 2 * (mode * FULL + START + p)
        re = tl.load(base + x, mask, other=0)
        im = tl.load(base + x + 1, mask, other=0)
        ene = ene + re * re + im * im
    tl.store(output + p, ene, mask)


@triton.jit
def _coarse_spline_norm(
    energy,
    phase,
    mapping,
    weighted,
    out,
    N: tl.constexpr,
    C: tl.constexpr,
    ES: tl.constexpr,
    PS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(2)
    energy += batch * ES
    phase += batch * PS
    out += batch * C * 16
    j = tl.program_id(0)
    c = tl.program_id(1)
    p = tl.arange(0, BLOCK)
    x = tl.load(mapping + p, p < N, other=0)
    y = tl.load(energy + x, p < N, other=0)
    val = tl.load(weighted + j * N + p, p < N, other=0)
    if C == 3:
        re = tl.load(phase + 2 * (x * C + c), p < N, other=0)
        im = tl.load(phase + 2 * (x * C + c) + 1, p < N, other=0)
        y = y * (re * re + im * im)
    result = tl.maximum(tl.sqrt(tl.sum(y * val, 0)), 1.0e-100)
    tl.store(out + c * 16 + j, result)


@triton.jit
def _fine_coeff(
    coeff,
    p,
    normalizer,
    inverse,
    out,
    SPLINES: tl.constexpr,
    C: tl.constexpr,
    WHITE: tl.constexpr,
    CS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(1)
    coeff += batch * CS
    p += batch * 11
    normalizer += batch * C * SPLINES
    inverse += batch * SPLINES * 18
    out += batch * 10 * C * SPLINES
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mode = i // (C * SPLINES)
    channel = (i // SPLINES) % C
    knot = i % SPLINES
    n = 5 * C * SPLINES
    active = i < n
    coarse_spline = 20 * C * 16
    half = 10 * C * SPLINES
    part = ((mode * 2 + 1) * C + channel) * SPLINES + knot
    factor = tl.full((BLOCK,), 1.0, tl.float64)
    if C == 3:
        e = tl.load(p + 1) * 5.0
        factor = tl.where(channel == 1, 1.0, e)
    re = tl.load(coeff + coarse_spline + part, active, other=0) * factor
    im = tl.load(coeff + coarse_spline + half + part, active, other=0) * factor
    if WHITE:
        row = tl.where(channel == 0, 1, tl.where(channel == 1, 0, 2))
        for col in tl.static_range(3):
            mapped = 1 if col == 0 else 0 if col == 1 else 2
            offset = ((mode * 2 + 1) * C + col) * SPLINES + knot
            w = 1.0 if col == 1 else e
            wr = tl.load(coeff + coarse_spline + 2 * half + offset, active, other=0) * w
            wi = tl.load(coeff + coarse_spline + 3 * half + offset, active, other=0) * w
            entry = 2 * (knot * C * C + row * C + mapped)
            ir = tl.load(inverse + entry, active, other=0)
            ii = tl.load(inverse + entry + 1, active, other=0)
            re += tl.where(factor != 0.0, wr * ir - wi * ii, 0.0)
            im += tl.where(factor != 0.0, wi * ir + wr * ii, 0.0)
    scale = tl.load(normalizer + channel * SPLINES + knot, active, other=1.0)
    tl.store(out + 2 * i, re / scale, active)
    tl.store(out + 2 * i + 1, im / scale, active)


@triton.jit
def _update(
    base,
    ref,
    phase,
    energy,
    coeff,
    fine,
    norm,
    coarse_spline_ids,
    coarse_spline_weight,
    ids,
    weights,
    FULL: tl.constexpr,
    START: tl.constexpr,
    N: tl.constexpr,
    SPLINES: tl.constexpr,
    C: tl.constexpr,
    CS: tl.constexpr,
    PS: tl.constexpr,
    RS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(2)
    base += batch * 10 * FULL
    ref += batch * RS
    phase += batch * PS
    energy += batch * N
    coeff += batch * CS
    fine += batch * 10 * C * SPLINES
    norm += batch * C * 16
    f = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mode = tl.program_id(1)
    ok = f < N
    ldr = tl.full((BLOCK,), 0.0, tl.float64)
    ldi = tl.full((BLOCK,), 0.0, tl.float64)
    fdr = tl.full((BLOCK,), 0.0, tl.float64)
    fdi = tl.full((BLOCK,), 0.0, tl.float64)
    for c in tl.static_range(C):
        a_real = tl.full((BLOCK,), 0.0, tl.float64)
        a_imag = tl.full((BLOCK,), 0.0, tl.float64)
        br = tl.full((BLOCK,), 0.0, tl.float64)
        bi = tl.full((BLOCK,), 0.0, tl.float64)
        for j in tl.static_range(4):
            lk = tl.load(coarse_spline_ids + 4 * f + j, ok, other=0)
            lw = tl.load(coarse_spline_weight + 4 * f + j, ok, other=0)
            denom = tl.load(norm + c * 16 + lk, ok, other=1.0)
            shift = ((2 * mode + 1) * C + c) * 16 + lk
            a_real += tl.load(coeff + shift, ok, other=0) * (lw / denom)
            a_imag += tl.load(coeff + 10 * C * 16 + shift, ok, other=0) * (lw / denom)
            fk = tl.load(ids + 4 * f + j, ok, other=0)
            fw = tl.load(weights + 4 * f + j, ok, other=0)
            offset = 2 * ((mode * C + c) * SPLINES + fk)
            br += fw * tl.load(fine + offset, ok, other=0)
            bi += fw * tl.load(fine + offset + 1, ok, other=0)
        if C == 3:
            pr = tl.load(phase + 2 * (f * C + c), ok, other=0)
            pi = tl.load(phase + 2 * (f * C + c) + 1, ok, other=0)
            ldr += a_real * pr - a_imag * pi
            ldi += a_real * pi + a_imag * pr
            fdr += br * pr - bi * pi
            fdi += br * pi + bi * pr
        else:
            ldr += a_real
            ldi += a_imag
            fdr += br
            fdi += bi
    rr = tl.load(ref + 2 * (START + f), ok, other=0.0)
    ri = tl.load(ref + 2 * (START + f) + 1, ok, other=0.0)
    ratio = tl.sqrt(tl.load(energy + f, ok, other=0.0)) / tl.maximum(
        tl.sqrt(rr * rr + ri * ri), 1.0e-300
    )
    d_re = ldr * ratio + fdr
    d_im = ldi * ratio + fdi
    address = 2 * (mode * FULL + START + f)
    hr = tl.load(base + address, ok, other=0.0)
    hi = tl.load(base + address + 1, ok, other=0.0)
    tl.store(base + address, hr + d_re * rr - d_im * ri, ok)
    tl.store(base + address + 1, hi + d_re * ri + d_im * rr, ok)


class FusedFullBase:
    def __init__(self, model, key="full", decode=None):
        self.decode = model.decoder.decode if decode is None else decode
        self.whiten = model.coordinate != "raw"
        self.key = key
        self.f = len(model.frequency if key == "full" else model.coarse_frequency)
        self.splines = model.geometry.n
        self.inputs = []
        native = model.native_dense_recovery
        for band in ("LF", "HF"):
            g = model.geometry.views[key][band]
            nc = model.geometry.views["full" if native else "coarse"][band]
            c = 3 if band == "LF" else 1
            start = int(g["out"][0])
            stop = int(g["out"][-1]) + 1
            assert stop - start == len(g["out"])
            r = (
                model.geometry.weights[nc["native"]]
                if native
                else model.geometry.coarse_weights[nc["out"]]
            )
            weighted = (nc["coarse_spline"].T.square() * r[None]).contiguous()
            coarse_spline_values, coarse_spline_ids = g["coarse_spline"].topk(k=4, dim=-1)
            mapping = (nc["native"] - start if key == "full" else nc["out"] - start).int()
            self.inputs.append(
                (
                    band,
                    c,
                    start,
                    stop - start,
                    mapping,
                    weighted,
                    coarse_spline_ids.int().contiguous(),
                    coarse_spline_values.contiguous(),
                    g["support"].int().contiguous(),
                    g["value"].contiguous(),
                )
            )

    def __call__(self, p, values, context):
        core, *coefficients = values
        ref = context["ref_" + self.key]
        phase = context["phase_" + self.key].contiguous().view(torch.float64)
        base = self.decode(core, ref, self.key).contiguous()
        raw = base.view(torch.float64)
        batch = len(p)
        for coef, (band, c, start, n, mapping, weighted, li, lv, si, sv) in zip(
            coefficients, self.inputs, strict=True
        ):
            energy = torch.empty((batch, n), device=p.device, dtype=torch.float64)
            coarse_spline = torch.empty((batch, c, 16), device=p.device, dtype=torch.float64)
            fine = torch.empty((batch, 5, c, self.splines, 2), device=p.device, dtype=torch.float64)
            inverse = context.get("white")
            white = band == "LF" and self.whiten
            _energy[(triton.cdiv(n, 128), batch)](raw, energy, self.f, start, n, 128, num_warps=4)
            norm_count = len(mapping)
            _coarse_spline_norm[(16, c, batch)](
                energy,
                phase,
                mapping,
                weighted,
                coarse_spline,
                norm_count,
                c,
                n,
                phase.stride(0),
                triton.next_power_of_2(norm_count),
                num_warps=8,
            )
            _fine_coeff[(triton.cdiv(5 * c * self.splines, 128), batch)](
                coef,
                p,
                context["norm_" + band],
                inverse.contiguous().view(torch.float64) if white else fine,
                fine,
                self.splines,
                c,
                white,
                coef.stride(0),
                128,
                num_warps=4,
            )
            _update[(triton.cdiv(n, 128), 5, batch)](
                raw,
                ref.view(torch.float64),
                phase,
                energy,
                coef,
                fine,
                coarse_spline,
                li,
                lv,
                si,
                sv,
                self.f,
                start,
                n,
                self.splines,
                c,
                coef.stride(0),
                phase.stride(0),
                2 * ref.stride(0),
                128,
                num_warps=4,
            )
        return base
