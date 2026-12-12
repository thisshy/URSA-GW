"""Build the two convolution input fields and their scales from one reduction."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _band_energy(
    base,
    reference,
    weights,
    envelopes,
    partial,
    FULL: tl.constexpr,
    START: tl.constexpr,
    N: tl.constexpr,
    R: tl.constexpr,
    RS: tl.constexpr,
    B: tl.constexpr,
):
    batch = tl.program_id(1)
    base += batch * 10 * FULL
    reference += batch * RS
    envelopes += batch * N
    partial += batch * 3 * R
    tile = tl.program_id(0)
    i = tile * B + tl.arange(0, B)
    ok = i < N
    f = START + i
    energy = tl.full((B,), 0.0, tl.float64)
    for m in tl.static_range(5):
        j = 2 * (m * FULL + f)
        zr = tl.load(base + j, ok, other=0.0)
        zi = tl.load(base + j + 1, ok, other=0.0)
        energy += zr * zr + zi * zi
    rr = tl.load(reference + 2 * f, ok, other=0.0)
    ri = tl.load(reference + 2 * f + 1, ok, other=0.0)
    w = tl.load(weights + f, ok, other=0.0)
    tl.store(envelopes + i, energy, ok)
    tl.store(partial + 3 * tile, tl.sum(energy * w, 0))
    tl.store(partial + 3 * tile + 1, tl.sum((rr * rr + ri * ri) * w, 0))
    tl.store(partial + 3 * tile + 2, tl.sum(w, 0))


@triton.jit
def _band_inputs(
    p,
    base,
    reference,
    envelopes,
    partial,
    coordinate,
    mass_frequency,
    output,
    scale,
    FULL: tl.constexpr,
    START: tl.constexpr,
    N: tl.constexpr,
    R: tl.constexpr,
    RP: tl.constexpr,
    RS: tl.constexpr,
    B: tl.constexpr,
):
    batch = tl.program_id(1)
    p += batch * 11
    base += batch * 10 * FULL
    reference += batch * RS
    envelopes += batch * N
    partial += batch * 3 * R
    output += batch * 25 * N
    scale += batch
    tile = tl.program_id(0)
    i = tile * B + tl.arange(0, B)
    ok = i < N
    j = tl.arange(0, RP)
    tiny = tl.full((), 1.0e-300, tl.float64)
    minimum_amplitude = tl.full((), 1.0e-150, tl.float64)
    energy = tl.sum(tl.load(partial + 3 * j, j < R, other=0.0), 0)
    norm = tl.maximum(tiny, tl.sum(tl.load(partial + 3 * j + 1, j < R, other=0.0), 0))
    measure = tl.sum(tl.load(partial + 3 * j + 2, j < R, other=0.0), 0)
    e = tl.maximum(tiny, energy)
    local = tl.load(envelopes + i, ok, other=0.0)
    envelope = tl.sqrt(local + e / measure * 1.0e-10)
    f = START + i
    rr = tl.load(reference + 2 * f, ok, other=1.0)
    ri = tl.load(reference + 2 * f + 1, ok, other=0.0)
    reference_amp = tl.sqrt(rr * rr + ri * ri)
    denominator = tl.maximum(reference_amp, minimum_amplitude) * envelope
    amp = tl.maximum(reference_amp * tl.sqrt(e / norm), minimum_amplitude)
    log_amplitude = tl.minimum(12.0, tl.maximum(-12.0, libdevice.log(envelope / amp))) / 6.0
    mass = tl.load(p + 8)
    third = tl.full((), 1.0 / 3.0, tl.float64)
    v = tl.load(mass_frequency + i, ok, other=1.0) * libdevice.pow(mass, third)

    for k in tl.static_range(11):
        tl.store(output + 25 * i + k, tl.load(coordinate + 11 * i + k, ok, other=0.0), ok)
    tl.store(output + 25 * i + 11, v / 2, ok)
    tl.store(output + 25 * i + 12, v * v / 4, ok)
    tl.store(output + 25 * i + 13, libdevice.log(v) / 3, ok)
    for m in tl.static_range(5):
        x = 2 * (m * FULL + f)
        zr = tl.load(base + x, ok, other=0.0)
        zi = tl.load(base + x + 1, ok, other=0.0)
        tl.store(output + 25 * i + 14 + m, (zr * rr + zi * ri) / denominator, ok)
        tl.store(output + 25 * i + 19 + m, (zi * rr - zr * ri) / denominator, ok)
    tl.store(output + 25 * i + 24, log_amplitude, ok)
    if tile == 0:
        tl.store(scale, tl.sqrt(energy / norm))


class BandInputPlan:
    def __init__(self, field):
        self.full = len(field.absolute_frequency)
        self.bands = {}
        for band, ids in (("LF", field.LF_nodes), ("HF", field.HF_nodes)):
            start = int(ids[0])
            stop = int(ids[-1]) + 1
            frequency = field.absolute_frequency[start:stop]
            coordinate = field.frequency_features[start:stop].contiguous()
            mass = (torch.pi * 4.925490947641267e-6 * frequency).pow(1 / 3)
            self.bands[band] = (start, stop - start, coordinate, mass)

    def __call__(self, band, p, base, reference, weights):
        start, n, coordinate, mass = self.bands[band]
        device = base.device
        parts = triton.cdiv(n, 512)
        batch = len(p)
        stride = 2 * reference.stride(0)
        envelopes = torch.empty((batch, n), device=device, dtype=torch.float64)
        partial = torch.empty((batch, parts, 3), device=device, dtype=torch.float64)
        features = torch.empty((batch, n, 25), device=device, dtype=torch.float32)
        scale = torch.empty(batch, device=device, dtype=torch.float64)
        arrays = (base.view(torch.float64), reference.view(torch.float64))
        _band_energy[(parts, batch)](
            *arrays,
            weights,
            envelopes,
            partial,
            self.full,
            start,
            n,
            parts,
            stride,
            512,
            num_warps=4,
        )
        _band_inputs[(triton.cdiv(n, 128), batch)](
            p,
            *arrays,
            envelopes,
            partial,
            coordinate,
            mass,
            features,
            scale,
            self.full,
            start,
            n,
            parts,
            triton.next_power_of_2(parts),
            stride,
            128,
            num_warps=4,
        )
        return features, scale
