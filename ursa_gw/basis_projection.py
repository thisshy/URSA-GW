"""Pack frozen one-query weights and retain only consumed fine-spline rows."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn


def pack_half_linears(model):
    fine = {
        id(layer)
        for head in (*model.lf, model.hf)
        for layer in (
            head.fine_projection,
            *head.extra_fine_projections,
            *head.deep_fine_projections,
        )
    }
    stages = (
        model.core,
        *model.lf,
        model.hf,
        model.field.encoder,
        model.field.stem,
        model.field.film,
        model.field.hf_film,
    )

    def packed_linear(layer):
        weight = layer.weight.detach()
        bias = layer.bias.detach() if layer.bias is not None else None
        indices = None
        if id(layer) in fine:
            indices = torch.arange(len(weight), device=weight.device).reshape(2, 5, 2, -1)
            indices = indices[:, :, 1].reshape(-1).contiguous()
            weight = weight.index_select(0, indices)
            if bias is not None:
                bias = bias.index_select(0, indices)
        weight = weight.half().contiguous()
        bias = bias.half() if bias is not None else None
        out_features = layer.out_features

        def forward(inputs):
            output = F.linear(inputs.half(), weight, bias).to(inputs.dtype)
            if indices is None:
                return output
            padded = output.new_zeros((len(output), out_features))
            return padded.index_copy_(1, indices, output)

        return forward

    for root in stages:
        for layer in root.modules():
            if isinstance(layer, nn.Linear):
                layer.forward = packed_linear(layer)


@triton.jit
def _restore_basis_projection(
    raw,
    bias,
    reference,
    out,
    N: tl.constexpr,
    BATCH: tl.constexpr,
    RS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(2)
    raw += batch * 2 * N
    reference += batch * RS
    out += batch * 10 * N
    f = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mode = tl.program_id(1)
    active = f < N
    position = 2 * (mode * N + f)
    rr = tl.load(reference + 2 * f, active, other=0.0)
    ri = tl.load(reference + 2 * f + 1, active, other=0.0)
    zr = tl.load(raw + 2 * mode * BATCH * N + f, active, other=0.0).to(tl.float64)
    zi = tl.load(raw + (2 * mode * BATCH + 1) * N + f, active, other=0.0).to(tl.float64)
    zr += tl.load(bias + position, active, other=0.0)
    zi += tl.load(bias + position + 1, active, other=0.0)
    tl.store(out + position, zr * rr - zi * ri, active)
    tl.store(out + position + 1, zr * ri + zi * rr, active)


class HalfPositiveDecoder:
    """Store real and imaginary parts together for one projection per mode."""

    def __init__(self, model, key):
        decoder = model.decoder
        self.mean = decoder.mean
        self.std = decoder.std
        self.banks = []
        biases = []
        ids = torch.as_tensor(model.selected, device=self.mean.device) if key == "coarse" else None
        for j, (offset, rank) in enumerate(zip(decoder.offsets, decoder.ranks, strict=True)):
            real = getattr(decoder, f"m{j}_real")
            imag = getattr(decoder, f"m{j}_imag")
            bias = getattr(decoder, f"m{j}_bias")
            if ids is not None:
                real = real.index_select(1, ids)
                imag = imag.index_select(1, ids)
                bias = bias.index_select(0, ids)
            matrix = torch.cat((real.T, imag.T), dim=0).half().contiguous()
            self.banks.append((offset, rank, matrix))
            biases.append(bias.to(torch.complex128))
        self.bias = torch.stack(biases)

    def __call__(self, core, reference, key):
        raw = (core.float() * self.std + self.mean).half()
        n = reference.shape[-1]
        batch = len(core)
        projections = torch.empty((5, batch, 2 * n), device=reference.device, dtype=torch.float16)
        for i, (offset, rank, matrix) in enumerate(self.banks):
            torch.mm(raw[:, offset : offset + rank], matrix.T, out=projections[i])
        modes = torch.empty((batch, 5, n), device=reference.device, dtype=torch.complex128)
        _restore_basis_projection[(triton.cdiv(n, 128), 5, batch)](
            projections,
            self.bias.view(torch.float64),
            reference.view(torch.float64),
            modes.view(torch.float64),
            n,
            batch,
            2 * reference.stride(0),
            128,
            num_warps=4,
        )
        return modes
