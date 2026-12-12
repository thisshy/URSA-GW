"""Bandwidth-oriented single-sample linear and residual inference."""

from types import SimpleNamespace

import torch
import triton
import triton.language as tl
from torch import nn

from .corrections import FineResidualBlock
from .network import GatedPhaseBlock, GatedResidual


@triton.jit
def _normalized(x, col, K: tl.constexpr, EPS: tl.constexpr):
    v = tl.load(x + col, col < K, other=0.0).to(tl.float32)
    if EPS > 0.0:
        mean = tl.sum(v, 0) / K
        diff = tl.where(col < K, v - mean, 0.0)
        v = diff * tl.rsqrt(tl.sum(diff * diff, 0) / K + EPS)
    return v


@triton.jit
def _dot(x, w, s, row, col, valid, active, K: tl.constexpr, Q: tl.constexpr):
    weights = tl.load(w + row[:, None] * K + col[None, :], valid, other=0).to(tl.float32)
    value = tl.sum(weights * x[None, :], 1)
    if Q == 8:
        value *= tl.load(s + row, other=0.0, mask=active)
    return value


@triton.jit
def _linear(
    x,
    w,
    bias,
    scale,
    out,
    skip,
    gate,
    N: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    D: tl.constexpr,
    Q: tl.constexpr,
    EPS: tl.constexpr,
    SILU: tl.constexpr,
    RESIDUAL: tl.constexpr,
    PER_CHANNEL: tl.constexpr,
    STRIDE: tl.constexpr,
):
    row = tl.program_id(0) * B + tl.arange(0, B)
    col = tl.arange(0, D)
    valid = (row[:, None] < N) & (col[None, :] < K)
    a = _dot(_normalized(x, col, K, EPS), w, scale, row, col, valid, row < N, K, Q)
    a += tl.load(bias + row, row < N, other=0.0)
    if SILU:
        a *= tl.sigmoid(a)
    if RESIDUAL:
        index = row if PER_CHANNEL else tl.full(row.shape, 0, tl.int32)
        a = a * tl.load(gate + index, row < N, other=0.0) + tl.load(skip + row, row < N, other=0.0)
    if STRIDE > 0:
        target = 2 * (row // STRIDE) * STRIDE + (row % STRIDE)
        tl.store(out + target, 0.0, row < N)
        tl.store(out + target + STRIDE, a, row < N)
    else:
        tl.store(out + row, a, row < N)


@triton.jit
def _gated(
    x,
    w,
    bias,
    scale,
    out,
    N: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    D: tl.constexpr,
    Q: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0) * B + tl.arange(0, B)
    col = tl.arange(0, D)
    valid = (row[:, None] < N) & (col[None, :] < K)
    v = _normalized(x, col, K, EPS)
    c = _dot(v, w, scale, row, col, valid, row < N, K, Q) + tl.load(bias + row, row < N, other=0.0)
    g = _dot(v, w, scale, N + row, col, valid, row < N, K, Q) + tl.load(
        bias + N + row, row < N, other=0.0
    )
    tl.store(out + row, c * g * tl.sigmoid(g), row < N)


def pack(layer, quant, norm=None, stride=0):
    weight, bias = layer.weight.detach().float(), layer.bias
    bias = (
        bias.detach().float()
        if bias is not None
        else torch.zeros(weight.shape[0], device=weight.device)
    )
    if stride:
        index = (
            torch.arange(len(weight), device=weight.device).reshape(-1, 2, stride)[:, 1].reshape(-1)
        )
        weight, bias = weight.index_select(0, index), bias.index_select(0, index)
    if norm is not None:
        bias = bias + weight @ norm.bias.detach()
        weight = weight * norm.weight.detach()
    if quant == 8:
        scale = weight.abs().amax(-1).clamp_min(1e-12) / 127.0
        weight = (weight / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    else:
        weight = weight.half()
        scale = bias
    return weight.contiguous(), bias.contiguous(), scale.contiguous()


class LinearPlan:
    def __init__(
        self,
        layer,
        quant,
        *,
        norm=None,
        stride=0,
        gated=False,
        silu=False,
        residual=None,
        per_channel=False,
    ):
        self.weight, self.bias, self.scale = pack(layer, quant, norm, stride)
        self.k = layer.in_features
        self.n = layer.out_features // (2 if (stride or gated) else 1)
        self.dtype = layer.weight.dtype
        self.q = quant
        self.norm = norm.eps if norm is not None else 0.0
        self.stride = stride
        self.gated = gated
        self.silu = silu
        self.residual = residual
        self.per_channel = per_channel

    def __call__(self, x, skip=None):
        out = torch.empty(
            (1, self.n * (2 if self.stride else 1)), device=x.device, dtype=self.dtype
        )
        if self.n < 96:
            b = 2
        elif self.n < 384:
            b = 4
        else:
            b = 8 if self.k > 1024 else 16
        grid = (triton.cdiv(self.n, b),)
        if self.gated:
            _gated[grid](
                x,
                self.weight,
                self.bias,
                self.scale,
                out,
                self.n,
                self.k,
                b,
                triton.next_power_of_2(self.k),
                self.q,
                self.norm,
                num_warps=4,
            )
        else:
            residual = self.residual is not None
            _linear[grid](
                x,
                self.weight,
                self.bias,
                self.scale,
                out,
                skip if residual else x,
                self.residual if residual else x,
                self.n,
                self.k,
                b,
                triton.next_power_of_2(self.k),
                self.q,
                self.norm,
                self.silu,
                residual,
                self.per_channel,
                self.stride,
                num_warps=4,
            )
        return out


def _factorized_plan(layer, data, tolerance, plan_class, quant, options):
    left, right, center, remainder = data
    usable = torch.where(remainder <= tolerance)[0]
    if not len(usable):
        return plan_class(layer, quant, **options)
    rank = max(16, 16 * ((int(usable[0]) + 16) // 16))
    if rank > len(remainder):
        return plan_class(layer, quant, **options)
    if left.shape[0] != layer.out_features or right.shape[1] != layer.in_features:
        raise ValueError("The calibrated factors have incompatible layer dimensions.")
    device = layer.weight.device
    inside = right[:rank].to(device).contiguous()
    outside = left[:, :rank].to(device).contiguous()
    center = center.to(device)
    mean = layer.weight.detach().float() @ center
    if layer.bias is not None:
        mean = mean + layer.bias.detach().float()

    first = SimpleNamespace(
        weight=inside, bias=-(inside @ center), in_features=layer.in_features, out_features=rank
    )
    second = SimpleNamespace(
        weight=outside.to(layer.weight.dtype),
        bias=mean,
        in_features=rank,
        out_features=layer.out_features,
    )
    compress = plan_class(first, 0, norm=options.pop("norm", None))
    expand = plan_class(second, quant, **options)

    def forward(x, skip=None):
        return expand(compress(x), skip)

    return forward


def pack_int8_linears(model, plan_class=LinearPlan, *, factors=None, rank_tolerance=8e-4):
    """Quantize frozen weights per output row with FP32 activation accumulation."""
    quant = 8
    names = {id(layer): name for name, layer in model.named_modules()} if factors else {}

    def packed(layer, q, **options):
        data = factors.get(names[id(layer)]) if factors else None
        if data is not None:
            return _factorized_plan(layer, data, rank_tolerance, plan_class, q, options)
        return plan_class(layer, q, **options)

    overridden = set()
    for module in model.modules():
        block = isinstance(module, (GatedResidual, GatedPhaseBlock, FineResidualBlock))
        if not block:
            continue
        if isinstance(module, GatedResidual):
            up, down, gate = module.up, module.down, module.scale.detach()
        elif isinstance(module, GatedPhaseBlock):
            up, down = module.gate, module.out
            gate = torch.full((), 0.5, device=up.weight.device)
        else:
            up, down = module.path[0], module.path[2]
            gate = module.gate.detach().tanh()
        first = packed(
            up,
            quant,
            norm=module.norm,
            gated=not isinstance(module, FineResidualBlock),
            silu=isinstance(module, FineResidualBlock),
        )
        last = packed(down, quant, residual=gate, per_channel=isinstance(module, GatedResidual))
        overridden.update((id(up), id(down)))

        def residual(x, first=first, last=last):
            return last(first(x), x)

        module.forward = residual
    fine = {
        id(layer)
        for head in (*model.lf, model.hf)
        for layer in (
            head.fine_projection,
            *head.extra_fine_projections,
            *head.deep_fine_projections,
        )
    }
    for module in model.modules():
        if not isinstance(module, nn.Linear) or id(module) in overridden:
            continue
        fine_layer = id(module) in fine
        # The batched frequency stem and final convolution projection retain their precision.
        if module in (
            model.field.frequency_stem,
            model.field.hf_frequency_stem,
            model.field.projection,
            model.field.hf_projection,
        ):
            continue
        stride = module.out_features // 20 if fine_layer else 0
        q = quant if module.in_features >= 64 and module.out_features >= 32 else 0
        module.forward = packed(module, q, stride=stride)
