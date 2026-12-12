"""Tensor-core linear maps with the release checkpoint's quantized weights."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .quantization import _normalized, pack


@triton.jit
def _activation(x, q, scales, K: tl.constexpr, B: tl.constexpr, EPS: tl.constexpr, V: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, V)
    value = _normalized(x + row * K, j, K, EPS)
    unit = tl.maximum(tl.max(tl.abs(value), 0), 1.0e-12) / 127.0
    a = value / unit
    high = tl.where(a >= 0, a + 0.5, a - 0.5).to(tl.int32)
    remainder = (a - high) * 256.0
    low = tl.where(remainder >= 0, remainder + 0.5, remainder - 0.5).to(tl.int32)
    low = tl.minimum(127, tl.maximum(-128, low))
    tl.store(q + row * K + j, high, j < K)
    tl.store(q + (row + B) * K + j, low, j < K)
    tl.store(scales + row, unit)


@triton.jit
def _value(
    values,
    bias,
    row_scale,
    col_scale,
    row,
    col,
    valid,
    WIDTH: tl.constexpr,
    BATCH: tl.constexpr,
    INTEGER: tl.constexpr,
):
    a = tl.load(values + row * WIDTH + col, valid, other=0).to(tl.float32)
    if INTEGER:
        b = tl.load(values + (row + BATCH) * WIDTH + col, valid, other=0).to(tl.float32)
        a = (a + b / 256.0) * tl.load(row_scale + row) * tl.load(col_scale + col, valid, other=0.0)
    return a + tl.load(bias + col, valid, other=0.0)


@triton.jit
def _epilogue(
    values,
    bias,
    row_scale,
    col_scale,
    output,
    skip,
    gate,
    N: tl.constexpr,
    BATCH: tl.constexpr,
    INTEGER: tl.constexpr,
    GATED: tl.constexpr,
    SILU: tl.constexpr,
    RESIDUAL: tl.constexpr,
    PER_CHANNEL: tl.constexpr,
    STRIDE: tl.constexpr,
    TILE: tl.constexpr,
):
    col = tl.program_id(0) * TILE + tl.arange(0, TILE)
    row = tl.program_id(1)
    valid = col < N
    width = N * (2 if GATED else 1)
    x = _value(values, bias, row_scale, col_scale, row, col, valid, width, BATCH, INTEGER)
    if GATED:
        g = _value(values, bias, row_scale, col_scale, row, N + col, valid, width, BATCH, INTEGER)
        x *= g * tl.sigmoid(g)
    if SILU:
        x *= tl.sigmoid(x)
    if RESIDUAL:
        index = col if PER_CHANNEL else tl.full(col.shape, 0, tl.int32)
        x = x * tl.load(gate + index, valid, other=0.0) + tl.load(
            skip + row * N + col, valid, other=0.0
        )
    if STRIDE:
        target = row * 2 * N + 2 * (col // STRIDE) * STRIDE + col % STRIDE
        tl.store(output + target, 0.0, valid)
        tl.store(output + target + STRIDE, x, valid)
    else:
        tl.store(output + row * N + col, x, valid)


class BatchedLinearPlan:
    def __init__(
        self,
        layer,
        quant,
        *,
        integer,
        norm=None,
        stride=0,
        gated=False,
        silu=False,
        residual=None,
        per_channel=False,
    ):
        self.k = layer.in_features
        self.n = layer.out_features // (2 if (stride or gated) else 1)
        self.integer = (
            integer and quant == 8 and self.k >= 128 and self.k % 16 == 0 and self.n % 16 == 0
        )
        weight, self.bias, self.scale = pack(layer, quant, norm, stride)
        self.weight = (
            (weight.float() * self.scale[:, None]).half()
            if quant == 8 and not self.integer
            else weight
        )
        self.dtype = layer.weight.dtype
        self.norm = norm.eps if norm is not None else 0.0
        self.stride = stride
        self.gated = gated
        self.silu = silu
        self.residual = residual
        self.per_channel = per_channel

    def __call__(self, x, skip=None):
        batch = len(x)
        if self.integer:
            # The second signed byte preserves the residual of each activation.
            q = torch.empty((2 * batch, self.k), device=x.device, dtype=torch.int8)
            scale = torch.empty(batch, device=x.device, dtype=torch.float32)
            _activation[(batch,)](
                x, q, scale, self.k, batch, self.norm, triton.next_power_of_2(self.k), num_warps=4
            )
            values = torch._int_mm(q, self.weight.T)
        else:
            v = F.layer_norm(x.float(), (self.k,), eps=self.norm) if self.norm else x
            values = F.linear(v.half(), self.weight)
            scale = self.scale
        output = torch.empty(
            (batch, self.n * (2 if self.stride else 1)), device=x.device, dtype=self.dtype
        )
        residual = self.residual is not None
        _epilogue[(triton.cdiv(self.n, 128), batch)](
            values,
            self.bias,
            scale,
            self.scale,
            output,
            skip if residual else x,
            self.residual if residual else x,
            self.n,
            batch,
            self.integer,
            self.gated,
            self.silu,
            residual,
            self.per_channel,
            self.stride,
            128,
            num_warps=4,
        )
        return output
