"""INT8 weights with two-byte activation accumulation for batch one."""

import torch
import triton
import triton.language as tl

from .quantization import LinearPlan, _normalized, pack


@triton.jit
def _quantize(x, packed, scale, K: tl.constexpr, D: tl.constexpr, EPS: tl.constexpr):
    u = tl.arange(0, D)
    v = _normalized(x, u, K, EPS)
    maximum = tl.maximum(1.0e-12, tl.max(tl.abs(v), 0))
    factor = maximum / 127.0
    raw = v / factor
    top = tl.where(raw >= 0, raw + 0.5, raw - 0.5).to(tl.int32)
    # Two signed bytes encode the residual without another weight read.
    remaining = (raw - top) * 256.0
    bottom = tl.where(remaining >= 0, remaining + 0.5, remaining - 0.5).to(tl.int32)
    bottom = tl.minimum(127, tl.maximum(-128, bottom))
    top = tl.reshape((top & 255) << (8 * (u % 4)), (D // 4, 4))
    bottom = tl.reshape((bottom & 255) << (8 * (u % 4)), (D // 4, 4))
    col = tl.arange(0, D // 4)
    tl.store(packed + col, tl.sum(top, 1), col < K // 4)
    tl.store(packed + K // 4 + col, tl.sum(bottom, 1), col < K // 4)
    tl.store(scale, factor)


@triton.jit
def _dp4a(x, residual_input, w, b, gain, row, col, val, s, mask, K: tl.constexpr):
    data = tl.load(w + row[:, None] * K + col[None, :], val, other=0)
    matches = tl.inline_asm_elementwise(
        "dp4a.s32.s32 $0, $1, $2, 0;",
        constraints="=r,r,r",
        args=(data, x[None, :]),
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    correction = tl.inline_asm_elementwise(
        "dp4a.s32.s32 $0, $1, $2, 0;",
        constraints="=r,r,r",
        args=(data, residual_input[None, :]),
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    product = tl.sum(matches, 1).to(tl.float32) + tl.sum(correction, 1).to(tl.float32) / 256.0
    return product * s * tl.load(gain + row, mask, other=0.0) + tl.load(b + row, mask, other=0.0)


@triton.jit
def _project(
    x,
    input_scale,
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
    GATED: tl.constexpr,
    SILU: tl.constexpr,
    RESIDUAL: tl.constexpr,
    PER_CHANNEL: tl.constexpr,
    STRIDE: tl.constexpr,
):
    row = tl.program_id(0) * B + tl.arange(0, B)
    col = tl.arange(0, D)
    mask = row < N
    val = mask[:, None] & (col[None, :] < K)
    packed = tl.load(x + col, col < K, other=0)
    residual_input = tl.load(x + K + col, col < K, other=0)
    a_scale = tl.load(input_scale)
    a = _dp4a(packed, residual_input, w, bias, scale, row, col, val, a_scale, mask, K)
    if GATED:
        b = _dp4a(packed, residual_input, w, bias, scale, N + row, col, val, a_scale, mask, K)
        a = a * b * tl.sigmoid(b)
    if SILU:
        a = a * tl.sigmoid(a)
    if RESIDUAL:
        index = row if PER_CHANNEL else tl.full(row.shape, 0, tl.int32)
        a = a * tl.load(gate + index, mask, other=0.0) + tl.load(skip + row, mask, other=0.0)
    if STRIDE:
        target = 2 * (row // STRIDE) * STRIDE + (row % STRIDE)
        tl.store(out + target, 0.0, mask)
        tl.store(out + target + STRIDE, a, mask)
    else:
        tl.store(out + row, a, mask)


class Dot8Plan:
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
        self.fallback = None
        if quant != 8 or layer.in_features % 4:
            self.fallback = LinearPlan(
                layer,
                quant,
                norm=norm,
                stride=stride,
                gated=gated,
                silu=silu,
                residual=residual,
                per_channel=per_channel,
            )
            return
        self.weight, self.bias, self.scale = pack(layer, 8, norm, stride)
        self.weight = self.weight.view(torch.int32)
        self.k = layer.in_features
        self.n = layer.out_features // (2 if (stride or gated) else 1)
        self.dtype = layer.weight.dtype
        self.eps = norm.eps if norm is not None else 0.0
        self.stride = stride
        self.gated = gated
        self.silu = silu
        self.residual = residual
        self.per_channel = per_channel

    def __call__(self, x, skip=None):
        if self.fallback is not None:
            return self.fallback(x, skip)
        packed = torch.empty(self.k // 2, device=x.device, dtype=torch.int32)
        scale = torch.empty(1, device=x.device, dtype=torch.float32)
        result = torch.empty(
            (1, self.n * (2 if self.stride else 1)), device=x.device, dtype=self.dtype
        )
        _quantize[(1,)](
            x, packed, scale, self.k, triton.next_power_of_2(self.k), self.eps, num_warps=4
        )
        block = 16 if self.k > 128 else 32
        residual = self.residual is not None
        _project[(triton.cdiv(self.n, block),)](
            packed,
            scale,
            self.weight,
            self.bias,
            self.scale,
            result,
            skip if residual else x,
            self.residual if residual else x,
            self.n,
            self.k // 4,
            block,
            triton.next_power_of_2(self.k // 4),
            self.gated,
            self.silu,
            residual,
            self.per_channel,
            self.stride,
            num_warps=4,
        )
        return result
