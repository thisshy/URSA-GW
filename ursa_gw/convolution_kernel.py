"""A fused mixed-precision inference kernel for the native-offset frequency field."""

import torch
import triton
import triton.language as tl


@triton.jit
def _field_update(
    value,
    taps,
    bias,
    film,
    indices,
    fractions,
    result,
    N: tl.constexpr,
    C: tl.constexpr,
    D: tl.constexpr,
    CENTER: tl.constexpr,
    INTERPOLATE: tl.constexpr,
    FILM_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(1)
    value += batch * N * C
    taps += batch * N * C * (1 if CENTER else 3)
    film += batch * FILM_STRIDE
    result += batch * N * C
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = i // C, i % C
    use = row < N
    if CENTER:
        z = tl.load(taps + i, use, other=0).to(tl.float32)
    else:
        z = tl.load(taps + row * (3 * C) + C + col, use, other=0).to(tl.float32)
        for side in tl.static_range(2):
            tap = side * 2
            if INTERPOLATE:
                left = tl.load(indices + (2 * side) * N + row, use, other=0)
                right = tl.load(indices + (2 * side + 1) * N + row, use, other=0)
                w0 = tl.load(fractions + (2 * side) * N + row, use, other=0)
                w1 = tl.load(fractions + (2 * side + 1) * N + row, use, other=0)
                a = tl.load(taps + left * (3 * C) + tap * C + col, use, other=0).to(tl.float32)
                b = tl.load(taps + right * (3 * C) + tap * C + col, use, other=0).to(tl.float32)
                z = z + a * w0 + b * w1
            else:
                near = row + (tap - 1) * D
                z = z + tl.load(
                    taps + near * (3 * C) + tap * C + col, use & (near >= 0) & (near < N), other=0
                ).to(tl.float32)
    z = z + tl.load(bias + col)
    scale = 1 + 0.25 * (2 * tl.sigmoid(2 * tl.load(film + col)) - 1)
    shift = 0.25 * (2 * tl.sigmoid(2 * tl.load(film + C + col)) - 1)
    x = tl.load(value + i, use, other=0).to(tl.float32)
    tl.store(result + i, 0.5 * x + 0.5 * tl.sin(z * scale + shift), use)


class ProjectedFrequencyConvolution:
    def __init__(self, field, *, native_grid):
        self.bank = {}
        plans = {} if native_grid else getattr(field, "native_offset_plans", {})
        for band, layers in (("LF", field.frequency_layers), ("HF", field.hf_frequency_layers)):
            native_plan = plans.get(band)
            packed = []
            for i, layer in enumerate(layers):
                k = layer.weight.detach().to(torch.float16)
                channels = k.shape[1]
                weights = k.permute(1, 2, 0).contiguous().reshape(channels, -1)
                center = k[:, :, 1].T.contiguous()
                if native_plan is None:
                    ix = torch.empty(1, dtype=torch.int32, device=k.device)
                    w = torch.empty(1, dtype=torch.float32, device=k.device)
                else:
                    ix = torch.stack(
                        [row for first, last, _, _ in native_plan[i] for row in (first, last)]
                    ).int()
                    w = torch.stack(
                        [
                            row
                            for _, _, right, valid in native_plan[i]
                            for row in (valid - right, right)
                        ]
                    )
                packed.append(
                    (
                        weights,
                        center,
                        layer.bias.detach(),
                        layer.dilation[0],
                        ix,
                        w,
                        native_plan is not None,
                    )
                )
            self.bank[band] = packed

    def __call__(self, band, values, film, projection):
        batch, nodes, channels = values.shape
        for i, (weight, center, bias, dilation, index, w, interpolated) in enumerate(
            self.bank[band]
        ):
            center_only = dilation >= nodes and not interpolated
            taps = values.reshape(batch * nodes, channels).half() @ (
                center if center_only else weight
            )
            result = torch.empty_like(values)
            block = 256
            _field_update[(triton.cdiv(nodes * channels, block), batch)](
                values,
                taps,
                bias,
                film[:, i],
                index,
                w,
                result,
                nodes,
                channels,
                dilation,
                center_only,
                interpolated,
                film.stride(0),
                block,
                num_warps=4,
            )
            values = result
        return projection(values).transpose(1, 2).double()
