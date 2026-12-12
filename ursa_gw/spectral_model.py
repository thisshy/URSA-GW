"""Reconstruct five quadrupole modes on the physical frequency grid."""

import json
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import BSpline
from torch import nn

from .band_field import PhysicsBandConvField
from .corrections import RefinedCorrectionNet
from .network import FSTART, MultiModeNet, source_features
from .orbital_phase import _ZeroSafeSqrt
from .physical_inputs import _CONDITIONING_CACHE, conditioning_cache, physical_phase_conditioning
from .quadrature import quadrature
from .radial_inputs import _RADIAL_INPUTS

_CORRECTION_REGION_ROUTE = ContextVar("ursa_correction_region_route", default=None)


def positive_quadrature(f):
    return quadrature(np.r_[-np.asarray(f)[::-1], f])[len(f) :]


def sparse_basis(f, lo, hi, n, window):
    degree = 3
    x = np.log(np.clip(f, lo, hi))
    knots = np.r_[
        np.repeat(np.log(lo), 4),
        np.linspace(np.log(lo), np.log(hi), n - degree + 1)[1:-1],
        np.repeat(np.log(hi), 4),
    ]
    design = BSpline.design_matrix(x, knots, degree).tocsr()
    if not np.all(np.diff(design.indptr) == 4):
        raise ValueError("Four-support cubic basis required")
    return design.indices.astype(np.int64).reshape(len(f), 4), design.data.reshape(
        len(f), 4
    ) * window[:, None]


def local_plan(x, ids, query):
    if np.array_equal(x[ids], query):
        return np.arange(len(ids))[:, None], np.ones((len(ids), 1))
    knots = x[ids]
    base = (np.searchsorted(knots, query, side="right") - 2).clip(0, len(knots) - 4)
    near = base[:, None] + np.arange(4)
    at = knots[near]
    w = np.ones_like(at)
    for a in range(4):
        for b in range(4):
            if a != b:
                w[:, a] *= (query - at[:, b]) / (at[:, a] - at[:, b])
    return near, w


class PositiveGeometry(nn.Module):
    def __init__(self, source, frequency, n=1024):
        super().__init__()
        self.source = source
        self.n = n
        self.frequency = np.asarray(frequency)
        f0 = FSTART[source]
        self.f0 = f0
        self.register_buffer(
            "weights", torch.as_tensor(positive_quadrature(frequency)), persistent=False
        )
        low = 0.5 * (1 + np.cos(np.pi * np.clip(self.frequency / f0 - 3.5, 0, 1)))
        self._bands = {}
        for band, mask, win, lo, hi in [
            ("LF", self.frequency < 4.5 * f0, low, f0, 4.5 * f0),
            ("HF", self.frequency > 3.5 * f0, 1 - low, 3.5 * f0, float(self.frequency[-1])),
        ]:
            ids = np.flatnonzero(mask)
            self._bands[band] = ids
            si, sv = sparse_basis(self.frequency[ids], lo, hi, n, win[ids])
            li, lv = sparse_basis(self.frequency[ids], lo, hi, 16, win[ids])
            coarse_spline = np.zeros((len(ids), 16))
            np.put_along_axis(coarse_spline, li, lv, axis=1)
            for key, value in [("ids", ids), ("support", si), ("value", sv), ("coarse_spline", coarse_spline)]:
                self.register_buffer(band + "_" + key, torch.as_tensor(value), persistent=False)
        self.register_buffer("white_order", torch.tensor([1, 0, 2]), persistent=False)
        self.views = {}

    def set_grid(self, ids):
        device = self.weights.device
        self.ids = np.asarray(ids)
        self.views = {}
        for key, query in [("coarse", self.ids), ("full", np.arange(len(self.frequency)))]:
            view = {}
            for band, native in self._bands.items():
                f = self.frequency[query]
                mask = f < 4.5 * self.f0 if band == "LF" else f > 3.5 * self.f0
                positions = np.flatnonzero(mask)
                original = query[positions]
                within = np.searchsorted(native, original)
                index = torch.as_tensor(within, device=device)
                view[band] = dict(
                    out=torch.as_tensor(positions, device=device),
                    native=torch.as_tensor(original, device=device),
                    support=getattr(self, band + "_support").index_select(0, index),
                    value=getattr(self, band + "_value").index_select(0, index),
                    coarse_spline=getattr(self, band + "_coarse_spline").index_select(0, index),
                )
            self.views[key] = view

    def reduce(self, value, band):
        # B,F,C -> B,C,spline; same native quadrature and sparse cubic algebra.
        support = getattr(self, band + "_support")
        basis = getattr(self, band + "_value")
        b, _, c = value.shape
        result = torch.zeros((b, c, self.n), device=value.device, dtype=value.dtype)
        for j in range(4):
            result = result.scatter_add(
                -1,
                support[:, j][None, None].expand(b, c, -1),
                (value * basis[:, j][None, :, None].square()).transpose(1, 2),
            )
        return result

    def native_constants(self, raw, reference, phase, white):
        norms = {}
        for band in ("LF", "HF"):
            ix = getattr(self, band + "_ids")
            energy = abs(reference[:, ix]).square() * self.weights[ix]
            ph = (
                phase
                if band == "LF"
                else torch.ones((*energy.shape, 1), device=raw.device, dtype=torch.complex128)
            )
            norms[band] = (
                self.reduce(energy[:, :, None] * abs(ph).square(), band).sqrt().clamp_min(1e-100)
            )
        inverse = None
        if white:
            ix = self.LF_ids
            energy = abs(reference[:, ix]).square() * self.weights[ix]
            outer = energy[:, :, None, None] * phase.conj()[:, :, :, None] * phase[:, :, None, :]
            real = (
                self.reduce(outer.real.flatten(-2), "LF")
                .transpose(1, 2)
                .reshape(len(raw), self.n, 3, 3)
            )
            imag = (
                self.reduce(outer.imag.flatten(-2), "LF")
                .transpose(1, 2)
                .reshape(len(raw), self.n, 3, 3)
            )
            g = torch.complex(real, imag)
            scale = norms["LF"].reciprocal().transpose(1, 2)
            g = g * scale[:, :, :, None] * scale[:, :, None, :]
            g = (g + g.mH) * 0.5
            order = torch.tensor([1, 0, 2], device=raw.device)
            g = g.index_select(-2, order).index_select(-1, order)
            eye = torch.eye(3, device=raw.device, dtype=torch.complex128)
            factor = torch.linalg.cholesky(g + 1e-6 * eye)
            inverse = torch.linalg.solve_triangular(factor.mH, eye.expand_as(factor), upper=True)
        return norms, inverse

    def coarse_spline_delta(self, baseline, coeff, reference, phase, band, key, norm=None):
        g = self.views[key][band]
        ix = g["out"]
        ref = reference[:, ix]
        envelope = abs(baseline[:, :, ix]).square().sum(1).sqrt()
        common = envelope * ref / abs(ref).clamp_min(1e-300)
        basis = g["coarse_spline"]
        if band == "LF":
            slow = (phase[:, :, :, None] * basis[None, :, None, :]).flatten(-2)
        else:
            slow = basis[None].expand(len(baseline), -1, -1).to(torch.complex128)
        A = common[:, :, None] * slow
        if norm is None:
            weights = self.weights[g["native"]] if key == "full" else self.coarse_weights[ix]
            norm = _ZeroSafeSqrt.apply((abs(A).square() * weights[None, :, None]).sum(1)).clamp_min(
                1e-100
            )
        a = torch.complex(coeff[:, : coeff.shape[1] // 2], coeff[:, coeff.shape[1] // 2 :]).reshape(
            len(coeff), 5, 2, -1
        )[:, :, 1]
        return torch.einsum("bfd,bmd->bmf", A / norm[:, None], a), norm

    def fine_coefficients(self, coeff, channels):
        half = 5 * 2 * channels * self.n
        return torch.complex(coeff[:, :half], coeff[:, half:]).reshape(
            len(coeff), 5, 2, channels, self.n
        )[:, :, 1]

    def positive_white(self, raw, beta, inverse):
        e = raw[:, 1] / 0.2
        factors = torch.stack((e, torch.ones_like(e), e), 1)
        order = self.white_order
        rhs = (beta * factors[:, None, :, None]).permute(0, 3, 2, 1).index_select(-2, order)
        alpha = (
            torch.einsum("bnij,bnjm->bnim", inverse, rhs)
            .index_select(-2, order)
            .permute(0, 3, 2, 1)
        )
        return (
            alpha / torch.where(factors != 0, factors, torch.ones_like(factors))[:, None, :, None]
        )

    def fine_delta(
        self,
        raw,
        coeff,
        reference,
        phase,
        band,
        key,
        norm,
        inverse=None,
        coordinate="raw",
        decode=None,
    ):
        old = 960 if band == "LF" else 320
        channels = 3 if band == "LF" else 1
        count = 20 * channels * self.n
        original = self.fine_coefficients(coeff[:, old : old + count], channels)
        if band == "LF" and coordinate != "raw":
            white = self.fine_coefficients(coeff[:, old + count :], channels)
            original = original + self.positive_white(raw, white, inverse)
        if band == "LF":
            e = raw[:, 1] / 0.2
            factors = torch.stack((e, torch.ones_like(e), e), 1)
            original = original * factors[:, None, :, None]
        a = original / norm[:, None]
        g = self.views[key][band]
        if decode is not None:
            return decode(a, reference, phase, g)
        ix = g["out"]
        support = g["support"]
        basis = g["value"]
        b = len(raw)
        result = torch.zeros((b, 5, len(ix)), device=raw.device, dtype=torch.complex128)
        ph = (
            phase
            if band == "LF"
            else torch.ones((b, len(ix), 1), device=raw.device, dtype=torch.complex128)
        )
        for j in range(4):
            gathered = (
                a.gather(-1, support[:, j][None, None, None].expand(b, 5, channels, -1))
                * basis[:, j][None, None, None]
            )
            for k in range(channels):
                result = (
                    result + gathered[:, :, k] * ph[:, :, k][:, None] * reference[:, ix][:, None]
                )
        return result


class PositiveCodec(nn.Module):
    def __init__(self, folder):
        super().__init__()
        folder = Path(folder)
        m = json.loads((folder / "manifest.json").read_text())
        self.ranks = m["ranks"]
        fullf = np.load(folder / "frequency_hz.npy")
        self.frequency = fullf[len(fullf) // 2 :]
        self.offsets = []
        offset = 10
        self.register_buffer(
            "mean",
            torch.as_tensor(np.load(folder / "coefficient_mean.npy"), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.as_tensor(np.load(folder / "coefficient_std.npy"), dtype=torch.float32),
            persistent=False,
        )
        for j, rank in enumerate(self.ranks):
            with np.load(folder / f"mode_{j - 2:+d}.npz") as z:
                indices = z["indices"]
                positions = np.searchsorted(indices, np.arange(len(fullf) // 2, len(fullf)))
                size = len(indices)
                basis = z["basis"]
                weight = z["weight"]
                mean = z["mean"]
                for name, value in [
                    ("real", np.array(basis[:, positions] / weight[positions])),
                    ("imag", np.array(basis[:, positions + size] / weight[positions + size])),
                    (
                        "bias",
                        mean[positions] / weight[positions]
                        + 1j * mean[positions + size] / weight[positions + size],
                    ),
                ]:
                    self.register_buffer(f"m{j}_{name}", torch.as_tensor(value), persistent=False)
            self.offsets.append(offset)
            offset += rank
        self.coarse = {}

    def set_grid(self, ids):
        self.coarse = {}
        index = torch.as_tensor(ids, device=self.mean.device)
        for j in range(5):
            for name in ["real", "imag", "bias"]:
                value = getattr(self, f"m{j}_{name}")
                self.coarse[(j, name)] = (
                    value if len(ids) == len(self.frequency) else value.index_select(-1, index)
                )

    def set_basis_dtype(self, dtype):
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("PCA basis precision must be float32 or float64")
        for j in range(len(self.ranks)):
            for part in ("real", "imag"):
                name = f"m{j}_{part}"
                setattr(self, name, getattr(self, name).to(dtype=dtype))
        self.coarse = {}

    def decode(self, output, reference, key):
        raw = output.float() * self.std + self.mean
        values = []
        for j, (offset, rank) in enumerate(zip(self.offsets, self.ranks)):
            get = lambda name: (
                self.coarse[(j, name)] if key == "coarse" else getattr(self, f"m{j}_{name}")
            )
            real, imag = get("real"), get("imag")
            c = raw[:, offset : offset + rank].to(real.dtype)
            residual = torch.complex(c @ real, c @ imag)
            values.append(residual + get("bias"))
        return torch.stack(values, 1) * reference[:, None]


class PositivePhysicsField(PhysicsBandConvField):
    def set_positive_grid(self, frequency):
        f = np.asarray(frequency)
        f0 = FSTART[self.source]
        x = np.log(f / f0) / np.log(f[-1] / f0)
        bank = np.array([1.0, 2.0, 4.0, 8.0])
        angle = np.pi * x[:, None] * bank
        low = 0.5 * (1 + np.cos(np.pi * np.clip(f / f0 - 3.5, 0, 1)))
        device = self.radial_frequencies.device
        self.frequency_features = torch.as_tensor(
            np.c_[x, np.ones(len(f)), np.sin(angle), np.cos(angle), low],
            dtype=torch.float32,
            device=device,
        )
        self.absolute_frequency = torch.as_tensor(f, device=device)
        self.LF_nodes = torch.as_tensor(np.flatnonzero(f < 4.5 * f0), device=device)
        self.HF_nodes = torch.as_tensor(np.flatnonzero(f > 3.5 * f0), device=device)
        self.LF_blend = torch.as_tensor(low[f < 4.5 * f0], device=device)
        self.HF_blend = torch.as_tensor(1 - low[f > 3.5 * f0], device=device)

    @staticmethod
    def frequency_convolution(value, film, layers, projection):
        value = value.transpose(1, 2)
        for i, layer in enumerate(layers):
            scale = 1 + 0.25 * torch.tanh(film[:, i, 0, :, None])
            shift = 0.25 * torch.tanh(film[:, i, 1, :, None])
            filtered = (
                torch.nn.functional.linear(
                    value.transpose(1, 2), layer.weight[:, :, 1], layer.bias
                ).transpose(1, 2)
                if layer.dilation[0] >= value.shape[-1]
                else layer(value)
            )
            value = 0.5 * value + 0.5 * torch.sin(filtered * scale + shift)
        return projection(value.transpose(1, 2)).transpose(1, 2).double()

    def coefficients(self, p, context, baseline, weights, convolution=None):
        from .radial_inputs import current_radial_inputs

        zero = (p[:, 9:] == 0).all(-1).float()[:, None]
        features = torch.cat(
            (
                source_features(p, self.source, self.radial_frequencies, self.spin_frequencies),
                physical_phase_conditioning(p, self.source),
                current_radial_inputs(p, self.source),
                zero,
            ),
            -1,
        )
        hidden = self.norm(self.encoder(torch.nn.functional.silu(self.stem(features))))
        outputs = {}
        scales = {}
        for band in ("LF", "HF"):
            ix = self.LF_nodes if band == "LF" else self.HF_nodes
            local, unit, envelope, reference_phase, inputs = self.band_inputs(
                p, context, baseline, weights, ix
            )
            layers = self.frequency_layers if band == "LF" else self.hf_frequency_layers
            film = (self.film if band == "LF" else self.hf_film)(hidden).reshape(
                len(p), len(layers), 2, -1
            )
            value = torch.sin(
                8 * (self.frequency_stem if band == "LF" else self.hf_frequency_stem)(inputs)
            )
            projection = self.projection if band == "LF" else self.hf_projection
            outputs[band] = (
                self.frequency_convolution(value, film, layers, projection)
                if convolution is None
                else convolution(band, value, film, projection)
            )
            ref = context["reference"][:, ix]
            energy = (abs(local).square() * weights[ix]).sum((1, 2))
            den = (abs(ref).square() * weights[ix]).sum(1).clamp_min(1e-300)
            scales[band] = (energy / den).sqrt()
        return outputs, scales

    def apply_outputs(self, baseline, reference, phase, outputs, scales, geometry):
        result = baseline.clone()
        for band in ["LF", "HF"]:
            ix = geometry[band]["out"]
            out = outputs[band]
            f = self._target_frequency[ix]
            low = 0.5 * (1 + torch.cos(torch.pi * ((f / FSTART[self.source] - 3.5).clamp(0, 1))))
            blend = low if band == "LF" else 1 - low
            local = baseline[:, :, ix]
            ref = reference[:, ix]
            unit = ref * scales[band][:, None]
            exponent = (
                torch.complex(4 * torch.tanh(out[:, :5] / 4), out[:, 5:10]) * blend[None, None]
            )
            delta = local * (torch.exp(exponent) - 1)
            if band == "LF":
                coeff = torch.complex(out[:, 10:25], out[:, 25:40]).reshape(len(out), 3, 5, -1)
                addition = (
                    sum(coeff[:, k] * phase[:, :, k][:, None] for k in range(3)) * unit[:, None]
                )
            else:
                envelope = abs(local).square().sum(1).sqrt()
                floor = (envelope.square() + (self.hf_additive_floor * abs(unit)).square()).sqrt()
                addition = (
                    torch.complex(out[:, 10:15], out[:, 15:20])
                    * (ref / abs(ref).clamp_min(1e-150) * floor)[:, None]
                )
            result[:, :, ix] += delta + addition * blend[None, None]
        return result


class PositiveCompressedModel(nn.Module):
    KIND = "positive_native_offset_coarse_physics_conv_v2"

    def __init__(self, basis, state):
        super().__init__()
        self.source = source = state["source"]
        config_path = Path(__file__).parent / "config" / f"{source.lower()}.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        self.core = MultiModeNet(**state["network_settings"])
        for other in list(self.core.heads):
            if other != source:
                del self.core.heads[other]
        self.lf = nn.ModuleList(RefinedCorrectionNet(**spec) for spec in config["low_frequency"])
        self.hf = RefinedCorrectionNet(**config["high_frequency"])
        self.coordinate = self.lf[0].fine_deep_coordinate
        self.decoder = PositiveCodec(basis)
        self.frequency = self.decoder.frequency
        self.geometry = PositiveGeometry(source, self.frequency)
        signed = np.r_[-self.frequency[::-1], self.frequency]
        indices = np.stack(
            [
                np.flatnonzero((abs(signed) < 4.5 * FSTART[source]) & (signed * sign > 0))
                for sign in (-1, 1)
            ]
        )
        self.field = NativeOffsetPositivePhysicsField(
            **config["field"], frequency_hz=signed, lf_indices=indices
        )
        for name in ("core", "lf", "hf", "field"):
            getattr(self, name).load_state_dict(state["neural"][name], strict=True)
        self.native_dense_recovery = state["native_dense_recovery"]
        self.requires_grad_(False)

    @classmethod
    def load(cls, folder, device="cpu"):
        """Read the final source checkpoint and its matching spectral basis."""
        folder = Path(folder)
        with torch.serialization.safe_globals(
            [np._core.multiarray._reconstruct, np.dtype, np.ndarray, np.dtypes.Int64DType]
        ):
            state = torch.load(
                folder / "model.pt", map_location="cpu", mmap=True, weights_only=True
            )
        source = state["source"]
        if (
            state["kind"] != cls.KIND
            or source not in FSTART
            or state["epoch"] != 12
            or state["trained_unique_rows"] != 200000
        ):
            raise ValueError("Expected a URSA-GW 2.3.1 source checkpoint")
        basis = folder / "basis"
        manifest = json.loads((basis / "manifest.json").read_text(encoding="utf-8"))
        if manifest["source"] != source or manifest["ranks"] != list(
            state["network_settings"]["mode_ranks"][source]
        ):
            raise ValueError("The spectral basis does not match the source checkpoint")
        model = cls(basis, state)
        model.decoder.set_basis_dtype(torch.float32)
        model.to(device)
        model.set_grid(state["positive_native_indices"])
        return model.eval()

    def set_grid(self, ids):
        self.selected = np.asarray(ids, np.int64)
        self.coarse_frequency = self.frequency[self.selected]
        self.decoder.set_grid(self.selected)
        self.geometry.set_grid(self.selected)
        device = self.geometry.weights.device
        self.geometry.coarse_weights = torch.as_tensor(
            positive_quadrature(self.coarse_frequency), device=device
        )
        self.field.set_positive_grid(self.coarse_frequency)
        self.field.configure_native_offsets(self.frequency, self.selected)
        self.plans = {}
        self._frequency_tensors = {
            "coarse": torch.as_tensor(self.coarse_frequency, device=device),
            "full": torch.as_tensor(self.frequency, device=device),
        }
        self._dense_field_grid = None
        for band, native in self.geometry._bands.items():
            coarse = (
                self.selected[self.coarse_frequency < 4.5 * FSTART[self.source]]
                if band == "LF"
                else self.selected[self.coarse_frequency > 3.5 * FSTART[self.source]]
            )
            x = np.log(self.frequency)
            near, w = local_plan(x, coarse, x[native])
            self.plans[band] = (
                torch.as_tensor(near, device=device),
                torch.as_tensor(w, device=device),
            )

    @contextmanager
    def condition(self, p, context):
        with conditioning_cache():
            memo = _CONDITIONING_CACHE.get()
            if not torch.is_inference(p):
                key = (
                    self.source,
                    str(p.device),
                    str(p.dtype),
                    tuple(p.shape),
                    tuple(p.stride()),
                    p.data_ptr(),
                    p._version,
                )
                memo[key] = (p, context["physical"])
            token = _RADIAL_INPUTS.set(
                dict(source=self.source, raw11=p, features=context["radial"])
            )
            try:
                yield
            finally:
                _RADIAL_INPUTS.reset(token)

    def active_lf_route(self, raw11):
        vacuum = raw11[9] == 0.0 and raw11[10] == 0.0
        if self.source == "BBH":
            return (0,)
        if self.source == "NSBH":
            return (2,) if vacuum else (0, 1)
        return (1,) if vacuum else (0,)

    def correction_region_route(self, raw11):
        raw = np.asarray(raw11)
        q, e = map(float, raw[:2])
        active = self.active_lf_route(raw)

        def region(head):
            if head.fine_experts != 4:
                return None
            # The margin reserves both transition edges for unspecialized capture.
            dq = (q - head.fine_q_split) / head.fine_q_width
            de = (e - head.fine_e_split) / head.fine_e_width
            if min(abs(dq), abs(de)) <= 0.5 + 1e-12:
                return None
            return int(dq > 0) + 2 * int(de > 0)

        return active, tuple(region(self.lf[i]) for i in active), region(self.hf)

    def neural_values(self, p):
        core = self.core(p, self.source)
        route = _CORRECTION_REGION_ROUTE.get()
        if route is not None:
            active, regions, hf_region = route

            def evaluate(head, region):
                return head(p) if region is None else head._inference_selected(p, region)

            values = [evaluate(self.lf[i], r) for i, r in zip(active, regions, strict=True)]
            average = values[0] if len(values) == 1 else (values[0] + values[1]) / 2
            return core, average, evaluate(self.hf, hf_region)
        if self.source == "NSBH":
            a = (self.lf[0](p) + self.lf[1](p)) / 2
            expert = self.lf[2](p)
            a = torch.where((p[:, 9:] == 0).all(1)[:, None], expert, a)
        elif self.source == "BNS":
            a = self.lf[0](p)
            expert = self.lf[1](p)
            a = torch.where((p[:, 9:] == 0).all(1)[:, None], expert, a)
        else:
            a = self.lf[0](p)
        return core, a, self.hf(p)

    def base(self, p, values, context, key, norms=None, fine_decoder=None):
        core, lf, hf = values
        reference = context["ref_" + key]
        phase = context["phase_" + key]
        result = self.decoder.decode(core, reference, key)
        normalizers = {}
        for band, coeff in [("LF", lf), ("HF", hf)]:
            old = 960 if band == "LF" else 320
            delta, norm = self.geometry.coarse_spline_delta(
                result,
                coeff[:, :old],
                reference,
                phase,
                band,
                key,
                None if norms is None else norms[band],
            )
            ix = self.geometry.views[key][band]["out"]
            result = result.clone()
            result[:, :, ix] += delta
            result[:, :, ix] += self.geometry.fine_delta(
                p,
                coeff,
                reference,
                phase,
                band,
                key,
                context["norm_" + band],
                context.get("white"),
                self.coordinate if band == "LF" else "raw",
                fine_decoder,
            )
            normalizers[band] = norm
        return result, normalizers

    def forward(
        self,
        p,
        context=None,
        full=False,
        return_core=False,
        frequency_convolution=None,
        fine_decoder=None,
    ):
        p = torch.as_tensor(p, dtype=torch.float64, device=self.geometry.weights.device)
        p = p[None] if p.ndim == 1 else p
        if context is None:
            context = self.parameter_context(p)
        with self.condition(p, context):
            if full and getattr(self, "native_dense_recovery", False):
                return self.native_dense_prediction(
                    p, context, return_core, frequency_convolution, fine_decoder
                )
            values = self.neural_values(p)
            coarse, norms = self.base(p, values, context, "coarse", fine_decoder=fine_decoder)
            outputs, scales = self.field.coefficients(
                p,
                dict(reference=context["ref_coarse"]),
                coarse,
                self.geometry.coarse_weights,
                frequency_convolution,
            )
            key = "coarse"
            if full and len(self.selected) != len(self.frequency):
                baseline, _ = self.base(p, values, context, "full", norms, fine_decoder)
                restored = {}
                for band, value in outputs.items():
                    near, w = self.plans[band]
                    restored[band] = sum(
                        value[:, :, near[:, k]] * w[:, k] for k in range(near.shape[1])
                    )
                outputs = restored
                key = "full"
            else:
                baseline = coarse
            self.field._target_frequency = self._frequency_tensors[key]
            result = self.field.apply_outputs(
                baseline,
                context["ref_" + key],
                context["phase_" + key],
                outputs,
                scales,
                self.geometry.views[key],
            )
            anchor = values[0][:, -2:].double()
            anchor = anchor / anchor.norm(dim=1, keepdim=True).clamp_min(1e-12)
            result = result * torch.complex(anchor[:, 0], -anchor[:, 1])[:, None, None]
            return (result, values[0]) if return_core else result

    def native_dense_prediction(
        self, p, context, return_core=False, frequency_convolution=None, fine_decoder=None
    ):
        """Evaluate the physical decoder and frequency network on the native grid."""
        values = self.neural_values(p)
        baseline, _ = self.base(p, values, context, "full", fine_decoder=fine_decoder)
        names = [
            "frequency_features",
            "absolute_frequency",
            "LF_nodes",
            "HF_nodes",
            "LF_blend",
            "HF_blend",
        ]
        old = {name: getattr(self.field, name) for name in names}
        old_plans = getattr(self.field, "native_offset_plans", None)
        try:
            if self._dense_field_grid is None:
                self.field.set_positive_grid(self.frequency)
                if hasattr(self.field, "configure_native_offsets"):
                    self.field.configure_native_offsets(
                        self.frequency, np.arange(len(self.frequency))
                    )
                self._dense_field_grid = {name: getattr(self.field, name) for name in names}
                if old_plans is not None:
                    self._dense_field_grid["native_offset_plans"] = self.field.native_offset_plans
            for name, value in self._dense_field_grid.items():
                setattr(self.field, name, value)
            outputs, scales = self.field.coefficients(
                p,
                dict(reference=context["ref_full"]),
                baseline,
                self.geometry.weights,
                frequency_convolution,
            )
            self.field._target_frequency = self._frequency_tensors["full"]
            result = self.field.apply_outputs(
                baseline,
                context["ref_full"],
                context["phase_full"],
                outputs,
                scales,
                self.geometry.views["full"],
            )
        finally:
            for name, value in old.items():
                setattr(self.field, name, value)
            if old_plans is not None:
                self.field.native_offset_plans = old_plans
        anchor = values[0][:, -2:].double()
        anchor = anchor / anchor.norm(dim=1, keepdim=True).clamp_min(1e-12)
        result = result * torch.complex(anchor[:, 0], -anchor[:, 1])[:, None, None]
        return (result, values[0]) if return_core else result

    @torch.no_grad()
    def parameter_context(self, raw11):
        """Build every condition from query parameters, without dataset access."""
        from .orbital_phase import make_analytic_context
        from .radial_inputs import extract_radial_inputs, radial_positions

        p = torch.as_tensor(raw11, dtype=torch.float64, device=self.geometry.weights.device)
        p = p[None] if p.ndim == 1 else p
        if p.ndim != 2 or p.shape[1] != 11:
            raise ValueError("Expected (batch,11) intrinsic parameters")
        f = np.r_[-self.frequency[::-1], self.frequency]
        signed = make_analytic_context(p, f, self.source, device=p.device)
        negative = np.flatnonzero((f < 0) & (abs(f) < 4.5 * FSTART[self.source]))
        positions = radial_positions(f, negative, FSTART[self.source])
        reference = signed["reference"][:, len(self.frequency) :]
        phase = signed["lf_phase"][:, 1]
        norms, inverse = self.geometry.native_constants(p, reference, phase, self.source != "BBH")
        selected = torch.as_tensor(self.selected, device=p.device)
        lf_take = torch.searchsorted(
            self.geometry.LF_ids, selected[self.coarse_frequency < 4.5 * FSTART[self.source]]
        )
        result = dict(
            ref_full=reference,
            phase_full=phase,
            ref_coarse=reference.index_select(-1, selected),
            phase_coarse=phase.index_select(1, lf_take),
            radial=extract_radial_inputs(signed["lf_phase"], positions),
            physical=physical_phase_conditioning(p, self.source),
            norm_LF=norms["LF"],
            norm_HF=norms["HF"],
        )
        if inverse is not None:
            result["white"] = inverse
        return result

    @torch.no_grad()
    def predict_signed(self, raw11):
        """Return all five l=2 modes on the preserved full signed-frequency grid."""
        positive = self(raw11, full=True)
        parity = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0], device=positive.device)
        negative = positive.flip((1, 2)).conj() * parity[None, :, None]
        return torch.cat((negative, positive), -1)


class NativeOffsetPositivePhysicsField(PositivePhysicsField):
    """Keep every convolution offset in original native-band index units."""

    def configure_native_offsets(self, frequency, selected):
        f = np.asarray(frequency)
        selected = np.asarray(selected)
        device = self.radial_frequencies.device
        self.native_offset_plans = {}
        for band in ("LF", "HF"):
            native = (
                np.flatnonzero(f < 4.5 * FSTART[self.source])
                if band == "LF"
                else np.flatnonzero(f > 3.5 * FSTART[self.source])
            )
            chosen = (
                selected[f[selected] < 4.5 * FSTART[self.source]]
                if band == "LF"
                else selected[f[selected] > 3.5 * FSTART[self.source]]
            )
            coordinates = np.searchsorted(native, chosen).astype(np.float64)
            layers = self.frequency_layers if band == "LF" else self.hf_frequency_layers
            if len(chosen) == len(native):
                self.native_offset_plans[band] = None
                continue
            plans = []
            for layer in layers:
                sides = []
                for sign in (-1, 1):
                    query = coordinates + sign * layer.dilation[0]
                    valid = (query >= 0) & (query <= len(native) - 1)
                    left = (np.searchsorted(coordinates, query, side="right") - 1).clip(
                        0, len(coordinates) - 2
                    )
                    fraction = (query - coordinates[left]) / (
                        coordinates[left + 1] - coordinates[left]
                    )
                    sides.append(
                        (
                            torch.as_tensor(left, device=device, dtype=torch.long),
                            torch.as_tensor(left + 1, device=device, dtype=torch.long),
                            torch.as_tensor(fraction * valid, device=device, dtype=torch.float32),
                            torch.as_tensor(valid, device=device, dtype=torch.float32),
                        )
                    )
                plans.append(sides)
            self.native_offset_plans[band] = plans

    def frequency_convolution(self, value, film, layers, projection):
        band = "LF" if layers is self.frequency_layers else "HF"
        plans = self.native_offset_plans[band]
        if plans is None:
            return PositivePhysicsField.frequency_convolution(value, film, layers, projection)
        for i, layer in enumerate(layers):
            filtered = torch.nn.functional.linear(value, layer.weight[:, :, 1], layer.bias)
            for kernel, (left, right, fraction, valid) in zip((0, 2), plans[i]):
                sampled = (
                    value[:, left] * (valid - fraction)[None, :, None]
                    + value[:, right] * fraction[None, :, None]
                )
                filtered = filtered + torch.nn.functional.linear(
                    sampled, layer.weight[:, :, kernel]
                )
            scale = 1 + 0.25 * torch.tanh(film[:, i, 0, None, :])
            shift = 0.25 * torch.tanh(film[:, i, 1, None, :])
            value = 0.5 * value + 0.5 * torch.sin(filtered * scale + shift)
        return projection(value).transpose(1, 2).double()
