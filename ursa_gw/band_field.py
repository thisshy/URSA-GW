"""Separate LF/HF convolution residuals with exact radial and E-pair physics.

Only the parameter PN carrier, the current neural waveform and its five-mode
symmetry enter the network. The side carriers retain the original e factors.
"""

from copy import deepcopy

import numpy as np
import torch
from torch import nn

from .network import FSTART
from .phase_field import FULL_PHASE_FIELD_KIND, FullBandPhaseAwareField

PHYSICS_CONV_FIELD_KIND = "signed_band_radial_Epair_conv_v1"


class PhysicsBandConvField(FullBandPhaseAwareField):
    def __init__(
        self,
        source,
        frequency_hz,
        lf_indices,
        width=512,
        blocks=6,
        frequency_width=256,
        frequency_blocks=6,
        kind=PHYSICS_CONV_FIELD_KIND,
        phase_aware=True,
        full_band=True,
        conv_dilations=None,
        hf_additive_floor=0.02,
        e_pair_gain=100.0,
    ):
        if kind != PHYSICS_CONV_FIELD_KIND:
            raise ValueError("Known physics band convolution field required")
        super().__init__(
            source,
            frequency_hz,
            lf_indices,
            width,
            blocks,
            frequency_width,
            frequency_blocks,
            kind=FULL_PHASE_FIELD_KIND,
            phase_aware=phase_aware,
            full_band=full_band,
        )
        frequency = np.asarray(frequency_hz, np.float64)
        half = len(frequency) // 2
        if len(frequency) % 2 or not np.allclose(
            frequency[:half], -frequency[half:][::-1], rtol=0, atol=1e-10
        ):
            raise ValueError("Original paired signed-frequency grid required")
        dilation = (
            [4**i for i in range(frequency_blocks)]
            if conv_dilations is None
            else list(conv_dilations)
        )
        if len(dilation) != frequency_blocks or any(int(x) != x or x < 1 for x in dilation):
            raise ValueError("Positive integer dilations required")
        if not 0 < hf_additive_floor <= 1 or not 1 <= e_pair_gain <= 1000:
            raise ValueError("Positive protected additive floor and symmetry gain required")
        self.hf_additive_floor = float(hf_additive_floor)
        self.e_pair_gain = float(e_pair_gain)
        self.hf_frequency_stem = deepcopy(self.frequency_stem)
        self.hf_film = deepcopy(self.film)
        self.frequency_layers = nn.ModuleList(
            nn.Conv1d(frequency_width, frequency_width, 3, padding=int(d), dilation=int(d))
            for d in dilation
        )
        self.hf_frequency_layers = nn.ModuleList(
            nn.Conv1d(frequency_width, frequency_width, 3, padding=int(d), dilation=int(d))
            for d in dilation
        )
        self.projection = nn.Linear(frequency_width, 40)
        self.hf_projection = nn.Linear(frequency_width, 20)
        for projection in (self.projection, self.hf_projection):
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)
        self.e_pair_strength = nn.Parameter(torch.zeros(()))
        self.register_buffer(
            "mode_parity",
            torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0], dtype=torch.float64)[None, :, None],
            persistent=False,
        )
        lf = torch.as_tensor(lf_indices, dtype=torch.long).flatten()
        hf = torch.as_tensor(
            np.flatnonzero(abs(frequency) > 3.5 * FSTART[source]), dtype=torch.long
        )
        low = 0.5 * (1 + np.cos(np.pi * np.clip(abs(frequency) / FSTART[source] - 3.5, 0, 1)))
        self.register_buffer("LF_nodes", lf, persistent=False)
        self.register_buffer("HF_nodes", hf, persistent=False)
        self.register_buffer(
            "LF_blend", torch.as_tensor(low[lf.numpy()], dtype=torch.float64), persistent=False
        )
        self.register_buffer(
            "HF_blend", torch.as_tensor(1 - low[hf.numpy()], dtype=torch.float64), persistent=False
        )
        self.settings.update(
            kind=PHYSICS_CONV_FIELD_KIND,
            conv_dilations=dilation,
            hf_additive_floor=self.hf_additive_floor,
            e_pair_gain=self.e_pair_gain,
        )

    def E_pair(self, wave):
        return 0.5 * (wave + self.mode_parity * wave.flip((1, 2)).conj())

    @staticmethod
    def frequency_convolution(value, film, layers, projection):
        batch, nodes, channels = value.shape
        half = nodes // 2
        if nodes % 2:
            raise ValueError("Balanced signed band required")
        # Both signs run in increasing absolute frequency. No convolution crosses
        # the missing zero-frequency interval or the other band's outer edge.
        value = (
            torch.stack((value[:, :half].flip(1), value[:, half:]), 1)
            .permute(0, 1, 3, 2)
            .reshape(2 * batch, channels, half)
        )
        conditioning = film.repeat_interleave(2, 0)
        for i, layer in enumerate(layers):
            scale = 1 + 0.25 * torch.tanh(conditioning[:, i, 0, :, None])
            shift = 0.25 * torch.tanh(conditioning[:, i, 1, :, None])
            value = 0.5 * value + 0.5 * torch.sin(layer(value) * scale + shift)
        value = value.reshape(batch, 2, channels, half).permute(0, 1, 3, 2)
        value = torch.cat((value[:, 0].flip(1), value[:, 1]), 1)
        return projection(value).transpose(1, 2).double()

    def band_inputs(self, p, context, baseline, quadrature, index):
        base = baseline.index_select(-1, index)
        reference = context["reference"].index_select(-1, index)
        w = quadrature[index]
        energy = (base.abs().square() * w).sum((-2, -1)).clamp_min(1e-300)
        reference_norm = (reference.abs().square() * w).sum(-1).clamp_min(1e-300).sqrt()
        unit = reference * (energy.sqrt() / reference_norm)[:, None]
        envelope = (base.abs().square().sum(1) + (energy / w.sum())[:, None] * 1e-10).sqrt()
        reference_phase = reference / reference.abs().clamp_min(1e-150)
        relative = base * reference_phase.conj()[:, None] / envelope[:, None]
        phase = torch.cat((relative.real, relative.imag), 1).transpose(1, 2).float()
        log_envelope = (
            torch.log(envelope / unit.abs().clamp_min(1e-150)).clamp(-12, 12)[:, :, None] / 6
        )
        v = (
            torch.pi * p[:, 8, None] * 4.925490947641267e-6 * self.absolute_frequency[index][None]
        ).pow(1 / 3)
        mass_frequency = torch.stack((v / 2, v.square() / 4, torch.log(v) / 3), -1).float()
        coordinate = self.frequency_features[index][None].expand(len(p), -1, -1)
        return (
            base,
            unit,
            envelope,
            reference_phase,
            torch.cat((coordinate, mass_frequency, phase, log_envelope.float()), -1),
        )
