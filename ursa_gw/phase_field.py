"""Phase-aware LF residual: model-relative amplitude/phase plus PN additive repair."""

import torch
from torch import nn

from .frequency_field import FREQUENCY_FIELD_KIND, FrequencyNeuralLFField

PHASE_AWARE_FIELD_KIND = "signed_LF_phase_amplitude_additive_v2"


class PhaseAwareNeuralLFField(FrequencyNeuralLFField):
    def __init__(
        self,
        source,
        frequency_hz,
        lf_indices,
        width=512,
        blocks=6,
        frequency_width=128,
        frequency_blocks=6,
        kind=PHASE_AWARE_FIELD_KIND,
        phase_aware=True,
    ):
        if kind != PHASE_AWARE_FIELD_KIND or phase_aware is not True:
            raise ValueError("Known model-relative amplitude/phase and additive LF field required")
        super().__init__(
            source,
            frequency_hz,
            lf_indices,
            width,
            blocks,
            frequency_width,
            frequency_blocks,
            kind=FREQUENCY_FIELD_KIND,
        )
        self.settings.update(kind=PHASE_AWARE_FIELD_KIND, phase_aware=True)
        self.frequency_stem = nn.Linear(self.frequency_features.shape[1] + 6 + 11, frequency_width)
        self.projection = nn.Linear(frequency_width, 20)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)


FULL_PHASE_FIELD_KIND = "signed_full_phase_amplitude_additive_v1"


class FullBandPhaseAwareField(PhaseAwareNeuralLFField):
    def __init__(
        self,
        source,
        frequency_hz,
        lf_indices,
        width=512,
        blocks=6,
        frequency_width=128,
        frequency_blocks=6,
        kind=FULL_PHASE_FIELD_KIND,
        phase_aware=True,
        full_band=True,
    ):
        if kind != FULL_PHASE_FIELD_KIND or phase_aware is not True or full_band is not True:
            raise ValueError("Known complete-band amplitude/phase plus additive field required")
        super().__init__(
            source,
            frequency_hz,
            lf_indices,
            width,
            blocks,
            frequency_width,
            frequency_blocks,
            kind=PHASE_AWARE_FIELD_KIND,
            phase_aware=True,
        )
        import numpy as np

        from .network import FSTART

        frequency = np.asarray(frequency_hz, np.float64)
        u = abs(frequency)
        f0 = FSTART[source]
        x = np.log(u / f0) / np.log(float(u.max()) / f0)
        bank = np.array([1.0, 2.0, 4.0, 8.0])
        angle = np.pi * x[:, None] * bank[None]
        low = 0.5 * (1 + np.cos(np.pi * np.clip(u / f0 - 3.5, 0, 1)))
        coordinate = np.c_[x, np.sign(frequency), np.sin(angle), np.cos(angle), low]
        self.indices = torch.arange(len(frequency), dtype=torch.long)
        self.frequency_features = torch.as_tensor(coordinate, dtype=torch.float32)
        self.window = torch.ones(len(frequency), dtype=torch.float64)
        self.register_buffer(
            "absolute_frequency", torch.as_tensor(u, dtype=torch.float64), persistent=False
        )
        self.frequency_stem = nn.Linear(coordinate.shape[1] + 3 + 11, frequency_width)
        self.settings.update(kind=FULL_PHASE_FIELD_KIND, full_band=True)
