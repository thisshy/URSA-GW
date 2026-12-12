"""Parameter-conditioned LF neural frequency field on the original signed grid."""

import math

import numpy as np
import torch
from torch import nn

from .network import FSTART, SOURCES, GatedPhaseBlock, feature_labels
from .physical_inputs import FEATURE_DIM
from .radial_inputs import RADIAL_INPUT_DIM

FREQUENCY_FIELD_KIND = "signed_LF_sine_film_v1"


class FrequencyNeuralLFField(nn.Module):
    def __init__(
        self,
        source,
        frequency_hz,
        lf_indices,
        width=512,
        blocks=6,
        frequency_width=128,
        frequency_blocks=6,
        kind=FREQUENCY_FIELD_KIND,
    ):
        super().__init__()
        if (
            source not in SOURCES
            or kind != FREQUENCY_FIELD_KIND
            or width < 64
            or frequency_width < 16
            or blocks < 1
            or frequency_blocks < 1
        ):
            raise ValueError("Known conditional LF neural field required")
        self.source = source
        self.settings = dict(
            kind=kind,
            source=source,
            width=int(width),
            blocks=int(blocks),
            frequency_width=int(frequency_width),
            frequency_blocks=int(frequency_blocks),
        )
        self.register_buffer("radial_frequencies", 2.0 ** torch.arange(6, dtype=torch.float32))
        self.register_buffer("spin_frequencies", 2.0 ** torch.arange(3, dtype=torch.float32))
        f = np.asarray(frequency_hz, np.float64)
        indices = np.concatenate(lf_indices)
        values = f[indices]
        u = abs(values)
        x = np.log(u / FSTART[source]) / math.log(4.5)
        bank = np.array([1.0, 2.0, 4.0, 8.0])
        phase = np.pi * x[:, None] * bank[None]
        coordinate = np.c_[x, np.sign(values), np.sin(phase), np.cos(phase)]
        window = 0.5 * (1 + np.cos(np.pi * np.clip(u / FSTART[source] - 3.5, 0, 1)))
        self.register_buffer(
            "indices", torch.as_tensor(indices, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "frequency_features", torch.as_tensor(coordinate, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "window", torch.as_tensor(window, dtype=torch.float64), persistent=False
        )
        dim = len(feature_labels(6, 3)) + FEATURE_DIM + RADIAL_INPUT_DIM + 1
        self.stem = nn.Linear(dim, width)
        self.encoder = nn.Sequential(*(GatedPhaseBlock(width) for _ in range(blocks)))
        self.norm = nn.LayerNorm(width)
        self.film = nn.Linear(width, frequency_blocks * 2 * frequency_width)
        self.frequency_stem = nn.Linear(coordinate.shape[1] + 6, frequency_width)
        self.frequency_layers = nn.ModuleList(
            nn.Linear(frequency_width, frequency_width) for _ in range(frequency_blocks)
        )
        self.projection = nn.Linear(frequency_width, 10)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)
