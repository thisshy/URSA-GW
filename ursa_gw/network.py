"""Five-mode shared surrogate and low/high frequency coefficient networks.

The physical labels and carrier phases use the source reference frequency:
BBH 5 Hz and NSBH/BNS 70 Hz.  No viewing angles enter the learned core.
"""

import math
from contextvars import ContextVar

import torch
from torch import nn

SOURCES = ("BBH", "NSBH", "BNS")
FSTART = {"BBH": 5.0, "NSBH": 70.0, "BNS": 70.0}
SOURCE_FEATURE_RANGES = {
    "BBH": (1.0, 6.0, 0.6, 0.6, 60.0, 60.0),
    "NSBH": (1.25, 5.0, 0.6, 0.2, 3.5, 12.0),
    "BNS": (1.0, 1.5, 0.2, 0.2, 2.0, 4.0),
}
MODE_RANKS = {
    "BBH": [1536, 1152, 768, 1152, 1536],
    "NSBH": [4096, 1536, 1024, 1536, 4096],
    "BNS": [3072, 1152, 768, 1152, 3072],
}


_SINGLE_FEATURES = ContextVar("single_waveform_features", default=None)


def feature_labels(radial_levels=6, spin_levels=3):
    labels = ["base:" + str(i) for i in range(27)]
    for trig in ("sin", "cos"):
        labels.extend(
            "radial:" + trig + ":base" + str(i) + ":level" + str(k)
            for i in (0, 1, 8, 9, 20, 21, 22, 23, 24)
            for k in range(radial_levels)
        )
    for trig in ("sin", "cos"):
        labels.extend(
            "spin:" + trig + ":base" + str(i) + ":level" + str(k)
            for i in (*range(2, 8), *range(10, 20))
            for k in range(spin_levels)
        )
    return tuple(labels + ["source:" + s for s in SOURCES])


def source_features(raw11, source, radial_frequencies, spin_frequencies):
    cached = _SINGLE_FEATURES.get()
    if cached is not None and raw11 is cached[0] and source == cached[1]:
        if (id(radial_frequencies), id(spin_frequencies)) in cached[2]:
            return cached[3]
    p = torch.as_tensor(raw11, device=radial_frequencies.device, dtype=radial_frequencies.dtype)
    if p.ndim == 1:
        p = p[None]
    if p.ndim != 2 or p.shape[1] != 11 or source not in SOURCES:
        raise ValueError("Known source and Nx11 parameters required")
    q, e = p[:, 0], p[:, 1]
    qlo, qhi, b1, b2, mlo, mhi = SOURCE_FEATURE_RANGES[source]
    s1, s2 = p[:, 2:5], p[:, 5:8]
    eta = q / (1 + q).square()
    elo = qhi / (1 + qhi) ** 2
    ehi = qlo / (1 + qlo) ** 2
    n1, n2 = torch.linalg.vector_norm(s1, dim=-1), torch.linalg.vector_norm(s2, dim=-1)
    t1, t2 = (
        torch.linalg.vector_norm(s1[:, :2], dim=-1),
        torch.linalg.vector_norm(s2[:, :2], dim=-1),
    )
    ce = (q * s1[:, 2] + s2[:, 2]) / (q * b1 + b2)
    cp = torch.maximum(t1 / b1, ((4 * q + 3) / (4 + 3 * q)) / q * t2 / b1)
    raw = torch.cat(
        ((2 * (q - qlo) / (qhi - qlo) - 1)[:, None], (10 * e - 1)[:, None], s1 / b1, s2 / b2), -1
    )
    derived = torch.stack(
        (
            2 * (eta - elo) / (ehi - elo) - 1,
            50 * e.square() - 1,
            ce,
            2 * n1 / b1 - 1,
            2 * n2 / b2 - 1,
            2 * t1 / b1 - 1,
            2 * t2 / b2 - 1,
            (s1 * s2).sum(-1) / (b1 * b2),
            (s1[:, :2] * s2[:, :2]).sum(-1) / (b1 * b2),
            (s1[:, 0] * s2[:, 1] - s1[:, 1] * s2[:, 0]) / (b1 * b2),
            (s1[:, 2] / b1 - s2[:, 2] / b2) / 2,
            2 * cp - 1,
        ),
        -1,
    )
    mass = (
        torch.zeros_like(q)
        if source == "BBH"
        else 2 * torch.log(p[:, 8] / mlo) / math.log(mhi / mlo) - 1
    )
    chirp = torch.zeros_like(q) if source == "BBH" else mass + 0.6 * torch.log(eta / 0.25)
    x1, x2 = q / (1 + q), 1 / (1 + q)
    tidal = (16 / 13) * (
        (12 - 11 * x1) * x1.pow(4) * p[:, 9] + (12 - 11 * x2) * x2.pow(4) * p[:, 10]
    )
    l1 = p[:, 9] / 500 - 1 if source == "BNS" else torch.zeros_like(q)
    l2 = p[:, 10] / 500 - 1 if source != "BBH" else torch.zeros_like(q)
    lt = tidal / 500 - 1 if source != "BBH" else torch.zeros_like(q)
    base = torch.cat(
        (
            raw,
            derived,
            torch.stack((mass, chirp, l1, l2, lt, (e / 0.2).pow(4), (e / 0.2).pow(6)), -1),
        ),
        -1,
    )
    radial = torch.cat((base[:, :2], base[:, 8:10], base[:, 20:25]), -1)
    spin = torch.cat((base[:, 2:8], base[:, 10:20]), -1)
    ra = math.pi * radial[..., None] * radial_frequencies
    sa = math.pi * spin[..., None] * spin_frequencies
    identity = torch.zeros((len(p), 3), device=p.device, dtype=p.dtype)
    identity[:, SOURCES.index(source)] = 1
    return torch.cat(
        (
            base,
            ra.sin().flatten(1),
            ra.cos().flatten(1),
            sa.sin().flatten(1),
            sa.cos().flatten(1),
            identity,
        ),
        -1,
    )


def physical_phase_features(raw11, source):
    cached = _SINGLE_FEATURES.get()
    if cached is not None and raw11 is cached[0] and source == cached[1]:
        return cached[4][:, :56]
    p = torch.as_tensor(raw11, dtype=torch.float64)
    if p.ndim == 1:
        p = p[None]
    q, e = p[:, 0], p[:, 1]
    eta = q / (1 + q).square()
    v = (torch.pi * p[:, 8] * 4.925490947641267e-6 * FSTART[source]).pow(1 / 3)
    chi = (q * p[:, 4] + p[:, 7]) / (1 + q)
    e2 = e.square()
    scales = torch.stack(
        (
            e2 / (eta * v.pow(3)),
            e2.square() / (eta * v.pow(3)),
            e2 / (eta * v),
            e2 * chi / (eta * v.square()),
        ),
        -1,
    )
    bank = torch.exp2(torch.arange(-5, 2, device=p.device, dtype=torch.float64))
    angles = scales[..., None] * bank
    return torch.cat((angles.sin().flatten(1), angles.cos().flatten(1)), -1).float()


class GatedResidual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.up = nn.Linear(width, 4 * width)
        self.down = nn.Linear(2 * width, width)
        self.scale = nn.Parameter(torch.full((width,), 0.1))

    def forward(self, x):
        content, gate = self.up(self.norm(x)).chunk(2, -1)
        return x + self.scale * self.down(content * nn.functional.silu(gate))


class GatedPhaseBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.gate = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, width)

    def forward(self, x):
        value, gate = self.gate(self.norm(x)).chunk(2, -1)
        return x + 0.5 * self.out(value * nn.functional.silu(gate))


class SourceHead(nn.Module):
    def __init__(
        self,
        width,
        rank,
        adapter_blocks=2,
        groups=4,
        head_blocks=1,
        auxiliary_dim=12,
        unit_anchor=True,
    ):
        super().__init__()
        self.rank = int(rank)
        self.auxiliary_dim = int(auxiliary_dim)
        self.unit_anchor = bool(unit_anchor)
        self.adapter = nn.Sequential(*(GatedResidual(width) for _ in range(adapter_blocks)))
        self.norm = nn.LayerNorm(width)
        self.amp = nn.Linear(width, 5)
        self.phase = nn.Linear(width, 5)
        self.anchor = nn.Linear(width, 2)
        sizes = [rank // groups + (i < rank % groups) for i in range(groups)]
        self.complex_groups = nn.ModuleList(
            nn.Sequential(*(GatedResidual(width) for _ in range(head_blocks)), nn.Linear(width, n))
            for n in sizes
        )
        if auxiliary_dim != 12:
            raise ValueError("Candidate auxiliary layout is amp5, phase5, PCA blocks, anchor2")
        for layer in (self.amp, self.phase, self.anchor, *(h[-1] for h in self.complex_groups)):
            nn.init.normal_(layer.weight, std=1e-4)
            nn.init.zeros_(layer.bias)
        if self.unit_anchor:
            with torch.no_grad():
                self.anchor.bias[0] = 1.0

    def forward(self, hidden):
        x = self.norm(self.adapter(hidden))
        anchor = self.anchor(x)
        if self.unit_anchor:
            anchor = nn.functional.normalize(anchor, dim=-1, eps=1e-6)
        return torch.cat(
            (self.amp(x), self.phase(x), *(h(x) for h in self.complex_groups), anchor), -1
        )


class MultiModeNet(nn.Module):
    ARCHITECTURE = "v231_shared_five_l2_modes_gated_v1"

    def __init__(
        self,
        mode_ranks=None,
        width=1024,
        blocks=32,
        adapter_blocks=2,
        complex_groups=4,
        complex_head_blocks=1,
        fourier_features=6,
        spin_fourier_features=3,
        auxiliary_dim=12,
        unit_anchor=True,
        main_phase_features=False,
        main_exact_radial_inputs=False,
        main_radial_layout=None,
        **unused,
    ):
        super().__init__()
        mode_ranks = mode_ranks or MODE_RANKS
        self.register_buffer(
            "frequencies", 2.0 ** torch.arange(fourier_features, dtype=torch.float32)
        )
        self.register_buffer(
            "_spin_frequencies",
            2.0 ** torch.arange(spin_fourier_features, dtype=torch.float32),
            persistent=False,
        )
        self.feature_dim = len(feature_labels(fourier_features, spin_fourier_features))
        self.stem = nn.Linear(self.feature_dim, width)
        self.shared = nn.Sequential(*(GatedResidual(width) for _ in range(blocks)))
        self.norm = nn.LayerNorm(width)
        self.heads = nn.ModuleDict(
            {
                s: SourceHead(
                    width,
                    sum(mode_ranks[s]),
                    adapter_blocks,
                    complex_groups,
                    complex_head_blocks,
                    auxiliary_dim,
                    unit_anchor,
                )
                for s in SOURCES
            }
        )
        self.settings = dict(
            architecture=self.ARCHITECTURE,
            mode_ranks=mode_ranks,
            width=width,
            blocks=blocks,
            adapter_blocks=adapter_blocks,
            complex_groups=complex_groups,
            complex_head_blocks=complex_head_blocks,
            fourier_features=fourier_features,
            spin_fourier_features=spin_fourier_features,
            auxiliary_dim=auxiliary_dim,
            unit_anchor=unit_anchor,
            source_fref_hz=FSTART,
            feature_mode="source_scaled",
        )
        self.main_phase_features = bool(main_phase_features)
        if self.main_phase_features:
            from .physical_inputs import FEATURE_DIM, FEATURE_LAYOUT

            self.phase_stem = nn.Linear(FEATURE_DIM, width, bias=False)
            nn.init.zeros_(self.phase_stem.weight)
            self.settings.update(
                main_phase_features=True,
                main_phase_feature_layout=FEATURE_LAYOUT,
                main_phase_feature_dim=FEATURE_DIM,
                feature_mode="source_scaled_plus_physical_phase_stem",
            )
        self.main_exact_radial_inputs = bool(main_exact_radial_inputs)
        self.main_radial_stems = nn.ModuleDict()
        if self.main_exact_radial_inputs:
            from .radial_inputs import RADIAL_INPUT_DIM, RADIAL_INPUT_LAYOUT

            if main_radial_layout not in (None, RADIAL_INPUT_LAYOUT):
                raise ValueError("Known main radial input layout required")
            for source in SOURCES:
                layer = nn.Linear(RADIAL_INPUT_DIM, width, bias=False)
                nn.init.zeros_(layer.weight)
                self.main_radial_stems[source] = layer
            self.settings.update(
                main_exact_radial_inputs=True,
                main_radial_layout=RADIAL_INPUT_LAYOUT,
                main_radial_input_dim=RADIAL_INPUT_DIM,
                feature_mode="source_scaled_plus_physical_and_exact_radial_stems",
            )

    def input_features(self, raw11, source):
        return source_features(raw11, source, self.frequencies, self._spin_frequencies)

    def forward_hidden(self, raw11, source):
        hidden = self.stem(self.input_features(raw11, source))
        if self.main_phase_features:
            raw = torch.as_tensor(raw11, device=self.frequencies.device, dtype=torch.float64)
            from .physical_inputs import physical_phase_conditioning

            hidden = hidden + self.phase_stem(physical_phase_conditioning(raw, source))
        if self.main_exact_radial_inputs:
            from .radial_inputs import current_radial_inputs

            raw = torch.as_tensor(raw11, device=self.frequencies.device, dtype=torch.float64)
            hidden = hidden + self.main_radial_stems[source](current_radial_inputs(raw, source))
        return self.norm(self.shared(hidden))

    def forward(self, raw11, source):
        return self.heads[source](self.forward_hidden(raw11, source))


class CorrectionNet(nn.Module):
    def __init__(
        self,
        source,
        band,
        width=1024,
        blocks=6,
        fourier_features=6,
        spin_fourier_features=3,
        zero_tidal_feature=False,
        physical_phase_inputs=False,
        **unused,
    ):
        super().__init__()
        if band not in ("LF", "HF") or source not in SOURCES:
            raise ValueError("Known source and LF/HF required")
        self.source, self.band = source, band
        self.zero_tidal_feature = bool(zero_tidal_feature)
        self.register_buffer(
            "frequencies", 2.0 ** torch.arange(fourier_features, dtype=torch.float32)
        )
        self.register_buffer(
            "_spin_frequencies",
            2.0 ** torch.arange(spin_fourier_features, dtype=torch.float32),
            persistent=False,
        )
        self.output_dim = 960 if band == "LF" else 320
        nfeatures = (
            len(feature_labels(fourier_features, spin_fourier_features))
            + 56
            + int(zero_tidal_feature)
        )
        self.stem = nn.Sequential(nn.Linear(nfeatures, width), nn.SiLU())
        self.blocks = nn.Sequential(*(GatedPhaseBlock(width) for _ in range(blocks)))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, self.output_dim, dtype=torch.float64)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer("coefficient_scale", torch.ones(self.output_dim, dtype=torch.float64))
        self.settings = dict(
            source=source,
            band=band,
            width=width,
            blocks=blocks,
            fourier_features=fourier_features,
            spin_fourier_features=spin_fourier_features,
            zero_tidal_feature=zero_tidal_feature,
            source_fref_hz=FSTART[source],
        )
        self.physical_phase_inputs = bool(physical_phase_inputs)
        if self.physical_phase_inputs:
            from .physical_inputs import FEATURE_DIM, FEATURE_LAYOUT

            self.phase_stem = nn.Linear(FEATURE_DIM, width, bias=False)
            nn.init.zeros_(self.phase_stem.weight)
            self.settings.update(
                physical_phase_inputs=True,
                physical_phase_feature_layout=FEATURE_LAYOUT,
                physical_phase_feature_dim=FEATURE_DIM,
            )

    def input_features(self, raw11):
        raw = torch.as_tensor(raw11, device=self.frequencies.device, dtype=torch.float64)
        if raw.ndim == 1:
            raw = raw[None]
        values = [
            source_features(raw, self.source, self.frequencies, self._spin_frequencies),
            physical_phase_features(raw, self.source),
        ]
        if self.zero_tidal_feature:
            values.append(((raw[:, 9:10] == 0) & (raw[:, 10:11] == 0)).float())
        return torch.cat(values, -1)

    def standardized_coefficients(self, raw11):
        features = self.input_features(raw11)
        if self.physical_phase_inputs:
            from .physical_inputs import physical_phase_conditioning

            raw = torch.as_tensor(raw11, device=self.frequencies.device, dtype=torch.float64)
            hidden = torch.nn.functional.silu(
                self.stem[0](features)
                + self.phase_stem(physical_phase_conditioning(raw, self.source))
            )
        else:
            hidden = self.stem(features)
        return self.head(self.norm(self.blocks(hidden)).double())

    def forward(self, raw11):
        return self.standardized_coefficients(raw11) * self.coefficient_scale
