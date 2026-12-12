"""Source-specific spline coefficients and local corrections."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn

from .network import CorrectionNet
from .physical_inputs import FEATURE_DIM, physical_phase_conditioning

FINE_KIND = "five_mode_factorized_PN_refinement_v1"


class FineResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.path = nn.Sequential(
            nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, width)
        )
        self.gate = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

    def forward(self, value):
        return value + torch.tanh(self.gate) * self.path(self.norm(value))


class RefinedCorrectionNet(CorrectionNet):
    def __init__(
        self,
        source,
        band,
        fine_splines=1024,
        fine_width=256,
        fine_phase_inputs=True,
        fine_kind=FINE_KIND,
        fine_experts=1,
        fine_q_split=2.0,
        fine_q_width=0.2,
        fine_e_split=0.12,
        fine_e_width=0.02,
        fine_deep_blocks=0,
        fine_deep_coordinate="raw",
        fine_deep_gram_ridge=1e-6,
        fine_radial_inputs=False,
        fine_radial_layout=None,
        fine_deep_branches=1,
        **settings,
    ):
        if fine_kind != FINE_KIND or fine_splines < 4 or fine_width < 1:
            raise ValueError("Known positive fine-head layout required")
        if (
            fine_experts not in (1, 4)
            or not np.isfinite([fine_q_split, fine_q_width, fine_e_split, fine_e_width]).all()
            or fine_q_width <= 0
            or fine_e_width <= 0
        ):
            raise ValueError("Known finite precision partition required")
        super().__init__(source, band, **settings)
        self.fine_experts = int(fine_experts)
        self.fine_q_split = float(fine_q_split)
        self.fine_q_width = float(fine_q_width)
        self.fine_e_split = float(fine_e_split)
        self.fine_e_width = float(fine_e_width)
        self.coarse_spline_output_dim = self.output_dim
        self.fine_splines = int(fine_splines)
        self.fine_width = int(fine_width)
        self.fine_phase_inputs = bool(fine_phase_inputs)
        channels = 3 if band == "LF" else 1
        self.fine_output_dim = 20 * channels * self.fine_splines
        self.output_dim = self.coarse_spline_output_dim + self.fine_output_dim
        self.fine_trunk = nn.Sequential(
            nn.Linear(
                self.settings["width"] + (FEATURE_DIM if self.fine_phase_inputs else 0),
                self.fine_width,
            ),
            nn.SiLU(),
            nn.LayerNorm(self.fine_width),
        )
        self.fine_projection = nn.Linear(self.fine_width, self.fine_output_dim)
        nn.init.zeros_(self.fine_projection.weight)
        nn.init.zeros_(self.fine_projection.bias)
        self.extra_fine_trunks = nn.ModuleList(
            [deepcopy(self.fine_trunk) for _ in range(self.fine_experts - 1)]
        )
        self.extra_fine_projections = nn.ModuleList(
            [deepcopy(self.fine_projection) for _ in range(self.fine_experts - 1)]
        )
        self.fine_deep_blocks = int(fine_deep_blocks)
        self.fine_deep_branches = int(fine_deep_branches)
        if self.fine_deep_branches not in (1, 2) or (
            self.fine_deep_branches > 1 and not self.fine_deep_blocks
        ):
            raise ValueError("One or two complete deep fields per region required")
        if self.fine_deep_blocks not in (0, 6):
            raise ValueError("Known optional deep residual layout required")
        self.fine_deep_coordinate = str(fine_deep_coordinate)
        self.fine_deep_gram_ridge = float(fine_deep_gram_ridge)
        if (
            self.fine_deep_coordinate not in ("raw", "local_radial_cholesky_v1")
            or not np.isfinite(self.fine_deep_gram_ridge)
            or not 0 < self.fine_deep_gram_ridge < 1
        ):
            raise ValueError("Known finite local radial coordinate required")
        if self.fine_deep_coordinate != "raw":
            if band != "LF" or not self.fine_deep_blocks:
                raise ValueError("Local radial coordinates require new LF branches")
            self.output_dim += self.fine_output_dim

        self.fine_radial_inputs = bool(fine_radial_inputs)
        if self.fine_radial_inputs and not self.fine_deep_blocks:
            raise ValueError("Exact radial inputs attach to nonlinear residual branches")
        self.deep_fine_trunks = nn.ModuleList()
        self.deep_fine_projections = nn.ModuleList()
        self.deep_radial_adapters = nn.ModuleList()
        if self.fine_deep_blocks:
            for _ in range(self.fine_experts * self.fine_deep_branches):
                trunk = nn.Sequential(
                    nn.Linear(
                        self.settings["width"] + (FEATURE_DIM if self.fine_phase_inputs else 0),
                        self.fine_width,
                    ),
                    nn.SiLU(),
                    nn.LayerNorm(self.fine_width),
                    *[FineResidualBlock(self.fine_width) for _ in range(self.fine_deep_blocks)],
                )
                projection = nn.Linear(self.fine_width, self.fine_output_dim)
                nn.init.zeros_(projection.weight)
                nn.init.zeros_(projection.bias)
                self.deep_fine_trunks.append(trunk)
                self.deep_fine_projections.append(projection)

        if self.fine_radial_inputs:
            from .radial_inputs import RADIAL_INPUT_DIM

            for _ in range(self.fine_experts * self.fine_deep_branches):
                adapter = nn.Linear(RADIAL_INPUT_DIM, self.fine_width, bias=False)
                nn.init.zeros_(adapter.weight)
                self.deep_radial_adapters.append(adapter)
        self.register_buffer(
            "fine_coefficient_scale", torch.ones(self.fine_output_dim, dtype=torch.float64)
        )
        self.settings.update(
            fine_kind=FINE_KIND,
            fine_splines=self.fine_splines,
            fine_width=self.fine_width,
            fine_phase_inputs=self.fine_phase_inputs,
            fine_projection_precision="float32",
            fine_experts=self.fine_experts,
            fine_q_split=self.fine_q_split,
            fine_q_width=self.fine_q_width,
            fine_e_split=self.fine_e_split,
            fine_e_width=self.fine_e_width,
        )
        if self.fine_deep_blocks:
            self.settings["fine_deep_blocks"] = self.fine_deep_blocks
        if self.fine_deep_branches > 1:
            self.settings["fine_deep_branches"] = self.fine_deep_branches
        if self.fine_radial_inputs:
            from .radial_inputs import RADIAL_INPUT_LAYOUT

            if fine_radial_layout not in (None, RADIAL_INPUT_LAYOUT):
                raise ValueError("Known exact radial feature layout required")
            self.settings.update(fine_radial_inputs=True, fine_radial_layout=RADIAL_INPUT_LAYOUT)
        if self.fine_deep_coordinate != "raw":
            self.settings.update(
                fine_deep_coordinate=self.fine_deep_coordinate,
                fine_deep_gram_ridge=self.fine_deep_gram_ridge,
            )

    def _one_deep_coefficients(self, index, fine_input, raw11):
        trunk = self.deep_fine_trunks[index]
        if not self.fine_radial_inputs:
            return self.deep_fine_projections[index](trunk(fine_input)).double()
        from .radial_inputs import current_radial_inputs

        raw = torch.as_tensor(raw11, device=self.frequencies.device, dtype=torch.float64)
        features = current_radial_inputs(raw, self.source)
        hidden = trunk[0](fine_input) + self.deep_radial_adapters[index](features)
        for layer in list(trunk)[1:]:
            hidden = layer(hidden)
        return self.deep_fine_projections[index](hidden).double()

    def deep_coefficients(self, index, fine_input, raw11):
        output = self._one_deep_coefficients(index, fine_input, raw11)
        for branch in range(1, self.fine_deep_branches):
            output = output + self._one_deep_coefficients(
                index + branch * self.fine_experts, fine_input, raw11
            )
        return output

    def standardized_coefficients(self, raw11):
        features = self.input_features(raw11)
        condition = None
        if self.physical_phase_inputs or self.fine_phase_inputs:
            raw = torch.as_tensor(raw11, device=self.frequencies.device, dtype=torch.float64)
            condition = physical_phase_conditioning(raw, self.source)
        if self.physical_phase_inputs:
            hidden = torch.nn.functional.silu(self.stem[0](features) + self.phase_stem(condition))
        else:
            hidden = self.stem(features)
        hidden = self.norm(self.blocks(hidden))
        coarse_spline = self.head(hidden.double())
        fine_input = torch.cat((hidden, condition), -1) if self.fine_phase_inputs else hidden
        reference = self.fine_projection(self.fine_trunk(fine_input)).double()
        white = None
        deep_reference = None
        if self.fine_deep_blocks:
            deep_reference = self.deep_coefficients(0, fine_input, raw11)
            if self.fine_deep_coordinate == "raw":
                reference = reference + deep_reference
            else:
                white = deep_reference
        fine = reference
        if self.fine_experts == 4:
            raw = torch.as_tensor(raw11, device=self.frequencies.device, dtype=torch.float64)
            raw = raw[None] if raw.ndim == 1 else raw

            def blend(value):
                u = value.clamp(0.0, 1.0)
                return u.pow(3) * (10.0 - 15.0 * u + 6.0 * u.square())

            e = blend((raw[:, 1] - self.fine_e_split) / self.fine_e_width + 0.5)
            q = blend((raw[:, 0] - self.fine_q_split) / self.fine_q_width + 0.5)
            gates = torch.stack(((1 - e) * q, e * (1 - q), e * q), -1)
            # Cloned experts give exact zero differences at initialization.
            # All four regions remain C2 in q/e after they specialize.
            for i, (trunk, projection) in enumerate(
                zip(self.extra_fine_trunks, self.extra_fine_projections)
            ):
                value = projection(trunk(fine_input)).double()
                if self.fine_deep_blocks:
                    deep_value = self.deep_coefficients(i + 1, fine_input, raw11)
                    if self.fine_deep_coordinate == "raw":
                        value = value + deep_value
                    else:
                        white = white + gates[:, i, None] * (deep_value - deep_reference)
                fine = fine + gates[:, i, None] * (value - reference)
        return (
            torch.cat((coarse_spline, fine), -1) if white is None else torch.cat((coarse_spline, fine, white), -1)
        )

    def _inference_selected(self, raw11, region):
        """Evaluate one region where the C2 q/e gates give it unit weight."""
        if self.training or self.fine_experts != 4 or not 0 <= region < self.fine_experts:
            raise RuntimeError("Region specialization requires a frozen four-region head")
        features = self.input_features(raw11)
        condition = (
            physical_phase_conditioning(raw11, self.source)
            if self.physical_phase_inputs or self.fine_phase_inputs
            else None
        )
        if self.physical_phase_inputs:
            hidden = torch.nn.functional.silu(self.stem[0](features) + self.phase_stem(condition))
        else:
            hidden = self.stem(features)
        hidden = self.norm(self.blocks(hidden))
        coarse_spline = self.head(hidden.double())
        f = torch.cat((hidden, condition), -1) if self.fine_phase_inputs else hidden
        if region == 0:
            fine = self.fine_projection(self.fine_trunk(f)).double()
        else:
            fine = self.extra_fine_projections[region - 1](
                self.extra_fine_trunks[region - 1](f)
            ).double()
        if not self.fine_deep_blocks:
            return torch.cat(
                (coarse_spline * self.coefficient_scale, fine * self.fine_coefficient_scale), -1
            )
        deep = self.deep_coefficients(region, f, raw11)
        if self.fine_deep_coordinate == "raw":
            fine = fine + deep
            return torch.cat(
                (coarse_spline * self.coefficient_scale, fine * self.fine_coefficient_scale), -1
            )
        return torch.cat(
            (
                coarse_spline * self.coefficient_scale,
                fine * self.fine_coefficient_scale,
                deep * self.fine_coefficient_scale,
            ),
            -1,
        )

    def forward(self, raw11):
        output = self.standardized_coefficients(raw11)
        fine = (
            output[:, self.coarse_spline_output_dim :].reshape(len(output), -1, self.fine_output_dim)
            * self.fine_coefficient_scale
        )
        return torch.cat(
            (
                output[:, : self.coarse_spline_output_dim] * self.coefficient_scale,
                fine.reshape(len(output), -1),
            ),
            -1,
        )
