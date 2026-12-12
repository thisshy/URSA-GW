"""Resident CUDA inference for the trained five-mode checkpoints."""

from collections import deque
from copy import copy
from functools import partial
from math import prod
from operator import index
from threading import RLock

import numpy as np
import torch
import torch.nn.functional as F

from .band_inputs import BandInputPlan
from .basis_projection import HalfPositiveDecoder, pack_half_linears
from .convolution_kernel import ProjectedFrequencyConvolution
from .cuda_graph import _WaveformGraph
from .interpolation import interpolate_modes
from .mass_scaling import MPC_SECONDS, MTSUN_SECONDS, _batch_values
from .modal_reconstruction import FusedFullBase
from .network import _SINGLE_FEATURES, source_features
from .parameter_regions import coefficients, route_for
from .parameters import validate
from .post_newtonian import fill_pn_coefficients
from .projection import fill_scalar_harmonics
from .radial_kernel import FusedDeviceRadialPhase
from .spectral_model import local_plan
from .spectral_reconstruction import FusedFieldOutput, project_modes


def _inference_view(module):
    """Give packed forwards and grid buffers their own module attributes."""
    view = copy(module)
    view._modules = {
        name: _inference_view(child) if child is not None else None
        for name, child in module._modules.items()
    }
    view._buffers = module._buffers.copy()
    return view


def _subset(frequency, nodes):
    if not 32 <= nodes <= len(frequency):
        raise ValueError("Select at least 32 and at most the original number of frequency nodes.")
    indices = np.rint(np.linspace(0, len(frequency) - 1, nodes)).astype(np.int64)
    boundary = np.searchsorted(frequency, np.array([3.5, 4.5]) * frequency[0])
    return np.unique(np.r_[indices, boundary - 1, boundary])


def _batch_amplitude(parameters, distance_mpc):
    if distance_mpc is None:
        return None
    distance = _batch_values(
        distance_mpc, len(parameters), "luminosity_distance_mpc", positive=True
    )
    return (parameters[:, 8] * MTSUN_SECONDS) ** 2 / (distance * MPC_SECONDS)


class _BatchOutput:
    """Reorder outputs on-device and transfer one contiguous host array."""

    def __init__(self, parameters, batches, frequency_count, device, distance_mpc):
        self.stream = torch.cuda.current_stream(device)
        self.pending = {}
        self.offset = 0
        order = np.concatenate([rows for rows, _ in batches])
        self.order = torch.as_tensor(order, device=device)
        amplitude = _batch_amplitude(parameters, distance_mpc)
        self.amplitude = (
            None if amplitude is None else torch.as_tensor(amplitude[order], device=device)
        )
        self.values = torch.empty(
            (len(parameters), 2, frequency_count), device=device, dtype=torch.complex128
        )

    def __enter__(self):
        return self

    def before_reuse(self, key):
        event = self.pending.pop(key, None)
        if event is not None:
            event.synchronize()

    def add(self, key, count, values):
        section = slice(self.offset, self.offset + count)
        piece = values.reshape(-1, 2, values.shape[-1])[:count]
        if self.amplitude is not None:
            piece = piece * self.amplitude[section, None, None]
        self.values.index_copy_(0, self.order[section], piece)
        self.offset += count
        event = torch.cuda.Event(blocking=True)
        event.record(self.stream)
        self.pending[key] = event

    def to_host(self):
        host = torch.empty(self.values.shape, dtype=self.values.dtype, pin_memory=True)
        host.copy_(self.values, non_blocking=True)
        self.stream.synchronize()
        return host.numpy()

    def __exit__(self, kind, value, traceback):
        if kind is not None:
            self.stream.synchronize()


class _RegionGraph(_WaveformGraph):
    def __init__(self, runner, example, route):
        self.runner = runner
        self.region_route = route
        self._request_count = runner.batch_size
        super().__init__(
            runner.model,
            example,
            device_radial=True,
            fused_frequency_field=True,
            fused_geometry=True,
            host_features=True,
        )

    def _create_field_plan(self, model):
        return self.runner.field_plan

    @staticmethod
    def _create_radial_plan(frequency, f0, device):
        return FusedDeviceRadialPhase(frequency, f0, device)

    def _allocate_inputs(self, sizes, kinds, device):
        sizes = list(sizes)
        sizes[2] = (0,)
        layout = []
        offset = 0
        for shape, dtype in zip(sizes, kinds, strict=True):
            item = torch.empty((), dtype=dtype).element_size()
            offset = ((offset + item - 1) // item) * item
            size = prod(shape) * item
            layout.append((offset, size, shape, dtype))
            offset += size
        self._host_request = torch.empty(offset, dtype=torch.uint8, pin_memory=True)
        self._device_request = torch.empty(offset, dtype=torch.uint8, device=device)

        def views(buffer):
            return [
                buffer[start : start + length].view(dtype).view(shape)
                for start, length, shape, dtype in layout
            ]

        host = views(self._host_request)
        self._host_parameters = host[0].numpy()
        self._host_pn = host[1].numpy()
        self._host_angles = host[3].numpy()
        self._host_features = host[4].numpy()
        return host, views(self._device_request)

    def _upload(self):
        self._device_request.copy_(self._host_request, non_blocking=True)

    def _capture_output(self):
        if self.runner.capture_result:
            self.host_result.copy_(self.output, non_blocking=True)

    def _prepare(self, parameters, inclination, azimuth, polarization):
        if self.runner.batch_size == 1:
            raw = parameters[0]
            pn = self._host_pn[0]
            np.copyto(self._host_parameters[0], raw)
            fill_pn_coefficients(raw, pn)
            fill_scalar_harmonics(inclination, azimuth, polarization, self._host_angles)
            self.input_features.fill(raw, pn, self._host_features[0])
            return

        count = len(parameters)
        self._host_parameters[:count] = parameters
        for raw, pn, features in zip(
            parameters, self._host_pn[:count], self._host_features[:count], strict=True
        ):
            fill_pn_coefficients(raw, pn)
            self.input_features.fill(raw, pn, features)
        self._host_parameters[count:] = self._host_parameters[count - 1]
        self._host_pn[count:] = self._host_pn[count - 1]
        self._host_features[count:] = self._host_features[count - 1]
        fill_scalar_harmonics(inclination, azimuth, polarization, self._host_angles[0])
        self._host_angles[1:] = self._host_angles[0]

    def _parallel_values(self, p):
        active, regions, hf = self.region_route
        model = self.model
        parent = torch.cuda.current_stream(p.device)
        stage = [
            (model.core, None),
            *((model.lf[i], r) for i, r in zip(active, regions, strict=True)),
            (model.hf, hf),
        ]
        streams = self.runner.neural_streams[: len(stage)]
        values = []
        for stream, (head, region) in zip(streams, stage, strict=True):
            stream.wait_stream(parent)
            with torch.cuda.stream(stream):
                value = head(p, model.source) if region is None else coefficients(head, p, region)
                values.append(value)
        for stream in streams:
            parent.wait_stream(stream)
        lf = values[1] if len(active) == 1 else (values[1] + values[2]) / 2
        return values[0], lf, values[-1]

    def _field_band(self, p, name, base, reference, measure, hidden):
        field = self.model.field
        low = name == "LF"
        features, scale = self.runner.band_inputs(name, p, base, reference, measure)
        stem = field.frequency_stem if low else field.hf_frequency_stem
        projection = field.projection if low else field.hf_projection
        film_layer = field.film if low else field.hf_film
        layers = field.frequency_layers if low else field.hf_frequency_layers
        film = film_layer(hidden).reshape(len(p), len(layers), 2, -1)
        output = self.frequency_convolution(name, torch.sin(8 * stem(features)), film, projection)
        return output, scale

    def _forward(self, project=True):
        p, pn, _, weights, features = self.inputs
        runner = self.runner
        ref_stream, geom_stream, encode_stream, field_stream = runner.stage_streams
        parent = torch.cuda.current_stream(p.device)
        ref_stream.wait_stream(parent)
        with torch.cuda.stream(ref_stream):
            ref = self.reference(p, pn)[:, : -len(self.feature_frequency)]
        phase = self.radial_plan(p, pn)
        geom_stream.wait_stream(parent)
        geom_stream.wait_stream(ref_stream)
        with torch.cuda.stream(geom_stream):
            norms, white = self.spline_constants(ref, phase)

        radial = phase.index_select(1, self.radial_ids).index_select(2, self.sideband_ids).conj()
        radial = torch.cat((radial.real.flatten(1), radial.imag.flatten(1)), -1).float()
        width = self.input_features.source_size
        physical = features[:, width:]
        memo = (p, self.source, self.feature_banks, features[:, :width], physical)
        field = self.model.field
        encode_stream.wait_stream(parent)
        token = _SINGLE_FEATURES.set(memo)
        try:
            with self.model.condition(p, {"physical": physical, "radial": radial}):
                with torch.cuda.stream(encode_stream):
                    zero = (p[:, 9:] == 0.0).all(-1).float()[:, None]
                    x = torch.cat(
                        (
                            source_features(
                                p, self.source, field.radial_frequencies, field.spin_frequencies
                            ),
                            physical,
                            radial,
                            zero,
                        ),
                        -1,
                    )
                    hidden = field.norm(field.encoder(F.silu(field.stem(x))))
                values = self._parallel_values(p)
        finally:
            _SINGLE_FEATURES.reset(token)

        parent.wait_stream(geom_stream)
        context = dict(
            ref_full=ref, phase_full=phase, norm_LF=norms["LF"], norm_HF=norms["HF"], white=white
        )
        if not runner.native_field:
            context["ref_coarse"] = ref.index_select(-1, self.selected)
            context["phase_coarse"] = phase.index_select(1, self.coarse_low)
        baseline = runner.base_plan(p, values, context)
        if runner.native_field:
            field_base, field_ref, measure = baseline, ref, self.model.geometry.weights
        else:
            field_base = (
                baseline if runner.regrid is not None else baseline.index_select(-1, self.selected)
            )
            field_ref = context["ref_coarse"]
            measure = self.model.geometry.coarse_weights

        parent.wait_stream(encode_stream)
        field_stream.wait_stream(parent)
        with torch.cuda.stream(field_stream):
            low, low_scale = self._field_band(p, "LF", field_base, field_ref, measure, hidden)
        high, high_scale = self._field_band(p, "HF", field_base, field_ref, measure, hidden)
        parent.wait_stream(field_stream)

        modes = runner.field_output(
            values[0],
            baseline,
            context["ref_" + runner.key],
            context["phase_" + runner.key],
            {"LF": low, "HF": high},
            {"LF": low_scale, "HF": high_scale},
        )
        if runner.regrid is not None:
            modes = interpolate_modes(modes, field_ref, ref, *runner.regrid)
        polarizations = project_modes(modes, weights) if project else None
        return polarizations, modes[0] if runner.batch_size == 1 else modes


class FidelityWaveformCUDA:
    """Serve the trained checkpoints on their original frequency output grid.

    Use warm() with representative rows before measuring resident latency. Each
    distinct correction route has its own CUDA graph. Optional internal node
    reduction interpolates carrier-demodulated modes back to the original grid.
    Activation factors, when provided, must belong to the loaded checkpoint.
    Set batch_size greater than one to evaluate a route with shared matrix
    multiplications. predict_batch returns both polarizations in input order.
    """

    @torch.no_grad()
    def __init__(
        self,
        model,
        example,
        *,
        frequency_nodes=None,
        expose_modes=False,
        weight_precision="fp16",
        activation_factors=None,
        rank_tolerance=8e-4,
        batch_size=1,
    ):
        self.batch_size = index(batch_size)
        if self.batch_size < 1:
            raise ValueError("Expected a positive resident batch size.")
        self.source = model.source
        self.device = model.geometry.weights.device
        if self.device.type != "cuda":
            raise ValueError("A loaded CUDA model is required.")
        if weight_precision not in ("fp16", "int8", "int8-dot"):
            raise ValueError("Expected fp16, int8 or int8-dot weight storage.")
        if activation_factors is not None and (weight_precision == "fp16" or rank_tolerance <= 0.0):
            raise ValueError("Layer factors require INT8 weights and a positive tolerance.")
        example = validate(self.source, example)
        self.model = _inference_view(model).eval()
        self.frequency_hz = np.array(model.frequency, copy=True)
        self.lock = RLock()
        self.graphs = {}
        self.key = "full"
        self.regrid = None
        self.capture_result = self.batch_size == 1 and not expose_modes
        self.frequency_nodes = frequency_nodes

        with torch.cuda.device(self.device):
            if frequency_nodes is not None and frequency_nodes != len(self.frequency_hz):
                selected = _subset(self.frequency_hz, frequency_nodes)
                self.model.set_grid(selected)
                self.model.native_dense_recovery = False
                self.key = "coarse"
                f = np.log(self.frequency_hz)
                ids, weights = local_plan(f, selected, f)
                self.regrid = (
                    torch.as_tensor(ids.T.copy(), device=self.device, dtype=torch.int32),
                    torch.as_tensor(weights.T.copy(), device=self.device),
                )
            self.native_field = self.model.native_dense_recovery
            if self.native_field:
                field = self.model.field
                field.set_positive_grid(self.frequency_hz)
                if hasattr(field, "configure_native_offsets"):
                    field.configure_native_offsets(
                        self.frequency_hz, np.arange(len(self.frequency_hz))
                    )
            if weight_precision == "fp16":
                pack_half_linears(self.model)
            else:
                from .quantization import pack_int8_linears

                if self.batch_size > 1:
                    from .batched_linear import BatchedLinearPlan

                    plan = partial(BatchedLinearPlan, integer=self.batch_size >= 16)
                    pack_int8_linears(
                        self.model, plan, factors=activation_factors, rank_tolerance=rank_tolerance
                    )
                elif weight_precision == "int8-dot":
                    from .dot_product import Dot8Plan

                    pack_int8_linears(
                        self.model,
                        Dot8Plan,
                        factors=activation_factors,
                        rank_tolerance=rank_tolerance,
                    )
                else:
                    pack_int8_linears(
                        self.model, factors=activation_factors, rank_tolerance=rank_tolerance
                    )
            self.band_inputs = BandInputPlan(self.model.field)
            self.base_plan = FusedFullBase(
                self.model,
                self.key,
                HalfPositiveDecoder(self.model, self.key),
            )
            self.field_plan = ProjectedFrequencyConvolution(
                self.model.field,
                native_grid=self.native_field,
            )
            self.field_output = FusedFieldOutput(self.model, self.key)
            self.neural_streams = [torch.cuda.Stream() for _ in range(4)]
            self.stage_streams = [torch.cuda.Stream() for _ in range(4)]
            first = self._graph(example)
            self.modes = torch.empty_like(first.modes) if expose_modes else None
            self._active = first

    def _graph(self, parameters):
        route = route_for(self.model, parameters)
        if route not in self.graphs:
            self.graphs[route] = _RegionGraph(self, parameters, route)
        return self.graphs[route]

    @torch.no_grad()
    def warm(self, examples):
        """Prepare the correction routes used by representative intrinsic rows."""
        with self.lock, torch.cuda.device(self.device):
            for raw in np.atleast_2d(examples):
                self._graph(validate(self.source, raw))

    def _batches(self, raw11, validate_row):
        parameters = np.asarray(raw11, dtype=np.float64)
        if parameters.ndim != 2 or parameters.shape[1] != 11:
            raise ValueError("Expected (batch, 11) intrinsic inputs.")
        groups = {}
        for i, row in enumerate(parameters):
            route = route_for(self.model, validate_row(row))
            groups.setdefault(route, []).append(i)

        def batches():
            remaining = deque((members, 0) for members in groups.values())
            while remaining:
                members, start = remaining.popleft()
                stop = start + self.batch_size
                rows = np.asarray(members[start:stop])
                yield rows, parameters[rows]
                if stop < len(members):
                    remaining.append((members, stop))

        return parameters, list(batches())

    @torch.no_grad()
    def predict_batch(
        self, raw11, inclination, azimuth=0.0, polarization=0.0, *, luminosity_distance_mpc=None
    ):
        """Return owned (batch, 2, frequency) spectra for common viewing angles.

        Supply a positive distance in Mpc, scalar or per row, for physical strain.
        """
        parameters, batches = self._batches(raw11, lambda row: validate(self.source, row))
        n = len(self.frequency_hz)
        if not batches:
            return np.empty((0, 2, n), dtype=np.complex128)
        with self.lock, torch.cuda.device(self.device):
            with _BatchOutput(
                parameters, batches, n, self.device, luminosity_distance_mpc
            ) as result:
                for rows, block in batches:
                    graph = self._graph(block[0])
                    result.before_reuse(graph)
                    graph._replay(block, inclination, azimuth, polarization)
                    result.add(graph, len(rows), graph.output)
                return result.to_host()

    @torch.no_grad()
    def predict(self, raw11, inclination, azimuth=0.0, polarization=0.0):
        if self.batch_size > 1:
            return self.predict_batch(np.asarray(raw11)[None], inclination, azimuth, polarization)[
                0
            ]
        parameters = validate(self.source, raw11)
        with self.lock, torch.cuda.device(self.device):
            graph = self._graph(parameters)
            graph._replay(parameters[None], inclination, azimuth, polarization)
            if not self.capture_result:
                graph.host_result.copy_(graph.output, non_blocking=True)
            torch.cuda.current_stream(self.device).synchronize()
            return graph.host_result.numpy().copy()

    @torch.no_grad()
    def predict_signed(self, raw11):
        """Return the same five modes on the paired signed-frequency grid."""
        parameters = validate(self.source, raw11)
        with self.lock, torch.cuda.device(self.device):
            return self._graph(parameters).predict_signed(parameters)

    def _prepare_intrinsic(self, raw11, *, validated=False):
        if self.modes is None:
            raise ValueError("Initialize with expose_modes=True to compose a modal graph.")
        if validated:
            parameters = np.atleast_2d(raw11)
        else:
            parameters = validate(self.source, raw11)[None]
        self._active = self._graph(parameters[0])
        self._active._prepare(parameters, 1.0, 0.0, 0.0)

    def _launch(self):
        self._active.graph.replay()
        self.modes.copy_(self._active.modes)

    def _modes_in_capture(self):
        """Record the active region's modal output into a parent CUDA graph."""
        self._active._upload()
        return self._active._forward(project=False)[1]
