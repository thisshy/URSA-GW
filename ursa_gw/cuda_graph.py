"""CUDA graph capture and replay for a parameter region."""

from threading import Lock

import numpy as np
import torch

from .device_reference import DeviceReference
from .network import FSTART
from .parameters import validate
from .radial_inputs import radial_positions


class _WaveformGraph:
    """Reusable inference graph for one initialized CUDA BNS, BBH or NSBH model.

    Build once before serving requests. Each call processes fresh intrinsic
    parameters, projects two polarizations and returns owned host arrays.
    """

    @torch.no_grad()
    def __init__(
        self,
        model,
        example,
        *,
        device_radial=False,
        specialize_regions=False,
        fused_frequency_field=False,
        fused_geometry=False,
        host_features=False,
    ):
        source = model.source
        example = validate(source, example)[None]
        self.model = model.eval()
        self.frequency_convolution = None
        if fused_frequency_field:
            self.frequency_convolution = self._create_field_plan(model)
        self.source = source
        self.route = model.correction_region_route(example[0]) if specialize_regions else None
        self.device = device = model.geometry.weights.device
        if device.type != "cuda":
            raise ValueError("A loaded CUDA model is required.")
        self.spline_constants = None
        self.fine_decoder = None
        if fused_geometry:
            from .spline_kernel import SplineConstants, expand_fine_splines

            self.spline_constants = SplineConstants(model.geometry, white=source != "BBH")
            self.fine_decoder = expand_fine_splines
        self.f0 = f0 = FSTART[source]
        self.frequency_hz = np.array(model.frequency, copy=True)
        signed = np.r_[-self.frequency_hz[::-1], self.frequency_hz]
        negative = np.flatnonzero((signed < 0) & (abs(signed) < 4.5 * f0))
        self.low_frequency = self.frequency_hz[self.frequency_hz < 4.5 * f0]
        self.radial_plan = None
        if device_radial:
            self.radial_plan = self._create_radial_plan(self.low_frequency, f0, device)
        positive_radial = len(negative) - 1 - radial_positions(signed, negative, f0)
        self.radial_ids = torch.as_tensor(positive_radial, device=device)
        self.sideband_ids = torch.tensor([0, 2], device=device)
        self.selected = torch.as_tensor(model.selected, device=device)
        low_subset = model.selected[model.coarse_frequency < 4.5 * f0]
        self.coarse_low = torch.searchsorted(
            model.geometry.LF_ids, torch.as_tensor(low_subset, device=device)
        )
        feature_frequencies = np.r_[[f0 * 2**i for i in range(7)], self.frequency_hz[-1]]
        self.feature_frequency = torch.as_tensor(feature_frequencies, device=device)
        self.reference = DeviceReference(np.r_[self.frequency_hz, feature_frequencies], f0, device)
        self.parity = model.field.mode_parity
        self.input_features = None
        self.feature_banks = frozenset()
        if host_features:
            from .input_features import SingleInputFeatures

            self.input_features = SingleInputFeatures(source, self.frequency_hz[-1])
            bands = [
                (module.frequencies, module._spin_frequencies)
                for module in (model.core, *model.lf, model.hf)
            ]
            bands.append((model.field.radial_frequencies, model.field.spin_frequencies))
            radial_bank = 2.0 ** np.arange(6, dtype=np.float32)
            spin_bank = 2.0 ** np.arange(3, dtype=np.float32)
            self.feature_banks = frozenset(
                (id(a), id(b))
                for a, b in bands
                if np.array_equal(a.cpu().numpy(), radial_bank)
                and np.array_equal(b.cpu().numpy(), spin_bank)
            )
        batch = getattr(self, "_request_count", 1)
        view_shape = (5,) if batch == 1 else (batch, 5)
        sizes = ((batch, 11), (batch, 2, 8), (batch, len(negative), 3), view_shape)
        kinds = (torch.float64, torch.float64, torch.complex128, torch.complex128)
        if self.input_features is not None:
            sizes += ((batch, self.input_features.size),)
            kinds += (torch.float32,)
        self.host, self.inputs = self._allocate_inputs(sizes, kinds, device)
        shape = (2, len(self.frequency_hz))
        if batch != 1:
            shape = (batch, *shape)
        self.host_result = torch.empty(shape, dtype=torch.complex128, pin_memory=True)
        self.host_modes = None
        self.lock = Lock()
        self._prepare(example, 1.0, 0.0, 0.0)

        # Capture the tensor operations after staging host features.
        with torch.cuda.device(device):
            current_stream = torch.cuda.current_stream()
            stream = torch.cuda.Stream()
            stream.wait_stream(current_stream)
            with torch.cuda.stream(stream):
                self._upload()
                for _ in range(3):
                    self._forward()
            current_stream.wait_stream(stream)
            current_stream.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self._upload()
                self.output, self.modes = self._forward()
                self._capture_output()

    def _replay(self, parameters, inclination, azimuth, polarization):
        self._prepare(parameters, inclination, azimuth, polarization)
        self.graph.replay()

    def _matches_route(self, parameters):
        return self.route is None or self.model.correction_region_route(parameters[0]) == self.route

    @torch.no_grad()
    def predict_signed(self, raw11):
        """Return all five modes on the original, paired signed-frequency grid."""
        parameters = validate(self.source, raw11)[None]
        with self.lock, torch.cuda.device(self.device):
            if not self._matches_route(parameters):
                return self.model.predict_signed(parameters)[0].cpu().numpy()
            modes = self.modes if self.modes.ndim == 2 else self.modes[0]
            if self.host_modes is None:
                self.host_modes = torch.empty_like(modes, device="cpu", pin_memory=True)
            self._replay(parameters, 1.0, 0.0, 0.0)
            self.host_modes.copy_(modes, non_blocking=True)
            torch.cuda.current_stream().synchronize()
            positive = self.host_modes.numpy()
            negative = positive[::-1, ::-1].conj() * np.array([1.0, -1.0, 1.0, -1.0, 1.0])[:, None]
            return np.concatenate((negative, positive), axis=-1)
