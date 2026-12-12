"""Frequency-domain BNS attachment with a learned terminal chirp."""

import json
import math
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import Lock

import numpy as np
import torch
from numba import njit
from scipy.linalg import qr, solve, svd
from scipy.spatial.distance import cdist

from ._nrpm import fits as nrpm_fits
from ._nrpm import model as nrpm_model
from .cuda_inference import _batch_amplitude, _BatchOutput
from .postmerger_kernel import project, terminal_spectrum
from .projection import fill_scalar_harmonics
from .quadrature import quadrature
from .spectral_model import local_plan

_SAMPLE_RATE = 32768.0
_PREFIX_LENGTH = 4096
_FFT_LENGTH = 32768
_TERMINAL_WORKERS = 4
_NRPM_PHASE0 = njit(nrpm_model.NRPM_PhaseModel0)
_NRPM_PHASE1 = njit(nrpm_model.NRPM_PhaseModel1)
_NRPM_PHASE2 = njit(nrpm_model.NRPM_PhaseModel2)
_NRPM_PHASE3 = njit(nrpm_model.NRPM_PhaseModel3)
_NRPM_AMPLITUDE = njit(nrpm_model.NRPM_AmpModel_minus)


def _phase_derivatives_at_peak(time, mode):
    phase = np.unwrap(np.angle(mode))
    local_samples = (time - time[np.argmin(np.abs(time))]) / (time[1] - time[0])
    cubic = np.polynomial.polynomial.polyfit(local_samples, phase, 3)
    dt = time[1] - time[0]
    return float(-cubic[1] / (2 * np.pi * dt)), float(-cubic[2] / (np.pi * dt**2))


def _verify_nrpm_backend():
    folder = Path(nrpm_model.__file__).parent
    checksums = json.loads((folder / "identity.json").read_text(encoding="utf-8"))[
        "vendored_sha256"
    ]
    for name, digest in checksums.items():
        if sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Unexpected NRPM file contents in {name}")


def _late_coordinates(p):
    q, e, m, l1, l2 = p[..., 0], p[..., 1], p[..., 8], p[..., 9], p[..., 10]
    kappa = 3 * q * (q**3 * l1 + l2) / (1 + q) ** 5
    return np.stack((m * (q / (1 + q) ** 2) ** 0.6, q - 1, kappa, e**2, l1 / l2), axis=-1)


def _fit_thin_plate(points, targets, smoothing):
    shift = (points.max(0) + points.min(0)) / 2
    scale = (points.max(0) - points.min(0)) / 2
    scale[scale == 0] = 1.0
    polynomial = np.c_[np.ones(len(points)), (points - shift) / scale]
    r2 = cdist(points, points, metric="sqeuclidean")
    logarithm = np.log(r2, out=np.zeros_like(r2), where=r2 > 0)
    kernel = 0.5 * r2 * logarithm
    kernel.flat[:: len(kernel) + 1] += smoothing
    lower = np.c_[polynomial.T, np.zeros((polynomial.shape[1], polynomial.shape[1]))]
    system = np.r_[np.c_[kernel, polynomial], lower]
    rhs = np.r_[targets, np.zeros((polynomial.shape[1], targets.shape[1]))]
    weights = solve(system, rhs, assume_a="sym")
    powers = np.r_[
        np.zeros((1, points.shape[1]), dtype=np.int32), np.eye(points.shape[1], dtype=np.int32)
    ]
    return shift, scale, powers, np.ascontiguousarray(weights)


class BNSLateFit:
    """Fit the calibrated nonspinning merger window from time-domain calibration data."""

    def __init__(self, parameters, time, log_amplitude_phase):
        parameters = np.asarray(parameters, np.float64)
        self.time = np.asarray(time, np.float64)
        tracks = np.asarray(log_amplitude_phase, np.float64)
        expected = np.arange(1 - len(self.time), 1) / _SAMPLE_RATE
        if (
            parameters.ndim != 2
            or parameters.shape[1] != 11
            or len(parameters) < 64
            or tracks.shape != (len(parameters), 2, len(self.time))
            or not np.array_equal(self.time, expected)
            or len(self.time) + 2047 > _PREFIX_LENGTH
            or len(self.time) < 32
            or not np.isfinite(tracks).all()
        ):
            raise ValueError("Expected the calibrated merger time series and training parameters.")
        _verify_nrpm_backend()
        for row in parameters:
            self.validate(row)

        points = _late_coordinates(parameters)
        self.mean = points.mean(0)
        self.scale = points.std(0)
        if np.any(self.scale <= 0):
            raise ValueError("The merger fit requires variation in every calibration coordinate.")
        points = (points - self.mean) / self.scale
        rng = np.random.default_rng(3)

        def compress(values):
            center = values.mean(0)
            matrix = values - center
            sketch = rng.standard_normal((matrix.shape[1], 36))
            subspace = qr(matrix @ sketch, mode="economic", check_finite=False)[0]
            _, _, vectors = svd(subspace.T @ matrix, full_matrices=False, check_finite=False)
            basis = np.ascontiguousarray(vectors[:24].T)
            return center, basis, matrix @ basis

        amp0, amp_basis, amp = compress(tracks[:, 0])
        phi0, phase_basis, phase = compress(tracks[:, 1])
        derivatives = [
            _phase_derivatives_at_peak(self.time[-7:], np.exp(-1j * x[-7:])) for x in tracks[:, 1]
        ]
        coordinates = np.c_[amp, phase, derivatives]
        center = coordinates.mean(0)
        spread = coordinates.std(0).clip(0.0002)
        rbf = _fit_thin_plate(points, (coordinates - center) / spread, smoothing=3.0)
        self.arrays = (points, *rbf, center, spread, phase_basis, amp_basis, phi0, amp0)
        self.taper = np.ones(len(self.time))
        size = min(256, len(self.time) - 1)
        self.taper[:size] = 0.5 - 0.5 * np.cos(np.pi * np.arange(size) / (size - 1))

    @classmethod
    def from_dataset(cls, path, train_count=1500):
        with np.load(Path(path)) as data:
            if train_count > len(data["raw11"]):
                raise ValueError("The requested fitting partition exceeds the available labels.")
            return cls(data["raw11"][:train_count], data["t"], data["log_amp_phase"][:train_count])

    @staticmethod
    def validate(raw11):
        p = np.asarray(raw11, dtype=np.float64)
        if p.shape != (11,) or not _valid_calibrated_bns(p):
            raise ValueError("Parameters exceed the calibrated nonspinning merger fit.")
        return p

    def fill(self, parameters, prefix, boundary):
        prefix.fill(0.0)
        peak, frequency, chirp = _fitted_mode(
            parameters, self.mean, self.scale, *self.arrays, self.taper, prefix
        )
        if (
            not 0.0 < frequency < _SAMPLE_RATE / 2
            or not math.isfinite(chirp)
            or abs(peak) == 0.0
            or not math.isfinite(peak.real)
            or not math.isfinite(peak.imag)
        ):
            raise ValueError("Invalid fitted NRPM boundary.")
        q, m, l1, l2 = (float(parameters[i]) for i in (0, 8, 9, 10))
        eta = q / (1 + q) ** 2
        kappa = 3 * q * (q**3 * l1 + l2) / (1 + q) ** 5
        times = tuple(nrpm_fits.bns_postmerger_time(k, kappa, m, eta) for k in (0, 1, 2, 3, "e"))
        amps = tuple(
            nrpm_fits.bns_postmerger_amplitude(k, kappa, m, eta) for k in ("m", 0, 1, 2, 3)
        )
        f = tuple(nrpm_fits.bns_postmerger_frequency(k, kappa, m, eta) for k in (1, 2, 3))
        _sample_remnant(prefix, boundary, len(self.time), peak, frequency, chirp, times, amps, f)


@njit(nogil=True, cache=True)
def _valid_calibrated_bns(p):
    for i in range(2, 8):
        if p[i] != 0.0:
            return False
    q, e, m, l1, l2 = p[0], p[1], p[8], p[9], p[10]
    if not (
        1.0 <= q <= 1.36
        and 0.0 <= e <= 0.2
        and 2.55 <= m <= 3.05
        and 410.0 <= l2 <= 1000.0
        and 0.0 <= l1 <= 1000.0
    ):
        return False
    ratio = l1 / l2 * q**6
    kappa = 3 * q * (q**3 * l1 + l2) / (1 + q) ** 5
    return 0.88 <= ratio <= 1.12 and 73.0 <= kappa <= 458.0


@njit(nogil=True, cache=True)
def _fitted_mode(
    raw,
    mean,
    unit,
    points,
    shift,
    scale,
    powers,
    coeff,
    center,
    spread,
    phase_basis,
    amplitude_basis,
    phi0,
    logamp0,
    taper,
    result,
):
    q, e, m, l1, l2 = raw[0], raw[1], raw[8], raw[9], raw[10]
    eta = q / (1.0 + q) ** 2
    kappa = 3.0 * q * (q**3 * l1 + l2) / (1.0 + q) ** 5
    y = np.array([m * eta**0.6, q - 1.0, kappa, e**2, l1 / l2])
    y = (y - mean) / unit
    n, dim = points.shape
    c = coeff.shape[1]
    weights = np.zeros(c, np.float64)
    for row in range(n):
        distance = 0.0
        for i in range(dim):
            delta = y[i] - points[row, i]
            distance += delta * delta
        if distance > 0.0:
            kernel = 0.5 * distance * math.log(distance)
            for j in range(c):
                weights[j] += kernel * coeff[row, j]
    yn = (y - shift) / scale
    for i in range(len(powers)):
        v = 1.0
        for j in range(dim):
            if powers[i, j] != 0:
                v *= yn[j] ** powers[i, j]
        for j in range(c):
            weights[j] += v * coeff[n + i, j]
    weights = weights * spread + center
    peak = 0.0 + 0.0j
    for i in range(len(phi0)):
        logamp = logamp0[i]
        phase = phi0[i]
        for j in range(24):
            logamp += weights[j] * amplitude_basis[i, j]
            phase += weights[j + 24] * phase_basis[i, j]
        peak = math.exp(logamp) * complex(math.cos(phase), -math.sin(phase))
        result[i] = peak * taper[i]
    return peak, weights[-2], weights[-1]


@njit(nogil=True)
def _phase_advance(segment, time, fm, chirp, frequencies, ends):
    if segment == 0:
        return _NRPM_PHASE0(time, fm, chirp, frequencies[0], ends[0])
    if segment == 1:
        return _NRPM_PHASE1(time, ends[0], frequencies[0])
    if segment == 2:
        return _NRPM_PHASE2(time, frequencies[0], frequencies[2], ends[1], ends[2])
    return _NRPM_PHASE3(time, frequencies[1], frequencies[2], ends[2], ends[3])


@njit(nogil=True)
def _sample_remnant(samples, boundary, start, peak, fm, chirp, ends, amplitudes, frequencies):
    fs = _SAMPLE_RATE
    sample_count = int(0.5 * fs) + 1
    tail_start = min(sample_count, max(1, int(math.ceil(ends[3] * fs))))
    if start + tail_start - 1 > len(samples):
        raise ValueError("The transient exceeds the prepared terminal buffer.")
    phase = 0.0
    for part in range(4):
        left = 0.0 if part == 0 else ends[part - 1]
        right = ends[part]
        if right <= left:
            continue
        first = max(1, int(math.ceil(left * fs)))
        stop = min(tail_start, int(math.ceil(right * fs)))
        for j in range(first, stop):
            time = j / fs
            amp = _NRPM_AMPLITUDE(time, amplitudes[part], amplitudes[part + 1], left, right)
            theta = phase + _phase_advance(part, time, fm, chirp, frequencies, ends)
            samples[start + j - 1] = (
                amp * (peak / amplitudes[0]) * complex(math.cos(theta), -math.sin(theta))
            )
        phase += _phase_advance(part, right, fm, chirp, frequencies, ends)
    boundary[:] = 0.0
    if tail_start < sample_count:
        lag = tail_start / fs - ends[3]
        decay = max(0.0, math.log(100 * amplitudes[4] / amplitudes[0]) / (ends[4] - ends[3]))
        omega = 2 * math.pi * frequencies[1]
        magnitude = amplitudes[4] * (peak / amplitudes[0]) * math.exp(-decay * lag)
        value = magnitude * complex(math.cos(phase + omega * lag), -math.sin(phase + omega * lag))
        boundary[0] = tail_start / fs
        boundary[1] = sample_count - tail_start
        boundary[2] = -decay
        boundary[3] = -omega
        boundary[4] = value.real
        boundary[5] = value.imag


class FastBNSPostmergerCUDA:
    """Resident frequency-domain attachment in the fitted BNS domain."""

    def __init__(
        self,
        engine,
        fit,
        example,
        *,
        alignment=(400.0, 650.0),
        blend=(560.0, 965.0),
        radius=280,
        wide_fft=True,
    ):
        if engine.source != "BNS" or engine.modes is None:
            raise ValueError("Provide a BNS CUDA engine with expose_modes=True.")
        if not 0 < alignment[0] < alignment[1] or not 0 < blend[0] < blend[1] or radius < 2:
            raise ValueError(
                "Expected positive increasing windows and a supported alignment range."
            )
        example = fit.validate(example)
        self.engine = engine
        self.batch_size = getattr(engine, "batch_size", 1)
        self.fit = fit
        self.device = engine.modes.device
        self.lock = Lock()
        self.frequency_hz = engine.frequency_hz
        frequency = np.r_[-self.frequency_hz[::-1], self.frequency_hz]
        half = len(self.frequency_hz)
        device = self.device
        batch = () if self.batch_size == 1 else (self.batch_size,)
        self.host_prefix = torch.empty(
            (*batch, _PREFIX_LENGTH), dtype=torch.complex64, pin_memory=True
        )
        self.host_tail = torch.empty((*batch, 6), dtype=torch.float64, pin_memory=True)
        self.host_view = torch.empty((*batch, 5), dtype=torch.complex128, pin_memory=True)
        self.host_output = torch.empty((*batch, 2, half), dtype=torch.complex128, pin_memory=True)
        self._prefix_buffer = self.host_prefix.numpy()
        self._tail_buffer = self.host_tail.numpy()
        self._view_buffer = self.host_view.numpy()
        self._output_buffer = self.host_output.numpy()
        self.prefix = torch.zeros((*batch, _FFT_LENGTH), dtype=torch.complex64, device=device)
        self.tail = torch.empty_like(self.host_tail, device=device)
        self.view = torch.empty_like(self.host_view, device=device)

        self.angular = torch.as_tensor(2 * np.pi * frequency, device=device)
        minimum = min(alignment[0], blend[0])
        terminal_nodes = half - np.searchsorted(self.frequency_hz, minimum)
        if terminal_nodes < 1:
            raise ValueError("The terminal region is outside the original frequency grid.")
        terminal_frequency = np.r_[frequency[:terminal_nodes], frequency[-terminal_nodes:]]
        self.terminal_angular = torch.as_tensor(2 * np.pi * terminal_frequency, device=device)
        self.prefix_phase = torch.exp(-1j * self.terminal_angular * fit.time[0]) / _SAMPLE_RATE
        coordinate = terminal_frequency * _FFT_LENGTH / _SAMPLE_RATE
        indices = np.floor(coordinate).astype(np.int64)[:, None] + np.arange(-3, 5)
        weights = np.ones_like(indices, dtype=np.float64)
        for i in range(8):
            for j in range(8):
                if i != j:
                    weights[:, i] *= (coordinate - indices[:, j]) / (i - j)
        self.index = torch.as_tensor(indices % _FFT_LENGTH, device=device)
        self.weight = torch.as_tensor(weights, device=device)
        band = np.flatnonzero((frequency < -alignment[0]) & (frequency > -alignment[1]))
        if len(band) < 8:
            raise ValueError("The selected overlap needs at least eight native frequencies.")
        self.band = torch.as_tensor(band, device=device)
        self.reflected_band = torch.as_tensor(half - 1 - band, device=device)
        hz = frequency[band]
        self.hz = torch.as_tensor(hz, device=device)
        quad = quadrature(hz)
        self.quadrature = torch.as_tensor(quad, device=device)
        self.taps = torch.tensor([-1, 0, 1], device=device)
        self.wide_fft = wide_fft
        if wide_fft:
            uniform = np.arange(hz[0], hz[-1], 0.5)
            nearby, weights = local_plan(hz, np.arange(len(hz)), uniform)
            self.align_index = torch.as_tensor(nearby, device=device)
            self.align_weight = torch.as_tensor(weights, device=device)
            self.align_size = 8192
            shifts = np.fft.fftfreq(self.align_size, 0.5)
            self.shifts = torch.as_tensor(shifts, device=device)
            self.align_mask = torch.as_tensor(abs(shifts) < 0.95, device=device)
            self.shift_step = 1.0 / (0.5 * self.align_size)
        else:
            self.shift_step = 0.0001
            shifts = np.arange(-radius, radius + 1) * self.shift_step
            self.shifts = torch.as_tensor(shifts, device=device)
            self.kernel = torch.as_tensor(
                np.exp(2j * np.pi * shifts[:, None] * hz) * quad, device=device
            )
        u = np.clip((abs(frequency) - blend[0]) / (blend[1] - blend[0]), 0.0, 1.0)
        self.blend = torch.as_tensor(u**3 * (10 + u * (-15 + 6 * u)), device=device)

        with engine.lock, torch.cuda.device(device), torch.no_grad():
            self._seed_terminal(example)
            self._fill_view(1.0, 0.0, 0.0)
            engine._prepare_intrinsic(example, validated=True)
            main = torch.cuda.current_stream(device)
            self.terminal_stream = torch.cuda.Stream(device=device)
            self.composed = callable(getattr(engine, "_modes_in_capture", None))
            self.composed_graphs = {}
            self._composed_io = {}
            self._composed_outputs = {}
            if self.composed:
                self._composed_graph()
                return

            engine._launch()
            self.terminal_stream.wait_stream(main)
            with torch.cuda.stream(self.terminal_stream):
                self._upload_terminal()
                for _ in range(3):
                    self._terminal_spectrum()
            self.terminal_stream.synchronize()
            self.terminal_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.terminal_graph, stream=self.terminal_stream):
                self._upload_terminal()
                self.terminal = self._terminal_spectrum()
            with torch.cuda.stream(self.terminal_stream):
                self.terminal_graph.replay()

            main.wait_stream(self.terminal_stream)
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(main)
            with torch.cuda.stream(stream):
                self.view.copy_(self.host_view, non_blocking=True)
                for _ in range(3):
                    self._forward()
            main.wait_stream(stream)
            main.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.view.copy_(self.host_view, non_blocking=True)
                self.output = self._forward()
                self.host_output.copy_(self.output, non_blocking=True)

    def _fill_view(self, inclination, azimuth, polarization):
        angles = self._view_buffer.reshape(-1, 5)
        fill_scalar_harmonics(inclination, azimuth, polarization, angles[0])
        angles[1:] = angles[0]

    def _seed_terminal(self, parameters):
        prefix = self._prefix_buffer.reshape(-1, _PREFIX_LENGTH)
        tail = self._tail_buffer.reshape(-1, 6)
        self.fit.fill(parameters, prefix[0], tail[0])
        prefix[1:] = prefix[0]
        tail[1:] = tail[0]

    def _terminal_jobs(self, parameters, prefix, tail, executor):
        count = len(parameters)

        def fill(start):
            for i in range(start, min(start + step, count)):
                self.fit.fill(parameters[i], prefix[i], tail[i])

        step = (count + _TERMINAL_WORKERS - 1) // _TERMINAL_WORKERS
        return [executor.submit(fill, start) for start in range(0, count, step)]

    def _upload_terminal(self, host_prefix=None, host_tail=None):
        self.prefix[..., :_PREFIX_LENGTH].copy_(
            self.host_prefix if host_prefix is None else host_prefix, non_blocking=True
        )
        self.tail.copy_(self.host_tail if host_tail is None else host_tail, non_blocking=True)

    def _terminal_spectrum(self):
        fourier = torch.fft.fft(self.prefix)
        return terminal_spectrum(
            fourier,
            self.index,
            self.weight,
            self.prefix_phase,
            self.terminal_angular,
            self.tail,
            _SAMPLE_RATE,
        )

    def _forward(self):
        return self._project(self.terminal, self.engine.modes)

    def _project_batch(self, terminal, modes):
        cross = (modes[:, 0].index_select(1, self.reflected_band) * terminal[:, self.band]).conj()
        if self.wide_fft:
            converted = (cross[:, self.align_index] * self.align_weight).sum(-1).to(torch.complex64)
            overlap = torch.fft.ifft(converted, n=self.align_size, dim=1).abs()
            peak = torch.where(self.align_mask, overlap, 0.0).argmax(1, keepdim=True)
            taps = (peak + self.taps) % self.align_size
        else:
            overlap = (cross @ self.kernel.T).abs()
            peak = overlap.argmax(1, keepdim=True)
            taps = (peak + self.taps).clamp(0, len(self.shifts) - 1)
        left, center, right = overlap.gather(1, taps).unbind(1)
        correction = 0.5 * (left - right) / (left - 2 * center + right).clamp_max(-1e-30)
        lag = self.shifts[taps[:, 1]] + correction.clamp(-1.0, 1.0) * self.shift_step
        phase = -torch.angle(
            (torch.exp(2j * torch.pi * lag[:, None] * self.hz) * cross * self.quadrature).sum(1)
        )
        return project(modes, terminal, self.angular, self.blend, self.view, lag, phase)

    def _project(self, terminal, modes):
        if self.batch_size != 1:
            return self._project_batch(terminal, modes)
        cross = (modes[0].index_select(0, self.reflected_band) * terminal[self.band]).conj()
        if self.wide_fft:
            converted = (cross[self.align_index] * self.align_weight).sum(-1).to(torch.complex64)
            overlap = torch.fft.ifft(converted, n=self.align_size).abs()
            peak = torch.where(self.align_mask, overlap, 0.0).argmax()
            taps = (peak + self.taps) % self.align_size
        else:
            overlap = (self.kernel @ cross).abs()
            peak = overlap.argmax()
            taps = (peak + self.taps).clamp(0, len(self.shifts) - 1)
        left, center, right = overlap[taps].unbind()
        correction = 0.5 * (left - right) / (left - 2 * center + right).clamp_max(-1e-30)
        lag = (
            self.shifts.index_select(0, taps[1:2])[0]
            + correction.clamp(-1.0, 1.0) * self.shift_step
        )
        phase = -torch.angle(
            (torch.exp(2j * torch.pi * lag * self.hz) * cross * self.quadrature).sum()
        )
        return project(modes, terminal, self.angular, self.blend, self.view, lag, phase)

    def _forward_composed(self, host_prefix, host_tail, host_output):
        main = torch.cuda.current_stream(self.device)
        self.terminal_stream.wait_stream(main)
        with torch.cuda.stream(self.terminal_stream):
            self._upload_terminal(host_prefix, host_tail)
            terminal = self._terminal_spectrum()
        modes = self.engine._modes_in_capture()
        main.wait_stream(self.terminal_stream)
        self.view.copy_(self.host_view, non_blocking=True)
        output = self._project(terminal, modes)
        if host_output is not None:
            host_output.copy_(output, non_blocking=True)
        return output

    def _composed_graph(self):
        route = self.engine._active.region_route
        if route not in self.composed_graphs:
            buffers = (self.host_prefix, self.host_tail, self.host_output)
            if self.batch_size != 1:
                pinned = tuple(torch.empty_like(x, pin_memory=True) for x in buffers[:2])
                pinned[0].copy_(self.host_prefix)
                pinned[1].copy_(self.host_tail)
                buffers = (*pinned, None)
            main = torch.cuda.current_stream(self.device)
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(main)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._forward_composed(*buffers)
            main.wait_stream(stream)
            main.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = self._forward_composed(*buffers)
            self.composed_graphs[route] = graph
            if self.batch_size != 1:
                self._composed_io[route] = tuple(x.numpy() for x in buffers[:2])
                self._composed_outputs[route] = output
        return self.composed_graphs[route]

    @torch.no_grad()
    def warm(self, examples):
        """Capture the model and its NRPM splice for the given correction routes."""
        if not self.composed:
            return
        with self.lock, self.engine.lock, torch.cuda.device(self.device):
            for row in np.atleast_2d(examples):
                parameters = self.fit.validate(row)
                self.engine._prepare_intrinsic(parameters, validated=True)
                self._seed_terminal(parameters)
                self._composed_graph()

    @torch.no_grad()
    def predict_batch(
        self, raw11, inclination, azimuth=0.0, polarization=0.0, *, luminosity_distance_mpc=None
    ):
        """Return both polarizations with the calibrated NRPM splice per row."""
        if self.batch_size == 1:
            raw11 = np.asarray(raw11, dtype=np.float64)
            if raw11.ndim != 2 or raw11.shape[1] != 11:
                raise ValueError("Expected (batch, 11) intrinsic inputs.")
            result = np.empty((len(raw11), 2, len(self.frequency_hz)), dtype=np.complex128)
            for i, row in enumerate(raw11):
                result[i] = self.predict(row, inclination, azimuth, polarization)
            amplitude = _batch_amplitude(raw11, luminosity_distance_mpc)
            if amplitude is not None:
                result *= amplitude[:, None, None]
            return result

        parameters, batches = self.engine._batches(raw11, self.fit.validate)
        frequency_count = len(self.frequency_hz)
        if not batches:
            return np.empty((0, 2, frequency_count), dtype=np.complex128)
        queue = iter(batches)
        item = next(queue)
        with (
            self.lock,
            self.engine.lock,
            torch.cuda.device(self.device),
            ThreadPoolExecutor(_TERMINAL_WORKERS) as workers,
        ):
            self._fill_view(inclination, azimuth, polarization)
            prefix = np.empty_like(self._prefix_buffer)
            tail = np.empty_like(self._tail_buffer)
            pending = self._terminal_jobs(item[1], prefix, tail, workers)
            with _BatchOutput(
                parameters, batches, frequency_count, self.device, luminosity_distance_mpc
            ) as result:
                while item is not None:
                    rows, block = item
                    route = self.engine._graph(block[0]).region_route
                    result.before_reuse(route)
                    self.engine._prepare_intrinsic(block, validated=True)
                    graph = self._composed_graph()
                    host_prefix, host_tail = self._composed_io[route]
                    for job in pending:
                        job.result()
                    count = len(rows)
                    host_prefix[:count] = prefix[:count]
                    host_tail[:count] = tail[:count]
                    host_prefix[count:] = prefix[count - 1]
                    host_tail[count:] = tail[count - 1]
                    graph.replay()
                    result.add(route, count, self._composed_outputs[route])
                    item = next(queue, None)
                    if item is not None:
                        pending = self._terminal_jobs(item[1], prefix, tail, workers)
                return result.to_host()

    @torch.no_grad()
    def predict(self, raw11, inclination, azimuth=0.0, polarization=0.0):
        """Return the two normalized positive-frequency polarizations."""
        if self.batch_size != 1:
            return self.predict_batch(np.asarray(raw11)[None], inclination, azimuth, polarization)[
                0
            ]
        parameters = self.fit.validate(raw11)
        with self.lock, self.engine.lock, torch.cuda.device(self.device):
            fill_scalar_harmonics(inclination, azimuth, polarization, self._view_buffer)
            self.engine._prepare_intrinsic(parameters, validated=True)
            main = torch.cuda.current_stream(self.device)
            if self.composed:
                self.fit.fill(parameters, self._prefix_buffer, self._tail_buffer)
                self._composed_graph().replay()
                main.synchronize()
                return self._output_buffer.copy()

            self.engine._launch()
            try:
                self.fit.fill(parameters, self._prefix_buffer, self._tail_buffer)
                with torch.cuda.stream(self.terminal_stream):
                    self.terminal_graph.replay()
                main.wait_stream(self.terminal_stream)
                self.graph.replay()
            except BaseException:
                self.terminal_stream.synchronize()
                raise
            finally:
                main.synchronize()
            return self._output_buffer.copy()
