"""Generation of frequency-domain polarizations and quadrupole modes."""

from operator import index
from pathlib import Path
from threading import RLock

import numpy as np
import torch

from .mass_scaling import MPC_SECONDS, MTSUN_SECONDS, _batch_values
from .parameters import validate
from .projection import project_polarizations
from .spectral_model import PositiveCompressedModel


class WaveformGenerator:
    """Load one family of URSA-GW waveforms from a model directory.

    Each input row contains q, e, the two dimensionless spin vectors, total
    detector-frame mass in solar masses and two tidal deformabilities.
    Angles are in radians and distances are in megaparsecs.
    """

    def __init__(self, directory, *, device="cpu", batch_size=1, postmerger=False):
        self.directory = Path(directory)
        self.device = torch.device(device)
        self.batch_size = index(batch_size)
        self.postmerger = postmerger
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Select a CPU or CUDA device")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        if postmerger and self.device.type != "cuda":
            raise ValueError("The BNS postmerger extension requires CUDA")
        self._model = PositiveCompressedModel.load(self.directory, self.device)
        self.source = self._model.source
        if postmerger and self.source != "BNS":
            raise ValueError("The postmerger extension requires a BNS checkpoint")
        self.frequency_hz = self._model.frequency.copy()
        self.frequency_hz.setflags(write=False)
        self.signed_frequency_hz = np.r_[-self.frequency_hz[::-1], self.frequency_hz]
        self.signed_frequency_hz.setflags(write=False)
        self._engine = None
        self._lock = RLock()

    def _cuda_engine(self, example):
        from .cuda_inference import FidelityWaveformCUDA

        if self._engine is not None:
            return self._engine
        factors = None
        if self.source == "NSBH":
            payload = torch.load(
                self.directory / "activation_factors.pt",
                weights_only=True,
                map_location="cpu",
                mmap=True,
            )
            if payload["source"] != self.source:
                raise ValueError("The activation factors must match the NSBH checkpoint")
            factors = payload["factors"]
        if self.postmerger:
            from .postmerger import BNSLateFit, FastBNSPostmergerCUDA

            BNSLateFit.validate(example)
            fit = BNSLateFit.from_dataset(self.directory / "postmerger.npz")
        nodes = {"BBH": None, "NSBH": 2048, "BNS": 2048 if self.postmerger else 3072}
        engine = FidelityWaveformCUDA(
            self._model,
            example,
            batch_size=self.batch_size,
            weight_precision="int8-dot" if self.source == "NSBH" else "int8",
            frequency_nodes=nodes[self.source],
            activation_factors=factors,
            rank_tolerance=8e-4,
            expose_modes=self.postmerger,
        )
        if self.postmerger:
            engine = FastBNSPostmergerCUDA(
                engine, fit, example, alignment=(440.0, 790.0), blend=(750.0, 1300.0)
            )
        self._engine = engine
        return engine

    def modes(self, parameters):
        """Return normalized modes of shape (5, 2F) ordered by m from -2 to 2."""
        if self.postmerger:
            raise ValueError("Use predict for polarizations with the postmerger attachment")
        p = validate(self.source, parameters)
        with self._lock:
            if self.device.type == "cuda":
                return self._cuda_engine(p).predict_signed(p)
            return self._model.predict_signed(p)[0].cpu().numpy()

    def predict(
        self, parameters, inclination, azimuth=0.0, polarization=0.0, *, luminosity_distance_mpc
    ):
        """Return positive-frequency plus and cross strain spectra of shape (2, F)."""
        row = validate(self.source, parameters)
        return self.predict_batch(
            row[None],
            inclination,
            azimuth,
            polarization,
            luminosity_distance_mpc=luminosity_distance_mpc,
        )[0]

    def predict_batch(
        self, parameters, inclination, azimuth=0.0, polarization=0.0, *, luminosity_distance_mpc
    ):
        """Return (N, 2, F) strain spectra at common angles and scalar or per-row distances."""
        rows = np.asarray(parameters, dtype=np.float64)
        if rows.ndim != 2 or rows.shape[1] != 11 or not len(rows):
            raise ValueError("Expected a nonempty (N, 11) array")
        angles = np.asarray((inclination, azimuth, polarization), dtype=np.float64)
        if angles.shape != (3,) or not np.isfinite(angles).all():
            raise ValueError("Supply three finite scalar angles")
        distance = _batch_values(
            luminosity_distance_mpc, len(rows), "luminosity_distance_mpc", positive=True
        )
        with self._lock:
            if self.device.type == "cuda":
                engine = self._cuda_engine(validate(self.source, rows[0]))
                return engine.predict_batch(rows, *angles, luminosity_distance_mpc=distance)
            for row in rows:
                validate(self.source, row)
            result = np.empty((len(rows), 2, len(self.frequency_hz)), dtype=np.complex128)
            for start in range(0, len(rows), self.batch_size):
                part = slice(start, start + self.batch_size)
                modes = self._model.predict_signed(rows[part]).cpu().numpy()
                spectra = project_polarizations(modes, self.signed_frequency_hz, *angles)
                result[part] = (
                    spectra
                    * (rows[part, 8, None, None] * MTSUN_SECONDS) ** 2
                    / (distance[part, None, None] * MPC_SECONDS)
                )
            return result
