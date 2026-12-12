"""Observer-frame BBH mass/redshift/distance scaling of the 60-Msun model.

This module converts normalized spectra to physical strain. It keeps the
reference mass fixed during mode generation and scales the
normalized modes once. Outputs are independent NumPy float64/complex128
arrays. Torch inputs are detached and copied to CPU.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .projection import frequency_pair_indices, project_polarizations

MTSUN_SECONDS = 4.9254909476412675e-6
C_METERS_PER_SECOND = 299792458.0
MPC_METERS = 3.085677581491367e22
MPC_SECONDS = MPC_METERS / C_METERS_PER_SECOND
BASE_MASS_MSUN = 60.0
BASE_REFERENCE_HZ = 5.0


@dataclass(frozen=True)
class BBHWaveform:
    """Signed five-mode FD strain and optional positive-frequency polarizations.

    A single sample has frequency_hz=(F,), modes=(5,F), and
    polarizations=(2,F/2). A batch has leading dimension B on each field,
    including both frequency arrays. Physical spectra have units of seconds.
    Mode order is m=(-2,-1,0,1,2); polarization order is (+,cross).
    """

    frequency_hz: np.ndarray
    positive_frequency_hz: np.ndarray
    normalized_modes: np.ndarray
    modes: np.ndarray
    polarizations: Optional[np.ndarray]
    metadata: dict

    @property
    def plus(self):
        return None if self.polarizations is None else self.polarizations[..., 0, :]

    @property
    def cross(self):
        return None if self.polarizations is None else self.polarizations[..., 1, :]


def _numpy(value, dtype, name):
    try:
        if hasattr(value, "detach"):
            value = value.detach().resolve_conj().resolve_neg().cpu()
            if str(value.dtype) == "torch.bfloat16":
                value = value.float()
            value = value.numpy()
        if dtype == np.float64 and np.iscomplexobj(value):
            raise ValueError(name + " must be real-valued")
        result = np.array(value, dtype=dtype, copy=True)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(name + " must be a finite numeric array") from error
    if not np.isfinite(result).all():
        raise ValueError(name + " must be finite")
    return result


def _raw_parameters(raw11):
    p = _numpy(raw11, np.float64, "raw11")
    single = p.ndim == 1
    if single:
        p = p[None, :]
    if p.ndim != 2 or p.shape[1] != 11 or p.shape[0] == 0:
        raise ValueError("raw11 must have shape (11,) or (B,11), B >= 1")
    if np.any(p[:, 8] != BASE_MASS_MSUN):
        raise ValueError(
            "BBH raw11 mass must be exactly 60 Msun; use source_mass_msun for the target mass"
        )
    if np.any((p[:, 0] < 1) | (p[:, 0] > 6)):
        raise ValueError("BBH q=m1/m2 must be within [1,6]")
    if np.any((p[:, 1] < 0) | (p[:, 1] > 0.2)):
        raise ValueError(
            "BBH eccentricity must be within [0,0.2] at the scaled reference frequency"
        )
    if any(
        np.any(np.linalg.norm(p[:, start : start + 3], axis=1) > 0.6 + 1e-12) for start in (2, 5)
    ):
        raise ValueError("Each dimensionless BBH spin-vector norm must be <= 0.6")
    if np.any(p[:, 9:11] != 0):
        raise ValueError("Vacuum BBH scaling requires lambda1=lambda2=0")
    return p, single


def _batch_values(value, n, name, *, positive=False, nonnegative=False):
    a = _numpy(value, np.float64, name)
    if a.ndim == 0:
        a = np.full(n, float(a))
    elif a.shape != (n,):
        raise ValueError(name + " must be scalar or shape (B,) matching raw11")
    if positive and np.any(a <= 0):
        raise ValueError(name + " must be strictly positive")
    if nonnegative and np.any(a < 0):
        raise ValueError(name + " must be nonnegative")
    return a


def scale_bbh_modes(
    normalized_modes,
    frequency_hz,
    raw11,
    *,
    source_mass_msun,
    luminosity_distance_mpc,
    redshift=0.0,
    inclination=None,
    azimuth=0.0,
    polarization=0.0,
):
    """Scale cached 60-Msun normalized BBH modes to observer-frame FD strain.

    frequency_hz is the increasing signed BASE-model grid in Hz, with mirrored
    nonzero branches inside +/-[5,1024] Hz. normalized_modes is (5,F) for a
    single raw11 row, or (B,5,F) for raw11=(B,11). External masses, distances,
    redshifts and angles are scalars or (B,) arrays. DL is always explicit;
    no luminosity-distance/redshift cosmology is assumed.

    Mdet=(1+z)*Msource, fobs=f60*60/Mdet, and
    Hphysical=Hnormalized*(Mdet*MTSUN_SECONDS)**2/(DL*MPC_SECONDS).
    Hnormalized itself is unchanged. An inclination requests arbitrary-view
    positive-frequency (+,cross) spectra; azimuth and polarization are radians.
    """
    p, single = _raw_parameters(raw11)
    n = len(p)
    f = _numpy(frequency_hz, np.float64, "frequency_hz")
    pos, _ = frequency_pair_indices(f)
    if np.any(f[pos] < BASE_REFERENCE_HZ) or np.any(f[pos] > 1024.0):
        raise ValueError("frequency_hz must be the 60-Msun model grid within signed +/-[5,1024] Hz")
    h = _numpy(normalized_modes, np.complex128, "normalized_modes")
    expected = (5, len(f)) if single else (n, 5, len(f))
    if h.shape != expected:
        raise ValueError("normalized_modes shape must match raw11: expected " + str(expected))
    batch_h = h[None, ...] if single else h
    mass = _batch_values(source_mass_msun, n, "source_mass_msun", positive=True)
    z = _batch_values(redshift, n, "redshift", nonnegative=True)
    distance = _batch_values(luminosity_distance_mpc, n, "luminosity_distance_mpc", positive=True)
    phi = _batch_values(azimuth, n, "azimuth")
    psi = _batch_values(polarization, n, "polarization")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore", under="ignore"):
        detector_mass = mass * (1 + z)
        observer_f = f[None, :] * (BASE_MASS_MSUN / detector_mass[:, None])
        amplitude = (detector_mass * MTSUN_SECONDS) ** 2 / (distance * MPC_SECONDS)
        physical = batch_h * amplitude[:, None, None]
    if (
        not np.isfinite(detector_mass).all()
        or not np.isfinite(observer_f).all()
        or not np.isfinite(amplitude).all()
        or np.any(amplitude <= 0)
        or np.any(observer_f[:, pos] <= 0)
        or not np.isfinite(physical).all()
    ):
        raise ValueError(
            "Requested mass/redshift/distance cannot be represented at float64 precision"
        )
    polarizations = None
    view = None
    if inclination is not None:
        theta = _batch_values(inclination, n, "inclination")
        if np.any((theta < 0) | (theta > np.pi)):
            raise ValueError("inclination must be within [0,pi] radians")
        # Projection uses the shared base grid solely for +/- pairing. Each row
        # has the same pairing after its positive mass-dependent rescaling.
        polarizations = project_polarizations(physical, f, theta, phi, psi)
        view = dict(
            inclination_rad=theta.tolist(), azimuth_rad=phi.tolist(), polarization_rad=psi.tolist()
        )
    fref_obs = BASE_REFERENCE_HZ * BASE_MASS_MSUN / detector_mass
    metadata = dict(
        source="BBH",
        mass_input_frame="source",
        frequency_frame="observer",
        mode_frame="initial-L source inertial; fixed raw spin x/y basis",
        modes=[[2, m] for m in (-2, -1, 0, 1, 2)],
        fourier_sign=-1,
        frequency_unit="Hz",
        mass_unit="Msun",
        luminosity_distance_unit="Mpc",
        physical_fd_unit="s",
        normalized_fd_unit="dimensionless",
        normalized_fd_definition="Hphysical * DL_seconds / Mdet_seconds**2",
        source_mass_msun=mass.tolist(),
        redshift=z.tolist(),
        detector_mass_msun=detector_mass.tolist(),
        luminosity_distance_mpc=distance.tolist(),
        distance_redshift_relation="external inputs; no cosmology assumed",
        f_reference_observer_hz=fref_obs.tolist(),
        f_reference_source_hz=(fref_obs * (1 + z)).tolist(),
        q=p[:, 0].tolist(),
        eccentricity_at_fref=p[:, 1].tolist(),
        spin1=p[:, 2:5].tolist(),
        spin2=p[:, 5:8].tolist(),
        anomaly_rad=float(np.pi),
        eccentricity_reference="orbit-averaged 22 frequency; scales with detector-frame mass",
        base_mass_msun=BASE_MASS_MSUN,
        base_reference_hz=BASE_REFERENCE_HZ,
        q_definition="m1/m2 >= 1",
        q_range=[1.0, 6.0],
        eccentricity_range=[0.0, 0.2],
        spin1_norm_max=0.6,
        spin2_norm_max=0.6,
        spin_reference="same scaled initial state as eccentricity",
        lambda1=0.0,
        lambda2=0.0,
        viewing_direction=view,
        batch_size=n,
        single_sample=single,
    )
    squeeze = (lambda a: a[0]) if single else (lambda a: a)
    return BBHWaveform(
        squeeze(observer_f),
        squeeze(observer_f[:, pos]),
        h,
        squeeze(physical),
        None if polarizations is None else squeeze(polarizations),
        metadata,
    )
