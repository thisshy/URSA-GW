"""Analytic inertial-l=2 projection, h=h_plus-i*h_cross, negative-sign FT.

The source z axis is the initial orbital angular momentum. Azimuth is the
spin-weighted-spherical-harmonic phi, not TEOB's coalescence_angle. Frequencies
must contain the negative branch in ascending order followed by its positive
mirror. Individual complex modes have no assumed Hermitian symmetry.
"""

import math

import numpy as np

MODES = (-2, -1, 0, 1, 2)


def spin_weighted_y2(inclination, azimuth=0.0):
    """Return the five standard spin=-2 l=2 harmonics (...,5), matching LAL."""
    theta, phi = np.broadcast_arrays(
        np.asarray(inclination, dtype=float), np.asarray(azimuth, dtype=float)
    )
    if not (np.isfinite(theta).all() and np.isfinite(phi).all()):
        raise ValueError("Nonfinite viewing direction")
    if np.any((theta < 0) | (theta > np.pi)):
        raise ValueError("Inclination must be within [0,pi]")
    c, s = np.cos(theta), np.sin(theta)
    k = math.sqrt(5 / (64 * math.pi))
    return np.stack(
        (
            k * (1 - c) ** 2 * np.exp(-2j * phi),
            2 * k * s * (1 - c) * np.exp(-1j * phi),
            math.sqrt(15 / (32 * math.pi)) * s * s,
            2 * k * s * (1 + c) * np.exp(1j * phi),
            k * (1 + c) ** 2 * np.exp(2j * phi),
        ),
        axis=-1,
    )


def fill_scalar_harmonics(inclination, azimuth, polarization, out):
    """Write the five projected spin-weighted harmonics for one observer."""
    theta, phi, psi = map(float, (inclination, azimuth, polarization))
    if not 0 <= theta <= math.pi or not math.isfinite(phi) or not math.isfinite(psi):
        raise ValueError("Expected a finite viewing direction and inclination in [0,pi].")
    c, s = math.cos(theta), math.sin(theta)
    order = complex(math.cos(phi), math.sin(phi))
    inverse = order.conjugate()
    rotation = complex(math.cos(2 * psi), -math.sin(2 * psi))
    k = math.sqrt(5 / (64 * math.pi))
    out[0] = k * (1 - c) ** 2 * inverse * inverse * rotation
    out[1] = 2 * k * s * (1 - c) * inverse * rotation
    out[2] = math.sqrt(15 / (32 * math.pi)) * s * s * rotation
    out[3] = 2 * k * s * (1 + c) * order * rotation
    out[4] = k * (1 + c) ** 2 * order * order * rotation


def frequency_pair_indices(frequency_hz):
    f = np.asarray(frequency_hz, dtype=np.float64)
    if f.ndim != 1 or len(f) < 4 or not np.isfinite(f).all() or np.any(np.diff(f) <= 0):
        raise ValueError("Expected finite increasing signed frequency nodes")
    negative = np.flatnonzero(f < 0)
    positive = np.flatnonzero(f > 0)
    if len(negative) != len(positive) or len(negative) + len(positive) != len(f):
        raise ValueError("Expected equally sized positive/negative branches without DC")
    negative = negative[::-1].copy()
    if not np.allclose(f[negative], -f[positive], rtol=1e-13, atol=1e-12):
        raise ValueError("Frequency branches are not exact mirrors")
    return positive, negative


def project_complex(modes, inclination, azimuth=0.0, polarization=0.0):
    """Project (...,5,K) modes to the observer complex strain (...,K)."""
    values = np.asarray(modes)
    if values.ndim < 2 or values.shape[-2] != 5:
        raise ValueError("Expected (...,5,K) inertial l=2 modes")
    harmonics = spin_weighted_y2(inclination, azimuth)
    h = np.sum(values * harmonics[..., :, None], axis=-2)
    return h * np.exp(-2j * np.asarray(polarization))[..., None]


def project_polarizations(modes, frequency_hz, inclination, azimuth=0.0, polarization=0.0):
    """Return (...,2,K/2) positive-frequency [Hplus,Hcross]."""
    positive, negative = frequency_pair_indices(frequency_hz)
    h = project_complex(modes, inclination, azimuth, polarization)
    if h.shape[-1] != len(frequency_hz):
        raise ValueError("Mode and frequency dimensions differ")
    hp, hn = h[..., positive], h[..., negative].conj()
    return np.stack(((hp + hn) / 2, (hn - hp) / (2j)), axis=-2)
