"""Fused parameter-only radial phase preparation on the PN grid."""

from functools import lru_cache

import numpy as np
from numba import njit

from .post_newtonian import MTSUN, TERMS


@lru_cache(maxsize=3)
def _grid(f0, nodes=8193):
    f = np.geomspace(f0, 8 * f0, nodes)
    ratio = f / f0
    powers = np.arange(8) - 5
    exponents = powers / 3
    radial_exponents = -5 / 3 - 19 * np.arange(1, 5) / 9
    coefficients = np.zeros((4, 4))
    for power, entries in TERMS.items():
        for harmonic, coefficient in entries:
            coefficients[power // 2 - 1, harmonic - 1] = coefficient
    return (
        f,
        np.diff(np.log(f)),
        np.log(ratio) / 3,
        ratio ** (1 / 3),
        ratio[:, None] ** exponents,
        exponents,
        ratio[:, None] ** radial_exponents,
        radial_exponents,
        coefficients,
        ratio ** (-19 / 18),
    )


@njit(nogil=True, cache=True)
def _reference_row(
    raw,
    pn,
    f0,
    log_v_ratio,
    v_powers,
    exponents,
    radial_powers,
    radial_exponents,
    eccentric_coefficients,
    amplitude_ratio,
):
    v0 = (np.pi * MTSUN * raw[8] * f0) ** (1 / 3)
    log_v0 = np.log(v0)
    a, b = np.empty(8), np.empty(8)
    offset = 0.0
    for j in range(8):
        scale = v0 ** (j - 5)
        a[j] = scale * (pn[0, j] + log_v0 * pn[1, j])
        b[j] = scale * pn[1, j]
        offset += (exponents[j] - 1) * a[j] + b[j] / 3
    eccentric = np.zeros(4)
    for j in range(4):
        for order in range(4):
            eccentric[j] += raw[1] ** (2 * order + 2) * eccentric_coefficients[order, j]
        eccentric[j] *= pn[0, 0] * v0**-5
        offset += (radial_exponents[j] - 1) * eccentric[j]
    amplitude = (
        np.sqrt(5 / 24)
        * np.pi ** (-2 / 3)
        * (raw[0] / (1 + raw[0]) ** 2) ** 0.5
        * (f0 * raw[8] * MTSUN) ** (-7 / 6)
    )
    output = np.empty(len(log_v_ratio), np.complex128)
    for i in range(len(output)):
        psi = offset - np.pi / 4
        for j in range(8):
            psi += v_powers[i, j] * (a[j] + log_v_ratio[i] * b[j])
        for j in range(4):
            psi += eccentric[j] * radial_powers[i, j]
        output[i] = amplitude * amplitude_ratio[i] * np.exp(-1j * psi)
    return output


class PositiveReferencePlan:
    """Precompute fixed frequency factors for the FP64 TaylorF2 carrier."""

    def __init__(self, frequency, f0):
        ratio = np.asarray(frequency, np.float64) / f0
        if ratio.ndim != 1 or not np.isfinite(ratio).all() or np.any(ratio <= 0):
            raise ValueError("Expected positive finite frequencies.")
        _, _, _, _, _, exponents, _, radial_exponents, coefficients, _ = _grid(float(f0))
        self.factors = (
            float(f0),
            np.log(ratio) / 3,
            ratio[:, None] ** exponents,
            exponents,
            ratio[:, None] ** radial_exponents,
            radial_exponents,
            coefficients,
            ratio ** (-7 / 6),
        )

    def __call__(self, raw, pn):
        return np.stack(
            [_reference_row(row, coeff, *self.factors) for row, coeff in zip(raw, pn, strict=True)]
        )
