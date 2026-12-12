"""Resident fixed-frequency FP64 TaylorF2 carrier for serving."""

import numpy as np
import torch
from numba import njit

from .post_newtonian import MTSUN
from .radial_grid import _grid


class DeviceReference:
    def __init__(self, frequencies, f0, device):
        frequency = np.asarray(frequencies, np.float64)
        ratio = frequency / f0
        _, _, _, _, _, orbits, _, eccentric, coefficients, _ = _grid(float(f0))
        power = ratio[:, None] ** orbits
        channels = np.concatenate(
            (power, power * np.log(ratio[:, None]) / 3, ratio[:, None] ** eccentric), axis=1
        )
        self.factors = torch.as_tensor(channels.T.copy(), device=device)
        self.orbit_powers = torch.arange(8, dtype=torch.float64, device=device) - 5
        self.eccentric_orders = 2 * (torch.arange(4, dtype=torch.float64, device=device) + 1)
        self.eccentric_coefficient = torch.as_tensor(coefficients, device=device)
        self._offset = np.r_[(orbits - 1), np.full(8, 1 / 3), eccentric - 1]
        self.initial_offset = torch.as_tensor(self._offset, dtype=torch.float64, device=device)
        self.amplitude_ratio = torch.as_tensor(ratio ** (-7 / 6), device=device)
        self.frequency_zero = float(f0)
        self._eccentric_coefficients = coefficients

    def __call__(self, p, pn):
        v0 = (torch.pi * MTSUN * self.frequency_zero * p[:, 8, None]).pow(1 / 3)
        power = v0.pow(self.orbit_powers)
        a = power * (pn[:, 0] + v0.log() * pn[:, 1])
        b = power * pn[:, 1]
        e = (
            (p[:, 1, None].pow(self.eccentric_orders) @ self.eccentric_coefficient)
            * pn[:, 0, :1]
            * v0.pow(-5)
        )
        coefficients = torch.cat((a, b, e), -1)
        angle = (
            coefficients @ self.factors
            + (coefficients * self.initial_offset).sum(-1, keepdim=True)
            - torch.pi / 4
        )
        eta = p[:, 0, None] / (1 + p[:, 0, None]).square()
        amplitude = (
            np.sqrt(5 / 24)
            * np.pi ** (-2 / 3)
            * eta.sqrt()
            * (self.frequency_zero * p[:, 8, None] * MTSUN).pow(-7 / 6)
        )
        return amplitude * self.amplitude_ratio[None] * torch.exp(-1j * angle)

    def fill_parameters(self, parameters, pn, output):
        """Pack the coefficients and amplitude for a fused decoder."""
        _reference_parameters(
            parameters, pn, self.frequency_zero, self._eccentric_coefficients, self._offset, output
        )


@njit(nogil=True, cache=True)
def _reference_parameters(raw, pn, f0, eccentric, offset, out):
    v0 = (np.pi * MTSUN * f0 * raw[8]) ** (1 / 3)
    logv = np.log(v0)
    for j in range(8):
        power = v0 ** (j - 5)
        out[j] = power * (pn[0, j] + logv * pn[1, j])
        out[j + 8] = power * pn[1, j]
    for j in range(4):
        v = 0.0
        for k in range(4):
            v += raw[1] ** (2 * k + 2) * eccentric[k, j]
        out[j + 16] = v * pn[0, 0] * v0**-5
    out[20] = -np.pi / 4
    for j in range(20):
        out[20] += out[j] * offset[j]
    eta = raw[0] / (1 + raw[0]) ** 2
    out[21] = np.sqrt(5 / 24) * np.pi ** (-2 / 3) * np.sqrt(eta) * (f0 * raw[8] * MTSUN) ** (-7 / 6)
