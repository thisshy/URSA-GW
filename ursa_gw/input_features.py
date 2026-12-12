"""Single-row physical and Fourier input preparation for the compact model."""

import math

import numpy as np
from numba import njit

from .network import FSTART, SOURCE_FEATURE_RANGES, SOURCES, feature_labels
from .physical_inputs import FEATURE_DIM
from .post_newtonian import MTSUN
from .radial_grid import PositiveReferencePlan, _reference_row


@njit(nogil=True, cache=True)
def _features(p, source, ranges, output):
    q, e = np.float32(p[0]), np.float32(p[1])
    qlo, qhi, b1, b2, mlo, mhi = ranges
    x, y, z, u, v, w = p[2:8].astype(np.float32)
    one = np.float32(1.0)
    two = np.float32(2.0)
    qp = one + q
    eta = q / (qp * qp)
    eta_low = np.float32(qhi / (1 + qhi) ** 2)
    eta_range = np.float32(qlo / (1 + qlo) ** 2 - qhi / (1 + qhi) ** 2)
    eta_feature = two * (eta - eta_low) / eta_range - one
    a = math.sqrt(x * x + y * y)
    b = math.sqrt(u * u + v * v)
    cp = max(a / b1, ((4 * q + 3) / (4 + 3 * q)) / q * b / b1)
    x1, x2 = q / (1 + q), 1 / (1 + q)
    tidal = (16 / 13) * ((12 - 11 * x1) * x1**4 * p[9] + (12 - 11 * x2) * x2**4 * p[10])
    mass = np.float32(0.0)
    chirp = np.float32(0.0)
    if source != 0:
        mass = (
            two
            * np.float32(math.log(np.float32(p[8]) / np.float32(mlo)))
            / np.float32(math.log(mhi / mlo))
            - one
        )
        chirp = mass + np.float32(0.6) * np.float32(math.log(eta / np.float32(0.25)))
    l1 = p[9] / 500 - 1 if source == 2 else 0.0
    l2 = p[10] / 500 - 1 if source != 0 else 0.0
    lt = tidal / 500 - 1 if source != 0 else 0.0
    base = np.array(
        [
            2 * (q - qlo) / (qhi - qlo) - 1,
            10 * e - 1,
            x / b1,
            y / b1,
            z / b1,
            u / b2,
            v / b2,
            w / b2,
            np.float64(eta_feature),
            50 * e * e - 1,
            (q * z + w) / (q * b1 + b2),
            2 * math.sqrt(a * a + z * z) / b1 - 1,
            2 * math.sqrt(b * b + w * w) / b2 - 1,
            2 * a / b1 - 1,
            2 * b / b2 - 1,
            (x * u + y * v + z * w) / (b1 * b2),
            (x * u + y * v) / (b1 * b2),
            (x * v - y * u) / (b1 * b2),
            (z / b1 - w / b2) / 2,
            2 * cp - 1,
            mass,
            chirp,
            l1,
            l2,
            lt,
            (e / 0.2) ** 4,
            (e / 0.2) ** 6,
        ],
        dtype=np.float32,
    )
    output[:27] = base
    offset = 27
    for i in (0, 1, 8, 9, 20, 21, 22, 23, 24):
        for k in range(6):
            angle = np.float32(np.float32(math.pi) * np.float32(output[i]) * (2**k))
            output[offset] = math.sin(angle)
            output[offset + 54] = math.cos(angle)
            offset += 1
    offset += 54
    for i in (2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19):
        for k in range(3):
            angle = np.float32(np.float32(math.pi) * np.float32(output[i]) * (2**k))
            output[offset] = math.sin(angle)
            output[offset + 48] = math.cos(angle)
            offset += 1
    offset += 48
    for i in range(3):
        output[offset + i] = 1.0 if source == i else 0.0


@njit(nogil=True, cache=True)
def _physical(p, pn, frequency, reference, output):
    q, e = p[:2]
    eta = q / (1 + q) ** 2
    v0 = (math.pi * p[8] * MTSUN * frequency[0]) ** (1 / 3)
    e2 = e * e
    spin = (q * p[4] + p[7]) / (1 + q)
    scales = (
        e2 / (eta * v0**3),
        e2 * e2 / (eta * v0**3),
        e2 / (eta * v0),
        e2 * spin / (eta * v0**2),
    )
    for j in range(4):
        for k in range(7):
            angle = scales[j] * 2.0 ** (k - 5)
            output[7 * j + k] = math.sin(angle)
            output[28 + 7 * j + k] = math.cos(angle)
    x1, x2 = q / (1 + q), 1 / (1 + q)
    tide = pn[0, 0] * ((-288.0 + 264 * x1) * x1**4 * p[9] + (-288.0 + 264 * x2) * x2**4 * p[10])
    base = (reference[0] / abs(reference[0])).conjugate()
    for i in range(1, 8):
        z = reference[i] / abs(reference[i]) * base
        vf = (math.pi * p[8] * MTSUN * frequency[i]) ** (1 / 3)
        shift = tide * (vf**5 - v0**5)
        output[55 + i] = z.real
        output[62 + i] = z.imag
        output[69 + i] = math.sin(shift)
        output[76 + i] = math.cos(shift)
    output[84] = 1.0 if p[9] == 0.0 and p[10] == 0.0 else 0.0


@njit(nogil=True, cache=True)
def _fill_conditioning(parameters, pn, source, ranges, frequency, factors, split, output):
    reference = _reference_row(parameters, pn, *factors)
    _features(parameters, source, ranges, output[:split])
    _physical(parameters, pn, frequency, reference, output[split:])


class SingleInputFeatures:
    def __init__(self, source, max_frequency):
        self.source = SOURCES.index(source)
        self.ranges = SOURCE_FEATURE_RANGES[source]
        self.source_size = len(feature_labels(6, 3))
        self.size = self.source_size + FEATURE_DIM
        f0 = FSTART[source]
        self.frequency = np.r_[[f0 * 2**i for i in range(7)], max_frequency]
        self.carrier = PositiveReferencePlan(self.frequency, f0)

    def fill(self, parameters, pn, output):
        _fill_conditioning(
            parameters,
            pn,
            self.source,
            self.ranges,
            self.frequency,
            self.carrier.factors,
            self.source_size,
            output,
        )
