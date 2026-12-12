"""Intrinsic parameter order and joint domains for the three source classes."""

import math

import numpy as np

SOURCES = ("BBH", "NSBH", "BNS")
PARAMETER_COLUMNS = [
    "q",
    "e",
    "s1x",
    "s1y",
    "s1z",
    "s2x",
    "s2y",
    "s2z",
    "mass_msun",
    "lambda1",
    "lambda2",
]


def masses(p):
    a = np.asarray(p, dtype=np.float64)
    q = a[..., 0]
    total = a[..., 8]
    return total * q / (1 + q), total / (1 + q)


def validate(source, parameters):
    if source not in SOURCES:
        raise ValueError("Unknown source")
    p = np.asarray(parameters, dtype=np.float64)
    if p.shape != (11,) or not np.isfinite(p).all():
        raise ValueError("Expected eleven finite intrinsic inputs")
    q, e = p[:2]
    m2 = p[8] / (1 + q)
    m1 = p[8] * q / (1 + q)
    eps = 2e-10
    if not 0 <= e <= 0.2:
        raise ValueError("eccentricity outside [0,.2]")
    bounds = (0.6, 0.6) if source == "BBH" else ((0.6, 0.2) if source == "NSBH" else (0.2, 0.2))
    if (
        math.hypot(p[2], p[3], p[4]) > bounds[0] + eps
        or math.hypot(p[5], p[6], p[7]) > bounds[1] + eps
    ):
        raise ValueError("spin magnitude exceeds source bound")
    if source == "BBH":
        if not 1 <= q <= 6 or abs(p[8] - 60) > eps or np.any(p[9:] != 0):
            raise ValueError("Invalid BBH mass/tides")
    elif source == "NSBH":
        if (
            not 1 <= q <= 5
            or not 1 - eps <= m2 <= 2 + eps
            or m1 < 2.5 - eps
            or p[9] != 0
            or not 0 <= p[10] <= 1000
        ):
            raise ValueError("Invalid NSBH joint mass/tides")
    else:
        if (
            not 1 <= q <= 1.5
            or not 1 - eps <= m2 <= m1 + eps
            or m1 > 2 + eps
            or np.any(p[9:] < 0)
            or np.any(p[9:] > 1000)
        ):
            raise ValueError("Invalid BNS joint mass/tides")
    return p
