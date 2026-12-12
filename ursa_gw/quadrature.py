"""Trapezoidal weights on each frequency branch."""

import numpy as np


def quadrature(frequency_hz):
    f = np.asarray(frequency_hz, dtype=np.float64)
    if f.ndim != 1 or len(f) < 2 or not np.isfinite(f).all() or np.any(np.diff(f) <= 0):
        raise ValueError("Expected finite increasing frequencies")
    if np.any(f < 0) and np.any(f > 0) and not np.any(f == 0):
        w = np.zeros_like(f)
        for mask in (f < 0, f > 0):
            w[mask] = quadrature(f[mask])
        return w
    w = np.empty_like(f)
    w[0], w[-1] = (f[1] - f[0]) / 2, (f[-1] - f[-2]) / 2
    w[1:-1] = (f[2:] - f[:-2]) / 2
    return w
