"""Time-domain display from the model's native complex spectra."""

import io
import json
import time

import numpy as np
from domain import FIELDS
from scipy.fft import ifft, rfftfreq
from scipy.interpolate import CubicSpline

from ursa_gw.post_newtonian import MTSUN, reference_torch


def windows(source, pm, v, params, freq, spectra):
    # Work on the reference grid for BBH, then transform seconds and df together.
    black = source == "BBH"
    scale = v[0] / 60 if black else 1.0
    base = freq * scale
    fs = 8192 if black else 65536
    n = fs * (256 if black else 32)
    nodes = rfftfreq(n, 1 / fs)
    lo = np.searchsorted(nodes, base[0] * (1 - 1e-12))
    hi = np.searchsorted(nodes, base[-1] * (1 + 1e-12), side="right")
    u = nodes[lo:hi]

    def carrier(grid):
        return reference_torch(params, grid.copy(), source=source)[0].numpy()

    residual = CubicSpline(base, spectra / carrier(base), axis=-1)
    h = np.zeros((2, n), np.complex128)
    h[:, lo:hi] = residual(u) * carrier(u)
    h = ifft(h, axis=1, overwrite_x=True, workers=2)
    h *= 2 * fs / scale
    peak = int(np.argmax(np.abs(h[0]) ** 2 + np.abs(h[1]) ** 2))

    # Use a fraction of Newtonian chirp time to stay inside the early inspiral.
    q = params[0]
    tau = (
        5 / 256 * (MTSUN * params[8]) ** (-5 / 3) * (np.pi * base[0]) ** (-8 / 3) * (1 + q) ** 2 / q
    )
    if black:
        early = np.array([-26.0, -22.0]) * tau / 60.1574
        late = [-0.090, 0.030]
    elif source == "BNS":
        early = np.array([-4.1, -3.86]) * tau / 5.63459
        late = [-0.008, 0.0]
    else:
        early = np.array([-1.64, -1.4]) * tau / 2.09303
        late = [-0.009, 0.003]

    def sample(bounds, count):
        a, b = bounds
        t = np.linspace(a, b, count)
        ids = np.arange(int(a * fs) - 5, int(b * fs) + 6)
        xy = CubicSpline(ids / fs, h.real[:, (ids + peak) % n], axis=-1)(t)
        if not np.isfinite(xy).all():
            raise ValueError("non-finite strain")
        return t * scale, xy

    result = {"inspiral": sample(early, 1801), "merger": sample(late, 1201)}
    if pm:
        result["postmerger"] = sample([0, 0.018], 1501)
    return result


def rounded(x):
    return [float(f"{v:.6g}") for v in x]


def package(source, pm, row, params, f, h, ms, download):
    start = time.perf_counter()
    plots = windows(source, pm, row, params, f, h)
    conversion = (time.perf_counter() - start) * 1e3
    if download:
        data = {
            "source": source,
            "postmerger": pm,
            "frequency_hz": f,
            "h_plus": h[0],
            "h_cross": h[1],
            "input_labels": FIELDS,
            "inputs": row,
            "angle_unit": "degree",
            "mass_frame": "detector",
            "model": "URSA-GW 2.3.1",
        }
        for name, (t, wave) in plots.items():
            data[name + "_seconds"] = t
            data[name + "_plus"] = wave[0]
            data[name + "_cross"] = wave[1]
        output = io.BytesIO()
        np.savez(output, **data)
        return output.getvalue()
    indices = np.linspace(0, len(f) - 1, 2048).round().astype(int)
    payload = {
        "source": source,
        "inference_ms": round(ms, 3),
        "transform_ms": round(conversion, 2),
        "nodes": len(f),
        "band": [float(f[0]), float(f[-1])],
        "version": "2.3.1",
        "spectrum": [rounded(f[indices]), *map(rounded, abs(h[:, indices]))],
    }
    for name, (t, xy) in plots.items():
        payload[name] = [[float(t[0]), float(t[-1])], *map(rounded, xy)]
    return json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
