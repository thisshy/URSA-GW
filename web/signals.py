"""Time-domain display from the model's native complex spectra."""

import base64
import io
import json
import time

import numpy as np
from domain import FIELDS
from scipy.fft import ifft, rfftfreq
from scipy.interpolate import CubicSpline

from ursa_gw.post_newtonian import MTSUN, reference_torch


def active_span(envelope, peak, fs, tau, source, pm):
    """Estimate the in-band onset without displaying the periodic FFT buffer."""
    f0 = 5 if source == "BBH" else 70
    block = round(fs / (2 * f0))
    # Use the power in half-cycle blocks, well away from the final peak.
    # A sustained crossing avoids isolated side lobes of the band-limited signal.
    steps = min(round(1.55 * tau * fs), len(envelope) // 2) // block
    delay = np.arange(steps * block, 0, -1)
    power = np.take(envelope, peak - delay, mode="wrap").reshape(steps, block).mean(axis=1)
    lookback = delay[::block] / fs
    level = np.median(power[(lookback > 0.27 * tau) & (lookback < 0.61 * tau)])
    floor = np.median(power[: max(1, steps // 10)])
    above = power > max(0.015 * level, 12 * floor)
    onset = np.flatnonzero(above[:-1] & above[1:])
    before = (steps - max(0, int(onset[0]) - 2)) * block if onset.size else steps * block
    if source == "BNS":
        # The standard BNS prediction terminates at merger. NRPM adds 0.5 s.
        after = fs // 2 if pm else 0
    else:
        # Include the ringdown and a short quiet margin at the reference mass.
        after = round(fs * (0.12 if source == "BBH" else 0.018))
    return before, after


def pack_trace(t, wave):
    """Keep every time sample. Second differences make 16-bit plots gzip-friendly."""
    scales = np.max(np.abs(wave), axis=1)
    safe = np.where(scales > 0, scales, 1.0)
    quantized = np.rint(wave / safe[:, None] * 32767).astype("<i2")
    # Compute modulo 2^16, including the first two initial conditions.
    for _ in range(2):
        quantized[:, 1:] = np.diff(quantized, axis=1)
    return {
        "t0": float(t[0]),
        "t1": float(t[-1]),
        "count": len(t),
        "scale": scales.tolist(),
        "delta2_i16le": base64.b64encode(quantized.tobytes()).decode("ascii"),
    }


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
    envelope = np.abs(h[0]) ** 2 + np.abs(h[1]) ** 2
    peak = int(np.argmax(envelope))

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
    before, after = active_span(envelope, peak, fs, tau, source, pm)
    # Retain all samples in the preset windows, including both end points.
    before = max(before, int(np.ceil(-early[0] * fs)))
    offsets = np.arange(-before, after + 1)
    full = np.take(h.real, offsets + peak, axis=1, mode="wrap")
    if not np.isfinite(full).all():
        raise ValueError("non-finite strain")
    result["full"] = (offsets * (scale / fs), full)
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
        np.savez_compressed(output, **data)
        return output.getvalue()
    full = plots.pop("full")
    indices = np.linspace(0, len(f) - 1, 2048).round().astype(int)
    payload = {
        "source": source,
        "inference_ms": round(ms, 3),
        "transform_ms": round(conversion, 2),
        "nodes": len(f),
        "band": [float(f[0]), float(f[-1])],
        "version": "2.3.1",
        "spectrum": [rounded(f[indices]), *map(rounded, abs(h[:, indices]))],
        "full": pack_trace(*full),
    }
    for name, (t, xy) in plots.items():
        payload[name] = [[float(t[0]), float(t[-1])], *map(rounded, xy)]
    return json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
