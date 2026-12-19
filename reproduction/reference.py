"""Intrinsic sampling and reference modes for the three binary classes."""

import finufft
import numpy as np

from ursa_gw import validate
from ursa_gw.mass_scaling import MTSUN_SECONDS


def draw_parameter(rng, source, stratum=0):
    s = int(stratum)
    e = float(rng.uniform(0, 0.2))
    if s in (1, 2, 11):
        e = float(rng.uniform(0.12, 0.2))
    if s == 5:
        e = 0.0
    if s == 6:
        e = 0.2
    if source == "BBH":
        q = float(rng.uniform(1, 6))
        total = 60.0
        l1 = l2 = 0.0
        if s in (2, 11):
            q = float(rng.uniform(4, 6))
        if s == 3:
            q = 1.0
        if s == 4:
            q = 6.0
        bounds = (0.6, 0.6)
    elif source == "NSBH":
        m2 = float(rng.uniform(1, 2))
        if s == 12:
            m2 = 1.0
        if s == 13:
            m2 = 2.0
        qlo = 2.5 / m2
        q = float(rng.uniform(qlo, 5))
        if s in (2, 11):
            q = float(rng.uniform(max(qlo, 4), 5))
        if s == 3:
            q = qlo
        if s == 4:
            q = 5.0
        total = (1 + q) * m2
        l1 = 0.0
        l2 = float(rng.uniform(0, 1000))
        bounds = (0.6, 0.2)
    elif source == "BNS":
        q = float(rng.uniform(1, 1.5))
        if s in (2, 11):
            q = float(rng.uniform(1.35, 1.5))
        if s == 3:
            q = 1.0
        if s == 4:
            q = 1.5
        m2 = float(rng.uniform(1, 2 / q))
        if s == 12:
            m2 = 1.0
        if s == 13:
            m2 = 2 / q
        total = (1 + q) * m2
        l1, l2 = rng.uniform(0, 1000, size=2)
        bounds = (0.2, 0.2)
    else:
        raise ValueError("Unknown source")
    b1, b2 = bounds
    ce_bound = (q * b1 + b2) / (1 + q)
    ce = float(rng.uniform(-ce_bound, ce_bound))
    if s == 11:
        ce = float(rng.uniform(-ce_bound, -ce_bound / 3))
    if s == 7:
        ce = -ce_bound
    if s == 8:
        ce = ce_bound
    if abs(abs(ce) - ce_bound) < 1e-14:
        z1 = np.sign(ce) * b1
        z2 = np.sign(ce) * b2
    else:
        zlo = max(-b1, ((q + 1) * ce - b2) / q)
        zhi = min(b1, ((q + 1) * ce + b2) / q)
        z1 = float(rng.uniform(zlo, zhi))
        z2 = float(np.clip((q + 1) * ce - q * z1, -b2, b2))
    r1 = np.sqrt(max(0.0, b1 * b1 - z1 * z1)) * np.sqrt(rng.random())
    r2 = np.sqrt(max(0.0, b2 * b2 - z2 * z2)) * np.sqrt(rng.random())
    a1, a2 = rng.uniform(0, 2 * np.pi, size=2)
    spin1 = np.array([r1 * np.cos(a1), r1 * np.sin(a1), z1])
    spin2 = np.array([r2 * np.cos(a2), r2 * np.sin(a2), z2])
    if s == 9:
        spin1[:] = 0
        spin2[:] = 0
    elif s in (7, 8, 10):
        spin1[:2] = 0
        spin2[:2] = 0
        if s == 7:
            spin1[2] = -bounds[0]
            spin2[2] = -bounds[1]
        elif s == 8:
            spin1[2] = bounds[0]
            spin2[2] = bounds[1]
    elif s == 11:
        spin1[2] = -abs(spin1[2])
        spin2[2] = -abs(spin2[2])
    if s == 14:
        l1 = l2 = 0.0
    if s == 15:
        if source != "BBH":
            l2 = 1000.0
        if source == "BNS":
            l1 = 1000.0
    p = np.r_[q, e, spin1, spin2, total, l1, l2]
    return validate(source, p)


def stratification(count, source, rng, heldout=False):
    if not count:
        return np.empty(0, dtype=np.int8)
    boundary = [3, 4, 5, 6, 7, 8, 9, 10]
    if source != "BBH":
        boundary += [12, 13, 15]
    if heldout:
        labels = [0]
        weights = [1.0]
    else:
        labels = [0, 1, 2, 11, *boundary]
        weights = [
            0.7 if source == "BBH" else 0.65,
            0.1,
            0.05,
            0.05,
            *([0.1 / len(boundary)] * len(boundary)),
        ]
        if source != "BBH":
            labels += [14]
            weights += [0.05]
    sizes = np.floor(count * np.asarray(weights)).astype(int)
    sizes[0] += count - int(sizes.sum())
    result = np.concatenate([np.full(n, k, np.int8) for n, k in zip(sizes, labels)])
    rng.shuffle(result)
    return result


def sample(source, count, seed, training=False):
    if count < 1:
        raise ValueError("The sample count must be positive")
    rng = np.random.default_rng(seed)
    strata = stratification(count, source, rng, heldout=not training)
    rows = np.empty((count, 11))
    seen = set()
    for i, label in enumerate(strata):
        for _ in range(10000):
            p = draw_parameter(rng, source, label)
            key = tuple(p)
            if key not in seen:
                seen.add(key)
                rows[i] = p
                break
        else:
            raise RuntimeError("Could not draw a distinct binary")
    return rows


def _options(source, raw):
    p = validate(source, raw)
    q, e = p[:2]
    x1, y1, z1, x2, y2, z2 = p[2:8]
    transverse = max(abs(x1), abs(y1), abs(x2), abs(y2))
    solver = 2 if transverse > 0 else (1 if max(abs(z1), abs(z2)) > 0 else 0)
    rate = 4096.0 if source == "BBH" else 32768.0
    actual_binary = "BBH" if np.all(p[9:11] == 0) else ("BHNS" if source == "NSBH" else source)
    options = {
        "source_binary": actual_binary,
        "M": float(p[8]),
        "q": float(q),
        "chi1": float(z1),
        "chi2": float(z2),
        "chi1x": float(x1),
        "chi1y": float(y1),
        "chi1z": float(z1),
        "chi2x": float(x2),
        "chi2y": float(y2),
        "chi2z": float(z2),
        "use_spins": solver,
        "LambdaAl2": float(p[9]),
        "LambdaBl2": float(p[10]),
        "model": "Dali",
        "ecc": float(e),
        "anomaly": float(np.pi),
        "ecc_freq": 3,
        "initial_frequency": 5.0 if source == "BBH" else 70.0,
        "use_geometric_units": "no",
        "distance": 100.0,
        "inclination": 0.0,
        "coalescence_angle": 0.0,
        "use_mode_lm": [1],
        "use_mode_lm_inertial": [1],
        "arg_out": "yes",
        "domain": 0,
        "output_hpc": "no",
        "output_multipoles": "no",
        "output_dynamics": "no",
        "interp_uniform_grid": "yes",
        "srate": rate,
        "srate_interp": rate,
        "spin_flx": "EOB",
        "spin_interp_domain": 0,
        "ode_tmax": 1e15,
        "source_modes_only": "yes",
    }
    if e == 0:
        options["ecc_ics"] = 0
    return options


def _rotate(amplitude, phase, angles):
    """Rotate the coprecessing quadrupole to m = -2, ..., 2."""
    z = amplitude * np.exp(-1j * phase)
    if not angles:
        out = np.zeros((5, len(z)), dtype=complex)
        out[0], out[4] = z.conj(), z
        return out
    alpha, beta, gamma = (np.asarray(angles[k]) for k in ("alpha", "beta", "gamma"))
    z *= np.exp(2j * gamma)
    c, s = np.cos(beta / 2), np.sin(beta / 2)
    d = np.stack((s**4, 2 * c * s**3, np.sqrt(6) * c**2 * s**2, 2 * c**3 * s, c**4))
    parity = np.array([1.0, -1.0, 1.0, -1.0, 1.0])[:, None]
    m = np.arange(-2, 3)[:, None]
    return (d * z + parity * d[::-1] * z.conj()) * np.exp(-1j * m * alpha)


def reference_modes(source, parameters, frequency_hz):
    """Return five modes on the same signed frequency grid as WaveformGenerator.modes."""
    import EOBRun_module

    options = _options(source, parameters)
    result = EOBRun_module.EOBRunPy(options)
    if len(result) != 6:
        raise RuntimeError("Build the TEOBResumS extension with teobresums.patch")
    t, _, _, cp, _, angles = result
    t = np.asarray(t, dtype=float)
    f = np.asarray(frequency_hz, dtype=float)
    dt = (t[-1] - t[0]) / (len(t) - 1)
    if (
        not np.isfinite(t).all()
        or not np.allclose(np.diff(t), dt, rtol=1e-8, atol=1e-12)
        or abs(dt - 1 / options["srate"]) > 1e-10
    ):
        raise ValueError("Invalid reference sampling")
    if not np.isfinite(f).all() or np.max(abs(f)) * dt >= 0.5:
        raise ValueError("Invalid Fourier frequencies")
    amplitude, phase = map(np.asarray, cp["1"])
    h = _rotate(amplitude, phase, angles)
    power = np.sum(abs(h) ** 2, axis=0)
    if not np.isfinite(h).all() or not np.allclose(power, 2 * amplitude**2, rtol=1e-10, atol=0):
        raise ValueError("Invalid quadrupole rotation")
    peak = int(power.argmax())
    if peak == 0:
        raise ValueError("Missing inspiral")
    q = options["q"]
    h *= q / (1 + q) ** 2 / (options["M"] * MTSUN_SECONDS)
    k = min(peak, int(min(0.2, 0.05 * (t[-1] - t[0])) / dt))
    if k > 1:
        h[:, :k] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(k) / (k - 1))
    plan = finufft.Plan(2, (len(t),), n_trans=5, eps=1e-9, isign=-1, nthreads=1)
    plan.setpts(np.ascontiguousarray(2 * np.pi * f * dt))
    offset = t[0] - t[peak] + (len(t) // 2) * dt
    return dt * plan.execute(np.ascontiguousarray(h)) * np.exp(-2j * np.pi * f * offset)
