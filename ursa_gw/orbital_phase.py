"""Radial sideband phases and the shared inspiral reference."""

import numpy as np
import torch
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator

from .post_newtonian import MTSUN, TERMS


def _periastron_advance(parameters, F_hz, F_initial):
    """Periastron advance with the 1.5PN spin-orbit and 2PN nonspinning terms."""
    p = np.asarray(parameters, np.float64)
    F = np.asarray(F_hz, np.float64)
    X1 = p[0] / (1 + p[0])
    X2 = 1 / (1 + p[0])
    eta = X1 * X2
    delta = X1 - X2
    eff = X1 * p[4] + X2 * p[7]
    diff = X1 * p[4] - X2 * p[7]
    ecc = p[1] * (F / F_initial) ** (-19 / 18)
    if np.any(ecc >= 1):
        raise ValueError("Reference frequency outside controlled eccentric support")
    y = (np.pi * p[8] * MTSUN * F) ** (1 / 3) / np.sqrt(1 - ecc * ecc)
    K = (
        1
        + 3 * y * y
        + (-3.5 * eff - 0.5 * delta * diff) * y**3
        + (13.5 - 7 * eta + (12.75 - 6.5 * eta) * ecc * ecc) * y**4
    )
    if not np.isfinite(K).all() or np.any(K <= 0):
        raise ValueError("Invalid total periastron frequency ratio")
    return K


def _radial_pn_setup(parameters, pn_coefficients, f_start_hz, eccentric_order):
    p = np.asarray(parameters, np.float64)
    c = np.asarray(pn_coefficients, np.float64)
    if (
        p.shape != (11,)
        or c.shape != (2, 8)
        or not np.isfinite(p).all()
        or not np.isfinite(c).all()
    ):
        raise ValueError("Expected finite one-row raw11 and 2x8 parameter-only PN coefficients")
    if not 0 <= p[1] < 1 or p[8] <= 0 or f_start_hz <= 0 or eccentric_order not in (2, 4, 6, 8):
        raise ValueError("Invalid eccentricity, total mass, reference frequency or eccentric order")
    F = np.geomspace(f_start_hz, 8 * f_start_hz, 8193)
    v = (np.pi * p[8] * MTSUN * F) ** (1 / 3)
    powers = np.arange(8) - 5
    exponents = powers / 3
    term = c[0][None, :] + np.log(v)[:, None] * c[1][None, :]
    vk = v[:, None] ** powers
    psi = np.sum(vk * term, axis=1)
    d = np.sum(vk * (term * exponents + c[1][None, :] / 3), axis=1) / F
    dd = (
        np.sum(
            vk * (exponents * (exponents - 1) * term + (2 * exponents - 1) * c[1][None, :] / 3),
            axis=1,
        )
        / F**2
    )
    for power, terms in TERMS.items():
        if power <= eccentric_order:
            for m, coefficient in terms:
                value = (
                    c[0, 0]
                    * v ** (-5)
                    * p[1] ** power
                    * coefficient
                    * (F / f_start_hz) ** (-19 * m / 9)
                )
                exponent = -5 / 3 - 19 * m / 9
                psi += value
                d += exponent * value / F
                dd += exponent * (exponent - 1) * value / F**2
    lam = 0.5 * (F * d - psi)
    time = d / (2 * np.pi)
    K = _periastron_advance(p, F, f_start_hz)
    ell = np.pi + cumulative_trapezoid(0.5 * F**2 * dd / K, x=np.log(F), initial=0.0)
    return dict(
        F=F,
        K=K,
        time=PchipInterpolator(F, time),
        lam=PchipInterpolator(F, lam),
        ell=PchipInterpolator(F, ell),
    )


def _radial_spa_phase(setup, absolute_frequency, k):
    F = setup["F"]
    frequency = F * (1 + k / (2 * setup["K"]))
    if np.any(np.diff(frequency) <= 0):
        raise ValueError("Nonmonotonic parameter-only harmonic frequency")
    u = np.asarray(absolute_frequency, np.float64)
    supported = (u >= frequency[0]) & (u <= frequency[-1])
    star = PchipInterpolator(frequency, F, extrapolate=False)(u[supported])
    phase = np.zeros(len(u), np.float64)
    phase[supported] = (
        2 * np.pi * u[supported] * setup["time"](star)
        - 2 * setup["lam"](star)
        - k * setup["ell"](star)
        - np.pi / 4
    )
    return phase, supported


def _lf_phase(raw, pn, frequency, f0, indices, device):
    phases = []
    for row, c in zip(raw, pn):
        setup = _radial_pn_setup(row, c, f0, 8)
        signs = []
        for sign, ix in enumerate(indices):
            values = abs(frequency[ix])
            pieces = [_radial_spa_phase(setup, values, k) for k in (-1, 0, 1)]
            zero, validzero = pieces[1]
            columns = []
            for k, (phase, valid) in zip((-1, 0, 1), pieces):
                supported = valid & validzero if k else np.ones(len(ix), bool)
                relative = (phase - zero) * (1.0 if sign == 0 else -1.0) if k else np.zeros(len(ix))
                columns.append(
                    np.where(supported, np.exp(1j * relative) * (row[1] / 0.2) ** abs(k), 0.0)
                )
            signs.append(np.stack(columns, -1))
        phases.append(np.stack(signs))
    return torch.as_tensor(np.stack(phases), device=device, dtype=torch.complex128)


def make_analytic_context(raw11, frequency, source, pn=None, device="cpu"):
    """Pure parameter functions only: no envelope, Q, labels, or learned state."""
    from .network import FSTART
    from .post_newtonian import exact_pn_coefficients, reference_torch

    p = torch.as_tensor(raw11, dtype=torch.float64, device=device)
    p = p[None] if p.ndim == 1 else p
    raw = p.detach().cpu().numpy()
    frequency = np.asarray(frequency, np.float64)
    pn = exact_pn_coefficients(raw) if pn is None else np.asarray(pn, np.float64)
    ix = np.stack(
        [
            np.flatnonzero((abs(frequency) < 4.5 * FSTART[source]) & (frequency * sign > 0))
            for sign in (-1, 1)
        ]
    )
    return dict(
        source=source,
        raw11=p,
        reference=reference_torch(p, frequency, source, pn=pn),
        lf_phase=_lf_phase(raw, pn, frequency, FSTART[source], ix, device),
    )


class _ZeroSafeSqrt(torch.autograd.Function):
    """Original sqrt forward, with the zero subgradient for a zero norm.

    Unsupported radial spline columns can be identically zero. Clamping after
    sqrt preserves their forward value but otherwise leaves 0 * inf in backward.
    """

    @staticmethod
    def forward(ctx, value):
        root = torch.sqrt(value)
        ctx.save_for_backward(root)
        return root

    @staticmethod
    def backward(ctx, gradient):
        (root,) = ctx.saved_tensors
        positive = root > 0
        denominator = torch.where(positive, 2 * root, torch.ones_like(root))
        return torch.where(positive, gradient / denominator, torch.zeros_like(gradient))
