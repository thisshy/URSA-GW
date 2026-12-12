"""Parameter-only phase coordinates for an optional neural input residual."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch

from .post_newtonian import exact_pn_coefficients, reference_torch

FEATURE_DIM = 85
FEATURE_LAYOUT = "radial_carrier_tidal_zero_v1"
# Leading tidal coefficient follows LALSimulation PNCoefficients:
# https://lscsoft.docs.ligo.org/lalsuite/7.26/lalsimulation/_l_a_l_sim_inspiral_p_n_coefficients_8c_source.html

_CONDITIONING_CACHE = ContextVar("parameter_conditioning", default=None)


@contextmanager
def conditioning_cache(enabled=True):
    """Reuse immutable raw-parameter features only during one forward."""
    if _CONDITIONING_CACHE.get() is False:
        yield
        return
    token = _CONDITIONING_CACHE.set({} if enabled else False)
    try:
        yield
    finally:
        _CONDITIONING_CACHE.reset(token)


def physical_phase_conditioning(raw11, source, *, pn=None, frequency=None, reference=None):
    from .network import FSTART, physical_phase_features

    p = torch.as_tensor(raw11, dtype=torch.float64)
    p = p[None] if p.ndim == 1 else p
    memo = _CONDITIONING_CACHE.get()
    key = None
    if isinstance(memo, dict) and not p.requires_grad and not torch.is_inference(p):
        key = (
            source,
            str(p.device),
            str(p.dtype),
            tuple(p.shape),
            tuple(p.stride()),
            p.data_ptr(),
            p._version,
        )
        if key in memo:
            return memo[key][1]
    f0 = float(FSTART[source])
    maximum = 1024.0 if source == "BBH" else 8192.0
    f = (
        torch.tensor(
            [f0, 2 * f0, 4 * f0, 8 * f0, 16 * f0, 32 * f0, 64 * f0, maximum],
            dtype=torch.float64,
            device=p.device,
        )
        if frequency is None
        else frequency
    )
    pn = exact_pn_coefficients(p) if pn is None else pn
    reference = reference_torch(p, f, source, pn=pn) if reference is None else reference
    unit = reference / reference.abs().clamp_min(1e-300)
    relative = unit[:, 1:] * unit[:, :1].conj()
    q = p[:, 0]
    x1 = q / (1 + q)
    x2 = 1 / (1 + q)
    normalization = torch.as_tensor(pn[:, 0, 0], device=p.device)
    tidal_coefficient = normalization * (
        (-288.0 + 264 * x1) * x1.pow(4) * p[:, 9] + (-288.0 + 264 * x2) * x2.pow(4) * p[:, 10]
    )
    v = (torch.pi * 4.9254909476412675e-6 * p[:, 8, None] * f[None, :]).pow(1 / 3)
    tidal = tidal_coefficient[:, None] * (v[:, 1:].pow(5) - v[:, :1].pow(5))
    zero = ((p[:, 9] == 0) & (p[:, 10] == 0)).float()[:, None]
    values = torch.cat(
        (
            physical_phase_features(p, source),
            relative.real.float(),
            relative.imag.float(),
            tidal.sin().float(),
            tidal.cos().float(),
            zero,
        ),
        -1,
    )
    if values.shape[-1] != FEATURE_DIM:
        raise RuntimeError("Physical input coordinate layout differs")
    if key is not None:
        memo[key] = (p, values)
    return values
