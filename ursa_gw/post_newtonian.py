"""Parameter-only FP64 e8 TaylorF2 carrier with initial-orbital-phase reference."""

from functools import lru_cache

import numpy as np
import torch

MTSUN = 4.9254909476412675e-6
TERMS = {
    2: ((1, -2355 / 1462),),
    4: ((1, -2608555 / 444448), (2, 5222765 / 998944)),
    6: ((1, -1326481225 / 101334144), (2, 17355248095 / 455518464), (3, -75356125 / 3326976)),
    8: (
        (1, -6505217202575 / 277250217984),
        (2, 128274289063885 / 830865678336),
        (3, -250408403375 / 1011400704),
        (4, 4537813337273 / 39444627456),
    ),
}


def fill_pn_coefficients(raw, output):
    """Evaluate the aligned-spin TaylorF2 coefficients with LALSimulation."""
    from lalsimulation import SimInspiralTaylorF2AlignedPhasing

    q, mass = raw[0], raw[8]
    series = SimInspiralTaylorF2AlignedPhasing(
        mass * q / (1 + q), mass / (1 + q), float(raw[4]), float(raw[7]), None
    )
    output[0] = series.v[:8]
    output[1] = series.vlogv[:8]


@lru_cache(maxsize=1024)
def _table(key):
    table = np.empty((2, 8), dtype=np.float64)
    fill_pn_coefficients(np.frombuffer(key, dtype=np.float64), table)
    return table


def exact_pn_coefficients(raw11):
    if torch.is_tensor(raw11):
        raw11 = raw11.detach().cpu().numpy()
    rows = np.atleast_2d(np.asarray(raw11, np.float64))
    return np.stack([_table(row.tobytes()) for row in rows])


def reference_torch(raw11, frequency_hz, source=None, pn=None, f_start_hz=None):
    p = torch.as_tensor(raw11, dtype=torch.float64)
    p = p[None] if p.ndim == 1 else p
    f = torch.as_tensor(frequency_hz, dtype=torch.float64, device=p.device)
    f0 = float(f_start_hz if f_start_hz is not None else (5.0 if source == "BBH" else 70.0))
    c = torch.as_tensor(
        exact_pn_coefficients(p) if pn is None else pn, dtype=torch.float64, device=p.device
    )
    k = torch.arange(8, dtype=torch.float64, device=p.device) - 5

    def unsigned(u):
        v = (torch.pi * MTSUN * p[:, 8, None] * u[None, :]).pow(1 / 3)
        term = c[:, 0, None, :] + v.log()[:, :, None] * c[:, 1, None, :]
        vk = v[:, :, None].pow(k)
        psi = (vk * term).sum(-1)
        der = (vk * (term * k / 3 + c[:, 1, None, :] / 3)).sum(-1)
        for power, items in TERMS.items():
            for m, a in items:
                value = (
                    c[:, 0, 0, None]
                    * v.pow(-5)
                    * p[:, 1, None].pow(power)
                    * a
                    * (u[None, :] / f0).pow(-19 * m / 9)
                )
                psi = psi + value
                der = der + (-5 / 3 - 19 * m / 9) * value
        return psi, der

    psi, _ = unsigned(f.abs())
    p0, d0 = unsigned(f.new_full((1,), f0))
    psi = psi + d0 - p0
    eta = p[:, 0] / (1 + p[:, 0]).square()
    amp = (
        np.sqrt(5 / 24)
        * np.pi ** (-2 / 3)
        * eta.sqrt()[:, None]
        * (f.abs()[None, :] * p[:, 8, None] * MTSUN).pow(-7 / 6)
    )
    return amp * torch.exp(-1j * f.sign()[None, :] * (psi - torch.pi / 4))
