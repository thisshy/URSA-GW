"""Public input contract. Only this fixed-size message crosses the worker boundary."""

import math
import struct

SOURCES = ("BBH", "BNS", "NSBH")
FIELDS = (
    "mass",
    "q",
    "e",
    "s1x",
    "s1y",
    "s1z",
    "s2x",
    "s2y",
    "s2z",
    "lambda1",
    "lambda2",
    "distance",
    "inclination",
    "azimuth",
    "polarization",
    "z",
)
PACKET = struct.Struct("!BB16d")
LENGTH = struct.Struct("!I")
EXAMPLES = {
    "BBH": (60, 4, 0.19, 0.53, -0.20, 0.10, 0.13, 0.22, -0.20, 0, 0, 100, 79, 40, 39, 0),
    "BNS": (2.795, 1.15, 0.19, -0.16, 0.09, 0.05, -0.14, 0.10, 0.05, 310, 690, 100, 79, 40, 48, 0),
    "NSBH": (6.3, 3.5, 0.18, 0.46, -0.25, 0.1, 0.12, 0.09, -0.055, 0, 650, 100, 79, 40, 34, 0),
}
REMNANT = (2.7, 1, 0.03, 0, 0, 0, 0, 0, 0, 500, 500, 100, 45, 40, 39, 0)


def check(source, values, remnant):
    if source not in SOURCES or type(remnant) is not bool or len(values) != len(FIELDS):
        raise ValueError("request")
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in values):
        raise ValueError("number")
    m, q, e, *spins, a, b, d, i, phi, psi, z = values
    if not 0 <= e <= 0.2 or not 0 < d or z < 0 or (source != "BBH" and z != 0):
        raise ValueError("orbit")
    if not (0 <= i <= 180 and 0 <= phi <= 360 and 0 <= psi <= 180):
        raise ValueError("view")
    if not (0 <= a <= 1000 and 0 <= b <= 1000):
        raise ValueError("tides")
    if not 1 <= q <= 6:
        raise ValueError("q")
    lo = m / (1 + q)
    hi = q * lo
    eps = 2e-10
    if source == "BBH":
        valid = 10 <= m <= 1e9 and a == b == 0 and m / (1 + z) > 0
        limits = (0.6, 0.6)
    elif source == "BNS":
        valid = 2 <= m <= 4 and q <= 1.5 and lo >= 1 - eps and hi <= 2 + eps
        limits = (0.2, 0.2)
    else:
        valid = (
            3.5 <= m <= 12
            and 1.25 <= q <= 5
            and 1 - eps <= lo <= 2 + eps
            and hi >= 2.5 - eps
            and a == 0
        )
        limits = (0.6, 0.2)
    if not valid:
        raise ValueError("mass")
    if any(math.hypot(*spins[j * 3 : j * 3 + 3]) > limit + 1e-12 for j, limit in enumerate(limits)):
        raise ValueError("spin")
    if remnant and not (
        source == "BNS"
        and not any(spins)
        and q <= 1.36
        and 2.55 <= m <= 3.05
        and b >= 410
        and 0.88 <= a / b * q**6 <= 1.12
        and 73 <= 3 * q * (q**3 * a + b) / (1 + q) ** 5 <= 458
    ):
        raise ValueError("postmerger")


def encode(body, download):
    if type(body) is not dict or set(body) != {*FIELDS, "source", "postmerger"}:
        raise ValueError("request")
    source, pm = body["source"], body["postmerger"]
    row = [body[k] for k in FIELDS]
    check(source, row, pm)
    return PACKET.pack(SOURCES.index(source), int(pm) + 2 * int(download), *row)


def decode(message):
    family, flags, *row = PACKET.unpack(message)
    if family >= len(SOURCES) or flags > 3:
        raise ValueError("request")
    source = SOURCES[family]
    check(source, row, bool(flags & 1))
    return source, row, bool(flags & 1), bool(flags & 2)
