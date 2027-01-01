"""Parameter checks for Waveform Lab. These tests do not need a GPU."""

import math
import unittest

from web.domain import EXAMPLES, FIELDS, REMNANT, decode, encode


def request(source, **changes):
    params = dict(zip(FIELDS, EXAMPLES[source], strict=True))
    params.update(source=source, postmerger=False)
    params.update(changes)
    return params


class LiveInputs(unittest.TestCase):
    def test_contract(self):
        for src, row in EXAMPLES.items():
            for save in (False, True):
                self.assertEqual(decode(encode(request(src), save)), (src, list(row), False, save))

    def test_joint_bounds(self):
        for sample in (
            request("BBH", mass=1e9, q=6, e=0.2, z=2, distance=14000),
            request("BBH", mass=10, q=1, e=0, inclination=180),
            request("BNS", mass=2, q=1),
            request("BNS", mass=2.5, q=1.5),
            request("NSBH", mass=4.5, q=1.25),
            request("NSBH", mass=12, q=5),
        ):
            encode(sample, False)
        for sample in (
            request("BBH", e=0.201),
            request("BBH", lambda1=1),
            request("BBH", mass=9),
            request("BBH", s1x=0.6, s1y=0.1),
            request("BNS", mass=2, q=1.2),
            request("BNS", mass=4, q=1.1),
            request("NSBH", mass=3.5, q=1.25),
            request("NSBH", mass=12, q=3),
            request("NSBH", lambda1=1),
        ):
            with self.assertRaises(ValueError):
                encode(sample, False)

    def test_strict_inputs(self):
        for change in (
            {"q": True},
            {"q": "1"},
            {"e": math.nan},
            {"mass": math.inf},
            {"distance": 0},
            {"inclination": 181},
            {"extra": 1},
            {"polarization": -1},
        ):
            with self.assertRaises(ValueError):
                encode(request("BBH", **change), False)

    def test_postmerger(self):
        valid = request("BNS", **dict(zip(FIELDS, REMNANT, strict=True)), postmerger=True)
        self.assertTrue(decode(encode(valid, False))[2])
        for change in ({"s2z": 0.001}, {"lambda2": 300}, {"lambda1": 800}, {"mass": 2.5}):
            with self.assertRaises(ValueError):
                encode({**valid, **change}, False)
