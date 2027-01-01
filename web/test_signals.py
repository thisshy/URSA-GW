"""Checks for the lab display, independent of model weights."""

import base64
import unittest

import numpy as np
import torch
from domain import EXAMPLES, REMNANT
from signals import active_span, pack_trace, windows

from ursa_gw.post_newtonian import reference_torch


class TimeSeriesTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for transform comparison")
    def test_cuda_matches_cpu_windows(self):
        for source, pm in [("BBH", False), ("BNS", False), ("NSBH", False), ("BNS", True)]:
            with self.subTest(source=source, postmerger=pm):
                row = list(REMNANT if pm else EXAMPLES[source])
                black = source == "BBH"
                if black:
                    row[0] = 137.0  # Exercise mass rescaling on a noninteger frequency grid.
                params = np.array([*row[1:9], 60 if black else row[0], *row[9:11]])
                grid = np.geomspace(5, 1024, 1024) if black else np.geomspace(70, 8192, 1024)
                carrier = reference_torch(params, grid, source=source)[0].numpy()
                h = carrier * np.stack([1 + 0.2 * np.sin(grid / 71), 0.7j * np.exp(0.001j * grid)])
                f = grid * (60 / row[0]) if black else grid
                args = source, pm, row, params, f, h
                reference = windows(*args)
                actual = windows(*args, use_cuda=True)
                self.assertEqual(set(reference), set(actual))
                for name, (t, strain) in reference.items():
                    tt, gpu = actual[name]
                    np.testing.assert_array_equal(tt, t)
                    np.testing.assert_allclose(gpu, strain, rtol=0, atol=1e-9 * np.max(abs(strain)))

    def test_wrapped_inspiral_and_endpoints(self):
        fs = 65536
        n = fs * 16
        peak = n - 14
        power = np.full(n, 1.0e-8)
        power[peak - 4 * fs : peak + 1] = 1.0
        for pm in (False, True):
            before, after = active_span(power, peak, fs, 4.5, "BNS", pm)
            self.assertTrue(4 * fs <= before < 4.1 * fs)
            self.assertEqual(after, fs // 2 if pm else 0)
            self.assertEqual(
                active_span(np.roll(power, 20), 6, fs, 4.5, "BNS", pm), (before, after)
            )

    def test_packing_preserves_both_channels_and_every_sample(self):
        t = np.arange(-12000, 1001) / 8192
        wave = np.array([1e-21 * np.sin(4000 * t), 1e-25 * np.cos(343 * t)])
        payload = pack_trace(t, wave)
        self.assertEqual((payload["t0"], payload["t1"], payload["count"]), (t[0], t[-1], len(t)))
        raw = np.frombuffer(base64.b64decode(payload["delta2_i16le"]), "<i2").reshape(2, -1)
        restored = raw.cumsum(1, dtype=np.int16).cumsum(1, dtype=np.int16)
        for scale, samples, expected in zip(payload["scale"], restored, wave, strict=True):
            np.testing.assert_allclose(
                samples * scale / 32767, expected, rtol=0, atol=scale / 65534
            )

    def test_silent_polarization(self):
        payload = pack_trace(np.arange(64), np.zeros((2, 64)))
        self.assertEqual(payload["scale"], [0.0, 0.0])
        self.assertEqual(base64.b64decode(payload["delta2_i16le"]), bytes(256))
