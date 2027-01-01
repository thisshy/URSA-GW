"""Checks for the lab display, independent of model weights."""

import base64
import unittest

import numpy as np
from signals import active_span, pack_trace


class TimeSeriesTest(unittest.TestCase):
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
