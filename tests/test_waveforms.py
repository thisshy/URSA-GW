"""Parameter domains and the signed-frequency polarization convention."""

import unittest

import numpy as np

from ursa_gw import validate
from ursa_gw.projection import project_polarizations


class WaveformTests(unittest.TestCase):
    def test_intrinsic_domains(self):
        rows = {
            "BBH": [2, 0.1, 0, 0, 0.4, 0, 0, 0, 60, 0, 0],
            "BNS": [1, 0.03, 0, 0, 0, 0, 0, 0, 2.7, 500, 500],
            "NSBH": [3, 0.08, 0, 0, 0.2, 0, 0, 0, 5.6, 0, 450],
        }
        for source, row in rows.items():
            with self.subTest(source=source):
                np.testing.assert_array_equal(validate(source, row), row)
                with self.assertRaises(ValueError):
                    validate(source, [row[0], 0.21, *row[2:]])
        with self.assertRaises(ValueError):
            validate("NSBH", [*rows["NSBH"][:9], 1.0, 450.0])

    def test_face_on_positive_and_negative_frequencies(self):
        frequency = np.array([-40.0, -20.0, 20.0, 40.0])
        modes = np.zeros((5, 4), dtype=np.complex128)
        modes[4] = [2 + 3j, 4 - 1j, 3 + 4j, 5 - 2j]
        plus, cross = project_polarizations(modes, frequency, inclination=0.0)
        factor = np.sqrt(5 / (4 * np.pi))
        np.testing.assert_allclose(plus - 1j * cross, factor * modes[4, 2:])
        np.testing.assert_allclose(plus + 1j * cross, factor * modes[4, 1::-1].conj())
