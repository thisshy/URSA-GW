"""Mass, distance, reference frequency and polarization checks."""

import unittest

import numpy as np

from ursa_gw import scale_bbh_modes

FREQUENCY = np.array([-1024.0, -256.0, -200.0, -128.0, -5.0, 5.0, 128.0, 200.0, 256.0, 1024.0])


def parameters():
    return np.array([2.0, 0.1, 0.1, -0.05, 0.2, -0.1, 0.02, -0.1, 60.0, 0.0, 0.0])


def modes():
    f = FREQUENCY
    return np.array(
        [
            (m + 3) * np.exp(-(((f + 100 * m) / 300) ** 2)) * np.exp(1j * f / (11 + m))
            for m in range(-2, 3)
        ]
    )


class InferenceTests(unittest.TestCase):
    def test_physical_sine_transform_uses_seconds_once(self):
        # Independent dimensional TD construction: h(t)=(GM/c^3)/(DL/c)
        # times a Gaussian-windowed sine of the dimensionless time t/(GM/c^3).
        # Direct integration catches extra s^2, missing redshift, or wrong DL units.
        solar_time = 1.3271244e20 / 299792458.0**3
        parsec = (648000 / np.pi) * 149597870700.0
        source_mass, z, distance = 15000.0, 0.7, 700.0
        mass_seconds = source_mass * (1 + z) * solar_time
        distance_seconds = distance * 1e6 * parsec / 299792458.0
        sigma, nu0 = 12.0, 0.06
        nu = FREQUENCY * 60 * solar_time
        analytic = (
            sigma
            * np.sqrt(2 * np.pi)
            / (2j)
            * (
                np.exp(-2 * np.pi**2 * sigma**2 * (nu - nu0) ** 2)
                - np.exp(-2 * np.pi**2 * sigma**2 * (nu + nu0) ** 2)
            )
        )
        h = np.zeros((5, len(nu)), complex)
        h[4] = analytic
        result = scale_bbh_modes(
            h,
            FREQUENCY,
            parameters(),
            source_mass_msun=source_mass,
            redshift=z,
            luminosity_distance_mpc=distance,
        )
        t = mass_seconds * np.linspace(-8 * sigma, 8 * sigma, 32769)
        strain = (
            mass_seconds
            / distance_seconds
            * np.sin(2 * np.pi * nu0 * t / mass_seconds)
            * np.exp(-0.5 * (t / (sigma * mass_seconds)) ** 2)
        )
        direct = np.trapezoid(
            strain[None, :] * np.exp(-2j * np.pi * result.frequency_hz[:, None] * t), x=t, axis=-1
        )
        error = np.linalg.norm(result.modes[4] - direct) / np.linalg.norm(direct)
        self.assertLess(error, 2e-11)
        np.testing.assert_array_equal(result.normalized_modes, h)
        self.assertEqual(result.metadata["physical_fd_unit"], "s")
        self.assertEqual(result.metadata["frequency_frame"], "observer")

    def test_redshift_equivalent_detector_mass_and_reference_state(self):
        kwargs = dict(
            normalized_modes=modes(),
            frequency_hz=FREQUENCY,
            raw11=parameters(),
            luminosity_distance_mpc=500.0,
        )
        a = scale_bbh_modes(**kwargs, source_mass_msun=1e6, redshift=2.0)
        b = scale_bbh_modes(**kwargs, source_mass_msun=3e6, redshift=0.0)
        np.testing.assert_array_equal(a.frequency_hz, b.frequency_hz)
        np.testing.assert_array_equal(a.modes, b.modes)
        self.assertAlmostEqual(a.metadata["f_reference_observer_hz"][0], 0.0001)
        self.assertAlmostEqual(a.metadata["f_reference_source_hz"][0], 0.0003)
        self.assertEqual(a.metadata["eccentricity_at_fref"], [0.1])
        self.assertEqual(a.metadata["anomaly_rad"], np.pi)
        far = scale_bbh_modes(
            **{**kwargs, "luminosity_distance_mpc": 1000.0}, source_mass_msun=1e6, redshift=2.0
        )
        np.testing.assert_allclose(far.modes * 2, a.modes, rtol=1e-15)

    def test_batch_is_exactly_repeated_single_including_views(self):
        p = np.stack([parameters(), parameters()])
        p[1, 0] = 4
        h = np.stack([modes(), 2 * modes()])
        mass = np.array([60.0, 1e7])
        z = np.array([0.0, 0.5])
        distance = np.array([100.0, 2500.0])
        theta = np.array([0.0, 1.2])
        result = scale_bbh_modes(
            h,
            FREQUENCY,
            p,
            source_mass_msun=mass,
            redshift=z,
            luminosity_distance_mpc=distance,
            inclination=theta,
            azimuth=0.3,
            polarization=0.4,
        )
        self.assertEqual(result.frequency_hz.shape, (2, 10))
        self.assertEqual(result.positive_frequency_hz.shape, (2, 5))
        self.assertEqual(result.polarizations.shape, (2, 2, 5))
        self.assertEqual(result.modes.dtype, np.complex128)
        for i in range(2):
            single = scale_bbh_modes(
                h[i],
                FREQUENCY,
                p[i],
                source_mass_msun=mass[i],
                redshift=z[i],
                luminosity_distance_mpc=distance[i],
                inclination=theta[i],
                azimuth=0.3,
                polarization=0.4,
            )
            np.testing.assert_array_equal(result.modes[i], single.modes)
            np.testing.assert_array_equal(result.frequency_hz[i], single.frequency_hz)
            np.testing.assert_allclose(result.polarizations[i], single.polarizations, rtol=1e-15)
            self.assertEqual(single.plus.shape, (5,))
            self.assertEqual(single.cross.shape, (5,))
        rotated = scale_bbh_modes(
            h,
            FREQUENCY,
            p,
            source_mass_msun=mass,
            redshift=z,
            luminosity_distance_mpc=distance,
            inclination=theta,
            azimuth=0.3,
            polarization=0.4 + np.pi / 2,
        )
        np.testing.assert_allclose(
            rotated.polarizations, -result.polarizations, rtol=2e-14, atol=1e-40
        )

    def test_invalid_external_values_grids_and_shapes(self):
        good = dict(
            normalized_modes=modes(),
            frequency_hz=FREQUENCY,
            raw11=parameters(),
            source_mass_msun=1000,
            luminosity_distance_mpc=100,
        )
        for name, value in [
            ("source_mass_msun", 0),
            ("source_mass_msun", -1),
            ("source_mass_msun", np.inf),
            ("redshift", -0.1),
            ("redshift", np.nan),
            ("luminosity_distance_mpc", 0),
            ("luminosity_distance_mpc", np.inf),
            ("inclination", 4),
            ("polarization", np.nan),
            ("azimuth", np.inf),
        ]:
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                scale_bbh_modes(**{**good, name: value})
        for f in [
            FREQUENCY[::-1],
            FREQUENCY * 2,
            np.array([-5.0, 0.0, 5.0, 10.0]),
            np.array([-8.0, -5.0, 5.0, 9.0]),
        ]:
            with self.assertRaises(ValueError):
                scale_bbh_modes(**{**good, "frequency_hz": f})
        with self.assertRaises(ValueError):
            scale_bbh_modes(**{**good, "normalized_modes": modes()[None, :]})
        with self.assertRaises(ValueError):
            scale_bbh_modes(**{**good, "source_mass_msun": [100.0, 200.0]})
        with self.assertRaises(ValueError):
            scale_bbh_modes(**{**good, "source_mass_msun": 1e308, "redshift": 1e308})

    def test_torch_input_detaches_copies_and_returns_numpy(self):
        import torch

        source = torch.tensor(modes(), dtype=torch.complex64, requires_grad=True)
        result = scale_bbh_modes(
            source,
            torch.tensor(FREQUENCY),
            torch.tensor(parameters()),
            source_mass_msun=1000,
            luminosity_distance_mpc=100,
        )
        self.assertIsInstance(result.modes, np.ndarray)
        self.assertEqual(result.modes.dtype, np.complex128)
        self.assertEqual(result.frequency_hz.dtype, np.float64)
        self.assertIsNone(source.grad)
        result.normalized_modes[0, 0] = 0
        self.assertNotEqual(complex(source[0, 0].detach()), 0j)


if __name__ == "__main__":
    unittest.main()
