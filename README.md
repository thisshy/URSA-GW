# URSA-GW

**Unified Residual Spectral Approximant for Gravitational Waves**

URSA-GW generates frequency-domain waveforms for binary black holes (BBH), binary neutron stars (BNS) and neutron star–black hole binaries (NSBH). It reconstructs the five quadrupole modes and projects them onto the plus and cross polarizations for a chosen line of sight.

Each source class has a separate set of weights. An analytic inspiral phase and amplitude describe the dominant chirp. A gated network predicts the residual spectra, including radial sidebands during inspiral and a separate correction near merger.

The **URSA-GW inference code** requires matching model weights and spectral bases, which are not included in this repository.

## Installation

Use Python 3.10 or later. From the repository root, install the CPU package with

```sh
python -m pip install .
```

For CUDA inference on Linux, install a CUDA build of PyTorch appropriate for the GPU, then run

```sh
python -m pip install ".[cuda]"
```

The accelerated implementation uses Triton kernels and CUDA graphs. The tested configuration uses Python 3.12, PyTorch 2.6, Triton 3.2, CUDA 12.4 and an NVIDIA A800.

## Model files

Pass the directory for one source class to `WaveformGenerator`. Each source uses the same directory layout, shown here for BBH.

```text
models/BBH/
  model.pt
  basis/
    manifest.json
    frequency_hz.npy
    coefficient_mean.npy
    coefficient_std.npy
    mode_-2.npz
    mode_-1.npz
    mode_+0.npz
    mode_+1.npz
    mode_+2.npz
```

| Additional file | Required for |
| --- | --- |
| `models/NSBH/activation_factors.pt` | NSBH on CUDA |
| `models/BNS/postmerger.npz` | BNS with the postmerger extension on CUDA |

The weights, basis and any calibration files must correspond to the same source and model version.

## Generate a waveform

```python
from ursa_gw import WaveformGenerator

model = WaveformGenerator("models/BBH")
binary = [2.0, 0.1, 0.1, 0.05, 0.2, -0.05, 0.13, -0.02, 60.0, 0.0, 0.0]
h_plus, h_cross = model.predict(
    binary, inclination=0.7, azimuth=0.15, polarization=0.3,
    luminosity_distance_mpc=100.0,
)
frequency_hz = model.frequency_hz
```

The input order is `q, e, s1x, s1y, s1z, s2x, s2y, s2z, mass_msun, lambda1, lambda2`. Here `q = m1/m2 ≥ 1` and `mass_msun = m1 + m2` is the detector-frame total mass in solar masses. The spin components and tidal deformabilities are dimensionless. Specify the eccentricity and spin directions at the lower frequency of the model grid. Angles are in radians.

| Source | Mass domain in solar masses | Spin magnitudes | Frequency grid | Positive frequencies |
| --- | --- | --- | --- | --- |
| BBH | Total mass 60, 1 ≤ q ≤ 6 | Both ≤ 0.6 | 5–1024 Hz | 8,192 |
| BNS | 1 ≤ m2 ≤ m1 ≤ 2, q ≤ 1.5 | Both ≤ 0.2 | 70–8192 Hz | 16,384 |
| NSBH | m1 ≥ 2.5, 1 ≤ m2 ≤ 2, q ≤ 5 | Black hole ≤ 0.6, neutron star ≤ 0.2 | 70–8192 Hz | 8,192 |

All three classes allow eccentricities from 0 to 0.2. Set the tidal deformability of each black hole to zero. Each neutron star accepts a tidal deformability from 0 to 1,000. For NSBH, object 1 is the black hole.

The output consists of complex strain spectra in seconds on a nonuniform positive-frequency grid. The convention is `h = h_plus - i h_cross`. For a batch of shape `(N, 11)`, call `model.predict_batch` with the same viewing angles and either one distance or one per row. It returns an array of shape `(N, 2, F)` in input order.

### Modes and BBH mass scaling

`model.modes(binary)` returns normalized modes in order `m = -2, -1, 0, 1, 2` on `model.signed_frequency_hz`. Use the 60 solar mass BBH input for other target masses, then rescale its modes and frequency grid together.

```python
from ursa_gw import scale_bbh_modes

waveform = scale_bbh_modes(
    model.modes(binary), model.signed_frequency_hz, binary,
    source_mass_msun=80.0, redshift=0.1,
    luminosity_distance_mpc=475.0, inclination=0.7,
)
frequency_hz = waveform.positive_frequency_hz
h_plus, h_cross = waveform.plus, waveform.cross
```

For detector-frame mass M in solar masses, the BBH reference frequency is 5 × 60/M Hz. The eccentricity and spins refer to this scaled frequency.

### CUDA inference

Set `device="cuda"` for single-waveform inference. For batches, set `batch_size=32` for BBH or `batch_size=48` for BNS and NSBH. Reuse the generator across calls so that each parameter region can reuse its CUDA graph.

The BNS model covers the signal through merger. To include the NRPM remnant signal for calibrated, nonspinning systems, use

```python
bns = WaveformGenerator("models/BNS", device="cuda", postmerger=True)
binary = [1.0, 0.03, 0, 0, 0, 0, 0, 0, 2.7, 500, 500]
h_plus, h_cross = bns.predict(binary, inclination=0.7, luminosity_distance_mpc=100)
```

The extension aligns the spectra over 440–790 Hz and blends them over 750–1300 Hz. It enforces the calibration bounds on the masses and tidal parameters and returns the two polarizations.

## Reproducing waveforms

See the [reproduction scripts](reproduction/README.md) to regenerate TEOBResumS-Dalí reference waveforms, evaluate the face-on and joint polarization mismatches, and measure inference time.

## Tests and attribution

Run `python -m unittest discover -s tests` to check the parameter domains, mode projection and mass scaling without model files.

Please cite URSA-GW using [CITATION.cff](CITATION.cff). The source code is licensed under [GPL-3.0-or-later](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for the waveform libraries and the NRPM implementation.
