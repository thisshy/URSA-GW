<p align="center">
  <a href="https://thisshy.github.io/URSA-GW/generate/"><img src="docs/assets/explorer.png" width="100%" alt="URSA-GW (Unified Residual Spectral Approximant for Gravitational Waves). Generate a waveform in the live Waveform Lab. Plus and cross polarizations of a 48 + 12 solar mass binary black hole with eccentricity and spin precession."></a>
</p>

<p align="center">
  <a href="https://thisshy.github.io/URSA-GW/generate/"><strong>Generate a waveform ↗</strong></a> &nbsp;·&nbsp;
  <a href="https://thisshy.github.io/URSA-GW/"><strong>Explorer</strong></a> &nbsp;·&nbsp;
  <a href="#quick-start"><strong>Quick start</strong></a> &nbsp;·&nbsp;
  <a href="#precession-eccentricity-and-tides"><strong>Waveforms</strong></a> &nbsp;·&nbsp;
  <a href="#model-files"><strong>Weights</strong></a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2611.04713"><strong>Paper</strong></a> &nbsp;·&nbsp;
  <a href="reproduction/README.md"><strong>Reproduction</strong></a> &nbsp;·&nbsp;
  <a href="CITATION.cff"><strong>Cite</strong></a>
</p>

**URSA-GW** (Unified Residual Spectral Approximant for Gravitational Waves) generates the plus and cross polarizations of gravitational waves from eccentric, precessing compact binaries. It returns both frequency-domain spectra in **2.09–4.22 ms** per binary in our [NVIDIA A800 benchmark](https://arxiv.org/pdf/2611.04713#page=9).

**[Waveform Lab](https://thisshy.github.io/URSA-GW/generate/)** runs live inference for [BBH](https://thisshy.github.io/URSA-GW/generate/#bbh), [BNS](https://thisshy.github.io/URSA-GW/generate/#bns) and [NSBH](https://thisshy.github.io/URSA-GW/generate/#nsbh). Enter your parameters, generate both polarizations and download the native spectra as an NPZ file. To compare two signals, select **Compare**, change one parameter and generate again.

The shared GPU service keeps the models in memory between requests and limits the request rate. The [waveform explorer](https://thisshy.github.io/URSA-GW/) offers precomputed examples for instant playback, including offline use.

## Quick start

Start with a fresh **Python 3.10+** environment. Install the CPU version with

```sh
git clone https://github.com/thisshy/URSA-GW.git
cd URSA-GW
python -m pip install .
```

For [CUDA inference](#cuda-inference) on Linux, install a CUDA build of PyTorch first, then replace the last command with `python -m pip install ".[cuda]"`.

### Model files

Choose one archive from [Zenodo](https://doi.org/10.5281/zenodo.25116543). Each ZIP contains the matching v2.3.1 model, spectral bases and any required calibration files.

| Source | Download | Model directory | A800 time¹ |
| :--- | :--- | :--- | ---: |
| Binary black hole | [BBH · 3.55 GB](https://zenodo.org/records/25116543/files/URSA-GW-v2.3.1-BBH.zip?download=1) | `models/BBH` | 2.71 ms |
| Binary neutron star | [BNS · 7.45 GB](https://zenodo.org/records/25116543/files/URSA-GW-v2.3.1-BNS.zip?download=1) | `models/BNS` | 4.22 ms |
| Neutron star–black hole | [NSBH · 7.84 GB](https://zenodo.org/records/25116543/files/URSA-GW-v2.3.1-NSBH.zip?download=1) | `models/NSBH` | 2.09 ms |

<sub>¹ Time to generate both polarizations for one binary with the model loaded. The BNS timing includes the NRPM postmerger extension. See <a href="https://arxiv.org/pdf/2611.04713#page=10">Table 4</a> for batch measurements.</sub>

For the [BBH example](examples/generate_waveform.py), place the BBH archive in the repository root and run

```sh
python -m zipfile -e URSA-GW-v2.3.1-BBH.zip .
python examples/generate_waveform.py models/BBH
```

Open `waveform.npz` with NumPy. It contains the 8,192 positive frequencies in `frequency_hz` and the two complex strain spectra in `h_plus` and `h_cross`.

<details>
<summary><strong>Verify the download and directory layout</strong></summary>

Compare the archive against [SHA256SUMS.txt](https://zenodo.org/records/25116543/files/SHA256SUMS.txt?download=1) before extracting. Pass the directory containing `model.pt` to `WaveformGenerator`.

```text
models/BBH/
├── model.pt
└── basis/
    ├── manifest.json
    ├── frequency_hz.npy
    ├── coefficient_mean.npy
    ├── coefficient_std.npy
    ├── mode_-2.npz
    ├── mode_-1.npz
    ├── mode_+0.npz
    ├── mode_+1.npz
    └── mode_+2.npz
```

The other archives follow the same layout. Keep `models/NSBH/activation_factors.pt` for CUDA inference and `models/BNS/postmerger.npz` for the optional BNS extension.

</details>

## Precession, eccentricity and tides

The [explorer](https://thisshy.github.io/URSA-GW/) opens with a 48 + 12 M☉ binary black hole, eccentricity **0.19** at 5 Hz and effective precession spin **χₚ ≈ 0.57**. Pause during inspiral, turn on **Circular baseline** and toggle each effect. The dashed curves keep the masses, axial spins and viewing angles fixed while setting eccentricity, in-plane spins and tidal deformabilities to zero.

| Open a system | Masses (M☉) | Eccentricity | Tidal deformabilities (Λ₁, Λ₂) |
| :--- | ---: | ---: | ---: |
| [BBH](https://thisshy.github.io/URSA-GW/#bbh) | 48 + 12 | 0.19 at 5 Hz | 0, 0 |
| [BNS](https://thisshy.github.io/URSA-GW/#bns) | 1.495 + 1.30 | 0.19 at 70 Hz | 310, 690 |
| [NSBH](https://thisshy.github.io/URSA-GW/#nsbh) | 4.9 + 1.4 | 0.18 at 70 Hz | 0, 650 |

Each switch combination loads a precomputed URSA-GW v2.3.1 prediction at 100 Mpc. The two time windows show inspiral and merger separately. Each polarization has a fixed scale within its window. The orbit is schematic. For offline use, download [`docs/index.html`](docs/index.html) and open it in a browser.

<details>
<summary><strong>Compare the three examples from the paper near merger</strong></summary>

The animation cycles through precession alone, eccentricity alone, both together, and finally both with tidal effects.

![URSA-GW plus and cross polarizations for BBH, BNS and NSBH. Solid curves show the selected effects over a dashed circular baseline.](docs/assets/effects.gif)

Watch the **BNS** row as tides switch on. The earlier cycles shift relative to the dashed curve. The **NSBH** model includes tides on the neutron star only, and the **BBH** signal stays unchanged.

**How the curves were generated and aligned**

Each row uses the masses, line of sight and spin components along the orbital axis of one example in [Table 3](https://arxiv.org/pdf/2611.04713#page=9). The solid and dashed curves are URSA-GW predictions at 100 Mpc. Turning off an effect sets the corresponding inputs to zero.

| Effect | Inputs that change |
| :--- | :--- |
| Spin precession | Spin components in the orbital plane |
| Eccentricity | Orbital eccentricity at 5 Hz for BBH or 70 Hz for BNS and NSBH |
| Tides | Tidal deformability of each neutron star |

The comparison uses the standard BNS model through merger. For each waveform, time zero is the peak of the combined polarization envelope. We set the phase of the analytic plus signal to zero there and apply the same phase rotation to the cross signal. Both polarizations and all variants in each row share one amplitude scale. The time windows differ between rows.

</details>

## Generate a waveform

This example uses rounded parameters for the 36.66 + 23.34 solar mass binary in [Table 3](https://arxiv.org/pdf/2611.04713#page=9).

```python
from math import pi
from ursa_gw import WaveformGenerator

model = WaveformGenerator("models/BBH")
binary = [
    36.66 / 23.34, 0.105,     # mass ratio and eccentricity
    0.178, -0.014, 0.548,     # spin of the heavier black hole
    -0.085, 0.089, 0.387,     # spin of the lighter black hole
    60.0, 0.0, 0.0,           # total mass and two tidal deformabilities
]
h_plus, h_cross = model.predict(
    binary, inclination=pi / 3, azimuth=0.7, polarization=0.2,
    luminosity_distance_mpc=100.0,
)
frequency_hz = model.frequency_hz
```

The model returns complex spectra in seconds on a **nonuniform** frequency grid. The convention is `h = h_plus - i h_cross`. Use `frequency_hz` when plotting or integrating the signal.

![Plus-polarization spectra for BBH, BNS and NSBH at 100 Mpc. The colored URSA-GW curves track the white TEOBResumS-Dalí curves.](docs/assets/spectra.png)

The colored curves show the plus-polarization spectra for the three binaries in Table 3 at 100 Mpc. Each panel extends to the system’s reference merger frequency. [Figure 6](https://arxiv.org/pdf/2611.04713#page=9) compares the signals in both time and frequency.

<details>
<summary><strong>View the time-domain signals near merger</strong></summary>

![Plus polarization near merger for the BBH, BNS and NSBH examples in Table 3.](docs/assets/ursa-gw.gif)

The curves show the plus polarization in slow motion. Each signal uses the peak time and maximum absolute strain of its reference waveform. The binary illustrations are schematic.

</details>

<details>
<summary><strong>Plot the spectrum in Python</strong></summary>

With Matplotlib installed, continue from the example above.

```python
import matplotlib.pyplot as plt
import numpy as np

fig, ax = plt.subplots()
ax.loglog(frequency_hz, np.abs(h_plus), label="Plus")
ax.loglog(frequency_hz, np.abs(h_cross), label="Cross")
ax.set(xlabel="Frequency (Hz)", ylabel="Spectral amplitude (1/Hz)")
ax.legend()
plt.show()
```

</details>

## Parameter ranges

Supply the [11 intrinsic parameters](ursa_gw/parameters.py) in this order.

```text
q, e, s1x, s1y, s1z, s2x, s2y, s2z, mass_msun, lambda1, lambda2
```

Masses are in detector-frame solar masses. The mass ratio is q = m₁/m₂ ≥ 1 and `mass_msun` is m₁ + m₂. Give spin components and eccentricity at the lower edge of the frequency band. All angles are in radians.

| Source | Masses and mass ratio | Spin magnitudes | Frequency band | Positive frequencies |
| :--- | :--- | :--- | ---: | ---: |
| **BBH** | m₁ + m₂ = 60, q ≤ 6 | Both ≤ 0.6 | 5–1,024 Hz | 8,192 |
| **BNS** | 1 ≤ m₂ ≤ m₁ ≤ 2, q ≤ 1.5 | Both ≤ 0.2 | 70–8,192 Hz | 16,384 |
| **NSBH** | m₁ ≥ 2.5, 1 ≤ m₂ ≤ 2, q ≤ 5 | BH ≤ 0.6, NS ≤ 0.2 | 70–8,192 Hz | 8,192 |

All classes support **0 ≤ e ≤ 0.2**. The dimensionless tidal deformability is zero for a black hole and ranges from 0 to 1,000 for a neutron star. In NSBH binaries, object 1 is the black hole.

## Modes and BBH mass scaling

Each binary class has its own weights. An analytic inspiral baseline supplies the leading phase and amplitude. A gated network learns the residual spectra, with radial sidebands during inspiral and a separate correction near merger.

`model.modes(binary)` returns five normalized quadrupole modes in order m = −2, −1, 0, 1, 2 on `model.signed_frequency_hz`. For a different BBH mass, reuse the 60-solar-mass modes and rescale both the strain and frequency grid.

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

For detector-frame total mass M in solar masses, the reference frequency is 5 × 60/M Hz. Specify the eccentricity and spins at this scaled frequency.

## CUDA inference

Set `device="cuda"` for single waveforms. For batches, use `batch_size=32` for BBH or `batch_size=48` for BNS and NSBH. Here we vary only the eccentricity of the [BBH example](#generate-a-waveform).

```python
import numpy as np

gpu = WaveformGenerator("models/BBH", device="cuda", batch_size=32)
binaries = np.tile(binary, (3, 1))
binaries[:, 1] = [0.0, 0.1, 0.2]
spectra = gpu.predict_batch(binaries, inclination=0.7, luminosity_distance_mpc=100.0)
```

For `(N, 11)` inputs, `predict_batch` returns `(N, 2, F)` in input order. The rows share the viewing angles. Supply one distance for the batch or one distance per binary.

Keep the generator loaded across calls to reuse CUDA graphs. We benchmarked the Triton kernels with Python 3.12, PyTorch 2.6, Triton 3.2, CUDA 12.4 and an NVIDIA A800.

### BNS postmerger signal

The default BNS model ends at merger. For nonspinning binaries in the calibration range, enable the NRPM extension on CUDA.

```python
bns = WaveformGenerator("models/BNS", device="cuda", postmerger=True)
binary_bns = [1.0, 0.03, 0, 0, 0, 0, 0, 0, 2.7, 500, 500]
h_plus, h_cross = bns.predict(binary_bns, inclination=0.7, luminosity_distance_mpc=100)
```

The extension checks the calibration bounds, aligns the spectra over 440–790 Hz and blends them over 750–1,300 Hz.

## Reproducing waveforms

The [reproduction guide](reproduction/README.md) covers building the TEOBResumS-Dalí reference model, generating reference spectra, measuring face-on and joint polarization mismatches, and timing inference.

### Tests and attribution

The unit tests check the parameter domains, mode projection and mass scaling without downloading any weights.

```sh
python -m unittest discover -s tests
```

Please cite the [paper](https://arxiv.org/abs/2611.04713) and [software](CITATION.cff) when using URSA-GW. The [source code](LICENSE) is licensed under GPL-3.0-or-later and the [weights and spectral bases](https://doi.org/10.5281/zenodo.25116543) under CC BY 4.0. See [third-party notices](THIRD_PARTY_NOTICES.md) for the waveform libraries and NRPM implementation.
