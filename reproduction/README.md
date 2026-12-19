# Waveform reproduction

The scripts use the [v2.3.1 weights and spectral bases](https://doi.org/10.5281/zenodo.25116543).
Follow the [installation and model layout](../README.md) in the repository root. Use
a Linux environment with Python 3.10 or 3.11, a C compiler, Python headers and GSL
development files. Build the reference extension in the same environment as URSA-GW.

## Reference model

Run these commands from the URSA-GW repository root in a fresh shell. The patch
targets the indicated TEOBResumS revision. It exports the coprecessing quadrupole
and Euler angles, preserves the binary type, and corrects two endpoint cases.
The standard five-output Python interface lacks the rotation data.

```sh
python -m pip install finufft setuptools
root="$PWD"
git clone https://bitbucket.org/teobresums/teobresums.git ../teob-dali
(
  cd ../teob-dali &&
  git checkout --detach 5504fdb736d2c63df49632f0afc90ddf553b2693 &&
  git apply "$root/reproduction/teobresums.patch" &&
  cd Python &&
  python setup.py build_ext --inplace
)
export PYTHONPATH="$root/../teob-dali/Python${PYTHONPATH:+:$PYTHONPATH}"
```

## Reference spectra and mismatch

```sh
python reproduction/evaluate.py models/BBH results/BBH --device cuda --count 1000 --seed 42
```

Use `models/BNS` or `models/NSBH` with a separate output directory for each class.
CPU inference uses full precision. The paper reports accelerated CUDA inference.
For a fixed set of binaries, replace `--count 1000` with `--parameters inputs.npy`,
an array with 11 columns in the [documented order](../README.md).
A seed generates a fresh sample from the specified distribution. The original random
draws are not bundled.

The output contains `parameters.npy`, the signed grid `frequency_hz.npy`, and
`mismatch.csv`. Each row gives the face-on plus mismatch and the joint mismatch
at one isotropic viewing direction. Both use trapezoidal weights without detector
noise and optimize one time and phase shift across the selected channels.
BNS comparisons here end at merger. Use `--save-modes` to retain the five complex
reference spectra per binary in order from m = −2 to 2.

For training references, use a different seed and directory. The following command
writes one spectrum array per binary using the enriched distribution in Sec. III A.
A full training set contains 200,000 binaries per class and requires substantial disk space.

```sh
python reproduction/evaluate.py models/BBH references/BBH --training --count 100 --seed 43
```

## Inference time

```sh
python reproduction/timing.py models/BBH results/BBH/parameters.npy --batch-size 32
```

The input row count sets the total workload. Use one row and `--batch-size 1` for latency.
The CUDA batch sizes are 32 for BBH and 48 for BNS and NSBH. Use `--postmerger` only
with calibrated nonspinning BNS inputs and the CUDA extension. The script reports
the median wall time after warm-up, including transfer of the spectra to the host.
