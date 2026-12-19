# Third-party notices

URSA-GW uses [LALSuite](https://git.ligo.org/lscsoft/lalsuite) for the aligned-spin TaylorF2 phasing coefficients. NumPy, SciPy and PyTorch provide the numerical and network operations. The CUDA implementation also uses Numba and Triton. These dependencies retain their own licenses.

The BNS postmerger implementation uses the [NRPM model](https://arxiv.org/abs/1908.11418) and code adapted from [bajes 1.3.0](https://github.com/matteobreschi/bajes). The relevant functions retain the original [MIT license and copyright notice](ursa_gw/_nrpm/LICENSE). The [source manifest](ursa_gw/_nrpm/identity.json) records the upstream files and local adaptations.

The reference waveforms used to train the models were generated with [TEOBResumS](https://bitbucket.org/teobresums/teobresums). Please cite the waveform models relevant to your application.

[The reference waveform patch](reproduction/teobresums.patch) modifies TEOBResumS revision `5504fdb736d2c63df49632f0afc90ddf553b2693` by the TEOBResumS authors. The URSA-GW changes (December 2026) export source modes and Euler angles, preserve binary types and handle spin and tidal-disruption endpoints. The patch is distributed under the [GNU GPL v3](LICENSE).
