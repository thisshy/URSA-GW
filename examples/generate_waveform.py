"""Compute a pair of polarizations for a binary black hole."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from ursa_gw import WaveformGenerator


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="BBH model directory")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--output", type=Path, default=Path("waveform.npz"))
    args = parser.parse_args()

    model = WaveformGenerator(args.model, device=args.device)
    binary = [2.0, 0.1, 0.1, 0.05, 0.2, -0.05, 0.13, -0.02, 60.0, 0.0, 0.0]
    plus, cross = model.predict(
        binary, inclination=0.7, azimuth=0.15, polarization=0.3, luminosity_distance_mpc=100.0
    )
    np.savez(args.output, frequency_hz=model.frequency_hz, h_plus=plus, h_cross=cross)


if __name__ == "__main__":
    main()
