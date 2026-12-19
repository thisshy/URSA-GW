"""Measure resident waveform generation, including both polarizations on the host."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ursa_gw import WaveformGenerator, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("parameters", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--postmerger", action="store_true")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("Expected a positive repeat count")
    rows = np.atleast_2d(np.load(args.parameters, allow_pickle=False))
    if rows.ndim != 2 or rows.shape[1] != 11 or not len(rows):
        parser.error("Expected an N by 11 intrinsic parameter array")
    model = WaveformGenerator(
        args.model, device=args.device, batch_size=args.batch_size, postmerger=args.postmerger
    )
    for row in rows:
        validate(model.source, row)

    def generate():
        model.predict_batch(rows, 0.0, luminosity_distance_mpc=100.0)
        if args.device == "cuda":
            torch.cuda.synchronize()

    generate()
    elapsed = []
    for _ in range(args.repeat):
        start = perf_counter()
        generate()
        elapsed.append(perf_counter() - start)
    seconds = np.median(elapsed)
    print(
        f"{model.source}, N={len(rows)}, median={seconds:.8g} s, {len(rows) / seconds:.6g} waveforms/s"
    )


if __name__ == "__main__":
    main()
