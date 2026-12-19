"""Regenerate reference modes and evaluate URSA-GW on the same frequency grid."""

import argparse
import csv
from pathlib import Path

import finufft
import numpy as np
from reference import reference_modes, sample
from scipy.fft import next_fast_len
from scipy.optimize import minimize_scalar

from ursa_gw import PARAMETER_COLUMNS, WaveformGenerator, validate
from ursa_gw.projection import project_polarizations
from ursa_gw.quadrature import quadrature


class Mismatch:
    def __init__(self, frequency):
        self.f = np.ascontiguousarray(frequency, dtype=np.float64)
        self.w = quadrature(self.f)
        self.dt = 1 / (8 * self.f[-1])
        self.plans = {}

    def _peak(self, cross, window):
        if window not in self.plans:
            size = next_fast_len(int(np.ceil(2 * window / self.dt)) + 1)
            plan = finufft.Plan(1, (size,), eps=1e-12, isign=1, nthreads=1)
            plan.setpts(2 * np.pi * self.f * self.dt)
            self.plans[window] = plan, size
        plan, size = self.plans[window]
        center = (np.argmax(np.abs(plan.execute(cross))) - size // 2) * self.dt

        def overlap(t):
            return abs(np.sum(cross * np.exp(2j * np.pi * self.f * t)))

        optimum = minimize_scalar(
            lambda t: -overlap(t),
            method="bounded",
            bounds=(center - self.dt, center + self.dt),
            options={"xatol": 1e-13, "maxiter": 100},
        )
        if not optimum.success:
            raise RuntimeError("Time alignment failed")
        return max((overlap(t), t) for t in (0.0, center, optimum.x))

    def __call__(self, reference, prediction):
        a, b = (np.atleast_2d(np.asarray(v, dtype=complex)) for v in (reference, prediction))
        if a.shape != b.shape or a.ndim != 2 or a.shape[-1] != len(self.f):
            raise ValueError("Expected matching channel and frequency dimensions")
        norm = np.sqrt(np.sum(abs(a) ** 2 * self.w) * np.sum(abs(b) ** 2 * self.w))
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Invalid waveform norm")
        cross = np.ascontiguousarray(np.sum(a.conj() * b * self.w, axis=0) / norm)
        best, lag = self._peak(cross, 1.0)
        if abs(lag) > 0.95 or 1 - best > 1e-3:
            best = max(best, self._peak(cross, 8.0)[0])
        return 1.0 - np.clip(best, 0.0, 1.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--parameters", type=Path, help="N by 11 array in .npy format")
    group.add_argument("--count", type=int)
    parser.add_argument(
        "--training",
        action="store_true",
        help="Use the training distribution and save reference modes only",
    )
    parser.add_argument(
        "--save-modes",
        action="store_true",
        help="Save the signed reference modes as well as the metrics",
    )
    args = parser.parse_args()
    if args.training and args.parameters:
        parser.error("Use --count to sample the training distribution")
    model = WaveformGenerator(args.model, device=args.device)
    if args.parameters:
        rows = np.atleast_2d(np.load(args.parameters, allow_pickle=False))
        if rows.ndim != 2 or rows.shape[1] != 11 or len(rows) == 0:
            parser.error("Expected a nonempty N by 11 array")
        for row in rows:
            validate(model.source, row)
    else:
        rows = sample(
            model.source, 1000 if args.count is None else args.count, args.seed, args.training
        )
    f = model.signed_frequency_hz
    args.output.mkdir(parents=True, exist_ok=False)
    np.save(args.output / "parameters.npy", rows)
    np.save(args.output / "frequency_hz.npy", f)
    if args.training or args.save_modes:
        (args.output / "modes").mkdir()
    if args.training:
        for i, row in enumerate(rows):
            h = reference_modes(model.source, row, f)
            np.save(args.output / "modes" / f"{i:06d}.npy", h)
        return
    rng = np.random.default_rng(np.random.SeedSequence(args.seed).spawn(1)[0])
    n = len(rows)
    views = np.column_stack(
        (np.arccos(rng.uniform(-1, 1, n)), rng.uniform(0, 2 * np.pi, n), rng.uniform(0, np.pi, n))
    )
    metric = Mismatch(model.frequency_hz)
    errors = np.empty((n, 2))
    with (args.output / "mismatch.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [*PARAMETER_COLUMNS, "inclination", "azimuth", "polarization", "face_on_plus", "joint"]
        )
        for i, (row, angles) in enumerate(zip(rows, views)):
            truth = reference_modes(model.source, row, f)
            if args.save_modes:
                np.save(args.output / "modes" / f"{i:06d}.npy", truth)
            pred = model.modes(row)
            face = [project_polarizations(h, f, 0.0)[0] for h in (truth, pred)]
            joint = [project_polarizations(h, f, *angles) for h in (truth, pred)]
            errors[i] = metric(*face), metric(*joint)
            writer.writerow([*row, *angles, *errors[i]])
    for name, column in zip(("face_on_plus", "joint"), errors.T):
        print(f"{name}: n={n}, mean={column.mean():.8g}, median={np.median(column):.8g}")


if __name__ == "__main__":
    main()
