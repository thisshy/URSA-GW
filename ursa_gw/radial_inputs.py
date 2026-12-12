"""Exact parameter-only radial phase coordinates reused within one combined forward."""

from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
import torch

RADIAL_INPUT_POINTS = 32
RADIAL_INPUT_DIM = 4 * RADIAL_INPUT_POINTS
RADIAL_INPUT_RANGE = (1.6, 3.9)
RADIAL_INPUT_LAYOUT = "radial_kpm1_32_F1p6_to_3p9_v1"
_RADIAL_INPUTS = ContextVar("radial_inputs", default=None)


def radial_positions(frequency, negative_lf_indices, f0):
    physical = np.abs(np.asarray(frequency)[np.asarray(negative_lf_indices)])
    targets = np.geomspace(
        RADIAL_INPUT_RANGE[0] * float(f0), RADIAL_INPUT_RANGE[1] * float(f0), RADIAL_INPUT_POINTS
    )
    positions = np.argmin(abs(np.log(physical[:, None] / targets[None, :])), axis=0)
    if len(np.unique(positions)) != RADIAL_INPUT_POINTS:
        raise ValueError("Native LF grid must resolve the radial input points")
    return positions.astype(np.int64)


def extract_radial_inputs(phase, positions):
    if phase.ndim != 4 or phase.shape[1] != 2 or phase.shape[-1] != 3:
        raise ValueError("Original signed three-radial phase layout required")
    selected = (
        phase[:, 0]
        .index_select(1, torch.as_tensor(positions, device=phase.device))
        .index_select(2, torch.tensor([0, 2], device=phase.device))
    )
    values = torch.cat((selected.real.flatten(1), selected.imag.flatten(1)), -1).float()
    if values.shape[1] != RADIAL_INPUT_DIM:
        raise RuntimeError("Radial descriptor layout differs")
    return values


@contextmanager
def radial_input_context(context, positions):
    if context is None:
        raise ValueError("Parameter context required for exact radial inputs")
    token = _RADIAL_INPUTS.set(
        dict(
            source=context["source"],
            raw11=context["raw11"],
            features=extract_radial_inputs(context["lf_phase"], positions),
        )
    )
    try:
        yield
    finally:
        _RADIAL_INPUTS.reset(token)


def current_radial_inputs(raw, source):
    context = _RADIAL_INPUTS.get()
    if context is None or context["source"] != source:
        raise RuntimeError(
            "Exact radial branches require their complete combined-model parameter context"
        )
    expected = context["raw11"]
    same = (
        raw.shape == expected.shape
        and raw.device == expected.device
        and raw.dtype == expected.dtype
        and raw.data_ptr() == expected.data_ptr()
    )
    if not same and (
        raw.shape != expected.shape
        or raw.device != expected.device
        or not torch.equal(raw, expected)
    ):
        raise RuntimeError("Radial parameter context differs from neural query")
    return context["features"]
