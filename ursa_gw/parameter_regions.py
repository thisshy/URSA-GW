"""Restrict each frozen correction head to nonzero C2 interpolation weights."""

import torch
import torch.nn.functional as F

from .physical_inputs import physical_phase_conditioning


def _active_regions(head, q, e):
    if head.fine_experts == 1:
        return (0,)

    def active(value, split, width):
        step = (value - split) / width
        if step < -0.5 - 1e-12:
            return (0,)
        if step > 0.5 + 1e-12:
            return (1,)
        return (0, 1)

    qr = active(q, head.fine_q_split, head.fine_q_width)
    er = active(e, head.fine_e_split, head.fine_e_width)
    return tuple(qi + 2 * ei for ei in er for qi in qr)


def route_for(model, raw):
    active = model.active_lf_route(raw)
    q, e = map(float, raw[:2])
    return (
        active,
        tuple(_active_regions(model.lf[i], q, e) for i in active),
        _active_regions(model.hf, q, e),
    )


def coefficients(head, raw, regions):
    if len(regions) == 1 and head.fine_experts == 4:
        return head._inference_selected(raw, regions[0])
    features = head.input_features(raw)
    condition = (
        physical_phase_conditioning(raw, head.source)
        if head.physical_phase_inputs or head.fine_phase_inputs
        else None
    )
    hidden = (
        F.silu(head.stem[0](features) + head.phase_stem(condition))
        if head.physical_phase_inputs
        else head.stem(features)
    )
    hidden = head.norm(head.blocks(hidden))
    coarse_spline = head.head(hidden.double()) * head.coefficient_scale
    features = torch.cat((hidden, condition), -1) if head.fine_phase_inputs else hidden
    reference = None
    deep_reference = None
    fine = None
    white = None
    if len(regions) > 1:

        def transition(value, split, width):
            u = ((value - split) / width + 0.5).clamp(0.0, 1.0)
            return u.pow(3) * (10.0 - 15.0 * u + 6.0 * u.square())

        q = transition(raw[:, 0], head.fine_q_split, head.fine_q_width)
        e = transition(raw[:, 1], head.fine_e_split, head.fine_e_width)
        gates = ((1 - e) * (1 - q), (1 - e) * q, e * (1 - q), e * q)
    for region in regions:
        trunk = head.fine_trunk if region == 0 else head.extra_fine_trunks[region - 1]
        projection = (
            head.fine_projection if region == 0 else head.extra_fine_projections[region - 1]
        )
        z = projection(trunk(features)).double()
        deep = head.deep_coefficients(region, features, raw) if head.fine_deep_blocks else None
        if deep is not None and head.fine_deep_coordinate == "raw":
            z = z + deep
            deep = None
        if reference is None:
            fine = reference = z
            white = deep_reference = deep
        else:
            fine = fine + gates[region][:, None] * (z - reference)
            if deep is not None:
                white = white + gates[region][:, None] * (deep - deep_reference)
    pieces = (coarse_spline, fine * head.fine_coefficient_scale)
    if white is not None:
        pieces += (white * head.fine_coefficient_scale,)
    return torch.cat(pieces, -1)
