# Derived from clipped_sum.py, SHA-256 76e216617488dc02a800be86fb2ae0107a69d369e45eb351e62375dc2ba37466. The numerical operations are unchanged.
"""The gradient of an update as the sum of two parts that are each clipped on their own (2026-11-30).

Why: the preference trainer added the gradient of the pair term and of the supervised term on real recordings and
clipped the SUM at norm 1. In the runs on the control signals the pair term's gradient had a norm of 60 to 450 and the
supervised term's of about 0.45, so the supervised term entered an update with a five-hundredth to a sixtieth of its
own strength (notebook, 2026-11-30, 13:20). With the two parts clipped separately the pair part of an update keeps the
size it had (the clipped sum was the pair term), and the supervised part arrives beside it at its own size.

    update gradient = clip(pair gradient, max_norm) + mix x clip(supervised gradient, max_norm)

Used by train_dpo_separate_clipping.py in this order within one update:
    backward of the pair term -> keep_clipped() -> zero the gradients -> backward of the supervised term -> add_kept()
Both functions work on the .grad fields in place; a parameter without a gradient in one part counts as zero there.
"""
import torch


def keep_clipped(parameters, max_norm):
    """Clips the current gradients at max_norm (as torch.nn.utils.clip_grad_norm_ does: one norm over all parameters) and
    returns (the norm before clipping, a detached copy of the clipped gradients, None where a parameter has none).
    The caller zeroes the gradients afterwards."""
    parameters = list(parameters)
    norm = float(torch.nn.utils.clip_grad_norm_(parameters, max_norm))
    return norm, [None if parameter.grad is None else parameter.grad.detach().clone() for parameter in parameters]


def add_kept(parameters, kept, max_norm, mix):
    """Clips the current gradients (the second part) at max_norm, scales them by mix and adds the kept first part.
    Returns the norm of the second part before clipping. Afterwards .grad holds the update gradient."""
    parameters = list(parameters)
    assert len(parameters) == len(kept), "the kept gradients do not belong to these parameters"
    norm = float(torch.nn.utils.clip_grad_norm_(parameters, max_norm))
    for parameter, first in zip(parameters, kept):
        if parameter.grad is None:
            parameter.grad = first  # may be None: no gradient in either part
        else:
            parameter.grad.mul_(mix)
            if first is not None:
                parameter.grad.add_(first)
    return norm
