"""Attention-health metrics.

The Stage-2 checkpoint's attention collapsed to a near-uniform distribution and
nothing measured it: BLEU stayed good because the decoder learned to ignore the
context vector. These metrics make that failure observable. They are cheap,
pure tensor ops, and every public ``summarize*`` returns plain floats so they
can be logged and stored in a checkpoint.

Reference values for a 7x7 grid (N = 49):

- uniform attention: entropy = ln 49 ~= 3.8918, max/min ratio = 1.0
- healthy attention: entropy well below that, max/min ratio comfortably > 1
"""

import math

import torch

NATURAL_LOG_49 = math.log(49.0)


def spatial_entropy(weights, eps=1e-9):
    """Entropy (nats) of each distribution along the last dimension.

    Args:
        weights: [..., N] non-negative values that sum to 1 along the last dim.

    Returns:
        Tensor of shape [...].
    """
    w = weights.clamp_min(eps)
    return -(w * w.log()).sum(dim=-1)


def max_min_ratio(weights, eps=1e-9):
    """Ratio of the largest to the smallest weight per distribution.

    Args:
        weights: [..., N].

    Returns:
        Tensor of shape [...].
    """
    low = weights.min(dim=-1).values.clamp_min(eps)
    return weights.max(dim=-1).values / low


def summarize(weights):
    """Attention health of a [..., N] weight tensor as plain floats.

    Empty / single-element inputs are handled: the caller gets ``n_words = 0``
    and zeroed values instead of an exception.
    """
    w = weights.detach()
    if w.numel() == 0:
        return {
            "n_words": 0,
            "entropy": 0.0,
            "entropy_max": 0.0,
            "ratio_median": 0.0,
            "max_weight_mean": 0.0,
        }
    entropy = spatial_entropy(w)
    ratio = max_min_ratio(w)
    return {
        "n_words": int(w.numel() // w.shape[-1]),
        "entropy": float(entropy.mean().item()),
        "entropy_max": float(entropy.max().item()),
        "ratio_median": float(ratio.median().item()),
        "max_weight_mean": float(w.max(dim=-1).values.mean().item()),
    }


def merge_summaries(parts):
    """Merge per-batch summaries into one by averaging scalar fields.

    Keeps ``n_words`` as a sum and ignores empty parts.
    """
    parts = [p for p in parts if p and p.get("n_words", 0) > 0]
    if not parts:
        return {
            "n_words": 0,
            "entropy": 0.0,
            "entropy_max": 0.0,
            "ratio_median": 0.0,
            "max_weight_mean": 0.0,
        }
    fields = ("entropy", "ratio_median", "max_weight_mean")
    merged = {f: sum(p[f] for p in parts) / len(parts) for f in fields}
    merged["entropy_max"] = max(p["entropy_max"] for p in parts)
    merged["n_words"] = sum(p["n_words"] for p in parts)
    return merged


def is_healthy(health, max_entropy=3.0, min_ratio=3.0, max_weight_mean=0.7):
    """Binary acceptance check used by the best-checkpoint rule.

    Three conditions must hold:

    1. ``entropy`` is below ``max_entropy`` (default 3.0 nats, below ln 49 ≈ 3.89).
       This prevents the uniform distribution that the Stage-2 checkpoint produced.

    2. ``ratio_median`` is above ``min_ratio`` (default 3.0).
       This prevents a flat distribution where every cell gets ~1/49 ≈ 2%.

    3. ``max_weight_mean`` is below ``max_weight_mean`` (default 0.7).
       This prevents a one-hot or near-one-hot collapse where a single cell dominates
       every word's attention.  ``max_weight_mean`` is the mean across words of the
       largest attention weight per word; values near 1.0 mean one cell always wins.
    """
    if not health or health.get("n_words", 0) == 0:
        return False
    ok = health["entropy"] <= max_entropy
    ok = ok and health["ratio_median"] >= min_ratio
    ok = ok and health.get("max_weight_mean", 1.0) <= max_weight_mean
    return ok
