import torch
import torch.nn.functional as F


def captioning_loss(logits, labels, pad_id=0):
    """Masked teacher-forcing cross-entropy over a caption batch.

    logits [B, T, V] produced by consuming labels[..., 0:T]; each logit at
    position t predicts the token at position t+1, so labels are shifted by
    one. Positions holding <PAD> contribute nothing to the loss.

    Args:
        logits: [B, T, vocab_size].
        labels: [B, T] token ids (<SOS> ... <EOS>, PAD-padded).
        pad_id: token id ignored by the loss (default <PAD>=0).

    Returns:
        scalar loss (0.0 if no non-pad target remains after the shift).
    """
    if logits.shape[0] == 0 or labels.shape[0] == 0:
        return logits.sum() * 0.0

    shifted_logits = logits[:, :-1].reshape(-1, logits.shape[-1])
    shifted_labels = labels[:, 1:].reshape(-1)

    if shifted_labels.numel() == 0:
        return logits.sum() * 0.0

    valid = shifted_labels != pad_id
    if not valid.any():
        return logits.sum() * 0.0

    return F.cross_entropy(
        shifted_logits[valid],
        shifted_labels[valid],
    )


def doubly_stochastic_reg(weights, labels, pad_id=0, reduce="sum"):
    """Doubly-stochastic attention regularization (Xu et al., 2015).

    Encourages, for each image region i, the sum of attention weights over all
    decoding timesteps to be ~1:  lambda * sum_i (1 - sum_t alpha_{t,i})^2.

    With ``reduce="sum"`` (legacy) the penalty grows with the number of regions
    (49), so at the old weight of 1.0 it produced ~17-30 and swamped the
    cross-entropy (~10). ``reduce="mean"`` averages over regions instead, which
    keeps the term O(1) so it acts as a nudge rather than the objective.

    Args:
        weights: [B, T, N] full attention-weight sequence (softmax over regions).
        labels:  [B, T] token ids (<SOS> ... <EOS>, PAD-padded).
        pad_id:  token id whose timesteps are excluded from the time-sum.
        reduce:  "sum" (legacy) or "mean" over regions.
    """
    if reduce not in ("sum", "mean"):
        raise ValueError(f"unknown reduce {reduce!r}")
    attn_mask = (labels[:, 1:] != pad_id).float()      # [B, T-1]
    w = weights[:, : attn_mask.shape[1]]               # drop col predicting past <EOS>
    w = w * attn_mask.unsqueeze(-1)                    # zero padded timesteps
    col_sum = w.sum(dim=1)                             # [B, N], sum over time per region
    per_image = (1.0 - col_sum).pow(2)                 # [B, N]
    if reduce == "mean":
        return per_image.mean(dim=1).mean()
    return per_image.sum(dim=1).mean()                 # mean over batch, sum over regions


def attention_entropy_hard(weights, labels, pad_id=0, eps=1e-9):
    """Masked mean entropy of the spatial attention distribution.

    Returns a tensor of shape [] (or a graph-connected zero when no timestep is
    valid). Used for logging; the training penalty is `attention_entropy_band`.
    """
    mask = (labels[:, 1:] != pad_id).float()
    w = weights[:, : mask.shape[1]].clamp_min(eps)
    entropy = -(w * w.log()).sum(dim=-1)               # [B, T-1]
    n = mask.sum()
    if float(n) == 0.0:
        return weights.sum() * 0.0
    return (entropy * mask).sum() / n


def attention_entropy_band(weights, labels, pad_id=0, low=2.5, high=3.2, eps=1e-9):
    """Two-sided entropy hinge on the spatial attention distribution.

    A one-sided penalty (only "too flat") cannot prevent the opposite failure,
    attention collapsing onto a single cell for every word. This penalizes
    entropy outside [low, high], measured in nats over the 49 regions
    (ln 49 ~= 3.8918 is the uniform distribution).

    Returns a scalar tensor.
    """
    if not low <= high:
        raise ValueError(f"entropy band is empty: low={low} high={high}")
    mask = (labels[:, 1:] != pad_id).float()
    w = weights[:, : mask.shape[1]].clamp_min(eps)
    entropy = -(w * w.log()).sum(dim=-1)               # [B, T-1]
    n = mask.sum()
    if float(n) == 0.0:
        return weights.sum() * 0.0
    penalty = torch.relu(entropy - high) + torch.relu(low - entropy)
    return (penalty * mask).sum() / n