from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F


def tricham_reward(probabilities) -> torch.Tensor:
    reward = torch.as_tensor(probabilities).detach()
    if not reward.is_floating_point():
        reward = reward.float()
    return reward


def sequence_loss(logits, targets, valid_design_mask, weights=None) -> torch.Tensor:
    """Weighted mean of per-sequence residue cross-entropy.

    Logits have shape (batch, residues, vocabulary); targets and the intersection
    of valid/design masks have shape (batch, residues). Weights are held fixed
    during optimization and default to uniform values.
    """
    mask = torch.as_tensor(valid_design_mask, device=logits.device, dtype=torch.bool)
    if mask.shape != targets.shape or not mask.any(dim=1).all() or not mask.numel():
        raise ValueError("Invalid design mask")
    counts = mask.sum(dim=1)
    token_ce = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
    sequence_nll = (token_ce * mask.float()).sum(dim=1) / counts.clamp_min(1)
    if weights is None:
        weights = torch.ones_like(sequence_nll)
    else:
        weights = torch.as_tensor(
            weights, device=sequence_nll.device, dtype=sequence_nll.dtype
        ).detach()
    if (
        weights.shape != sequence_nll.shape
        or not torch.isfinite(weights).all()
        or (weights < 0).any()
        or weights.sum() <= 0
    ):
        raise ValueError("Invalid sequence weights")
    return (weights * sequence_nll).sum() / weights.sum().clamp_min(1e-8)


def anchor_penalty(
    decoder: nn.Module, initial_parameters: Mapping[str, torch.Tensor]
) -> torch.Tensor:
    """Mean squared deviation from the initial decoder parameters."""
    parameters = list(decoder.named_parameters())
    total = parameters[0][1].new_zeros(())
    count = 0
    for name, parameter in parameters:
        reference = initial_parameters[name].detach().to(parameter.device)
        if reference.shape != parameter.shape:
            raise ValueError(f"Parameter shape mismatch: {name}")
        total = total + (parameter - reference).square().sum()
        count += parameter.numel()
    return total / count
