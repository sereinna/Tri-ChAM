"""Tri-ChAM-only reward and BoltzIF sequence-loss integration.

The external generator owns backbone sampling, reward-to-weight conversion and
optimizer steps. These helpers require no BoltzGen or BoltzIF source imports.
"""

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F


def tricham_reward(probabilities) -> torch.Tensor:
    """Use frozen classifier probabilities directly, without extra properties."""
    reward = torch.as_tensor(probabilities).detach()
    if not reward.is_floating_point():
        reward = reward.float()
    if reward.ndim != 1 or reward.numel() == 0:
        raise ValueError("Expected one probability per candidate in a nonempty batch")
    if not torch.isfinite(reward).all() or ((reward < 0) | (reward > 1)).any():
        raise ValueError("Tri-ChAM probabilities must be finite and lie in [0, 1]")
    return reward


def sequence_loss(logits, targets, valid_design_mask, weights=None) -> torch.Tensor:
    """Mean residue cross-entropy per sequence, followed by weighted averaging.

    Logits have shape (batch, residues, vocabulary); targets and the intersection
    of valid/design masks have shape (batch, residues). Omit weights for the
    uniform control. Supplied weights are fixed values from the external RWR
    transform, not differentiable functions of the decoder parameters.
    """
    if logits.ndim != 3 or targets.shape != logits.shape[:2]:
        raise ValueError("Expected residue logits and matching target indices")
    mask = torch.as_tensor(valid_design_mask, device=logits.device, dtype=torch.bool)
    if mask.shape != targets.shape or mask.shape[0] == 0:
        raise ValueError("The valid design mask must match a nonempty target batch")
    counts = mask.sum(dim=1)
    if (counts == 0).any():
        raise ValueError(
            "Each sequence must contain at least one valid design position"
        )
    token_ce = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
    sequence_nll = (token_ce * mask.float()).sum(dim=1) / counts.clamp_min(1)
    if weights is None:
        weights = torch.ones_like(sequence_nll)
    else:
        weights = torch.as_tensor(
            weights, device=sequence_nll.device, dtype=sequence_nll.dtype
        ).detach()
    if weights.shape != sequence_nll.shape:
        raise ValueError("Expected one weight per sequence")
    if not torch.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError(
            "Sample weights must be finite, nonnegative and have a positive sum"
        )
    return (weights * sequence_nll).sum() / weights.sum().clamp_min(1e-8)


def anchor_penalty(
    decoder: nn.Module, initial_parameters: Mapping[str, torch.Tensor]
) -> torch.Tensor:
    """Mean squared parameter displacement from a detached initial decoder copy."""
    parameters = list(decoder.named_parameters())
    if not parameters:
        raise ValueError("The decoder has no parameters to anchor")
    total = parameters[0][1].new_zeros(())
    count = 0
    for name, parameter in parameters:
        if name not in initial_parameters:
            raise ValueError(f"Missing initial decoder parameter: {name}")
        reference = initial_parameters[name].detach().to(parameter.device)
        if reference.shape != parameter.shape:
            raise ValueError(f"Initial decoder parameter shape differs: {name}")
        total = total + (parameter - reference).square().sum()
        count += parameter.numel()
    return total / count
