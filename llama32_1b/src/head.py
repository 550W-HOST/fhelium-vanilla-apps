"""Client completion of the final RMSNorm scaling."""

import torch


def finish_logits(
    numerators: torch.Tensor, mean_square: torch.Tensor, epsilon: float
) -> torch.Tensor:
    r"""Compute $z / \sqrt{ms+\epsilon}$ from decrypted head outputs."""
    return numerators / torch.sqrt(mean_square[..., None] + epsilon)
