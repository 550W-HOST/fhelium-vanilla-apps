"""Llama 3.2 1B model configuration and encrypted decoder entry point."""

from __future__ import annotations

from typing import Literal

import torch

from . import reference as R
from .decoder import COMPONENTS, Decoder, Ranges

SPEC = R.LLAMA32_1B
TITLE = "Llama 3.2 1B"
# Ratio 2^14 fits the degree-127 paired scalar refresh; wider intervals refresh the root before correction.
DEFAULT_RANGES = Ranges(
    scalar_refresh_ratio=2.0**14, ms_low=2.0**-13, ms_ratio=2.0**14, score=48.0
)

__all__ = ["COMPONENTS", "Llama32_1B", "Model", "Ranges", "SPEC", "TITLE"]


class Llama32_1B(Decoder):
    def __init__(
        self,
        *,
        weights: str = "random",
        device: str | torch.device = "cuda:0",
        ranges: Ranges = DEFAULT_RANGES,
        layers: int | None = None,
        seed: int = 0,
        graph: bool | Literal["auto"] = "auto",
        decode_only: bool = False,
    ) -> None:
        super().__init__(
            SPEC,
            weights=weights,
            device=device,
            ranges=ranges,
            layers=layers,
            seed=seed,
            graph=graph,
            decode_only=decode_only,
        )


Model = Llama32_1B
