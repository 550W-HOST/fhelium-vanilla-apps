"""Llama 3 8B model configuration and encrypted decoder entry point."""

from __future__ import annotations

from typing import Literal

import torch

from . import reference as R
from .decoder import COMPONENTS, Decoder, Ranges

SPEC = R.LLAMA3_8B
TITLE = "Llama 3 8B"
# Ratio 2^14 fits the degree-127 paired scalar refresh; wider intervals refresh the root before correction.
DEFAULT_RANGES = Ranges(
    scalar_refresh_ratio=2.0**14, ms_low=0.0, ms_ratio=2.0**20, score=104.0
)

__all__ = ["COMPONENTS", "Llama3_8B", "Model", "Ranges", "SPEC", "TITLE"]


class Llama3_8B(Decoder):
    _preencode_prefill = False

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


Model = Llama3_8B
