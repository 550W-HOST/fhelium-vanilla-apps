"""Encrypted, appendable K/V pages in head-interleaved slot order.

For hidden width H, a page holds T=32768/H tokens. Slot
``(k * heads + h) * T + r`` stores dimension k of head h at page offset r.
K and V share this layout. The prefill conversion operates homomorphically;
decode writes one sparse vector into the free column of the current page.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import torch
from fhelium.values import Ciphertext, PublicKey

from . import reference as R
from .decoder import LANES, TOKENS, Context, KVLayer


@dataclass
class KVCache:
    """Per-layer encrypted pages and the number of populated token columns."""

    layers: list[KVLayer]
    length: int

    @property
    def payload_bytes(self) -> int:
        return sum(
            c.data.numel() * c.data.element_size()
            for k, v in self.layers
            for c in (*k, *v)
        )


class SlotPermutation:
    """A periodic slot permutation evaluated by masked BSGS rotations."""

    def __init__(self, ctx: Context, name: str, source: torch.Tensor) -> None:
        self.ctx, self.name = ctx, name
        source = source.to(device=ctx.device, dtype=torch.int64)
        self.period = len(source)
        shifts = torch.arange(self.period, device=ctx.device) - source
        self.unit = math.gcd(*shifts.tolist())
        offsets = shifts // self.unit
        self.baby = 1 << round(math.log2(math.sqrt(len(torch.unique(offsets)))))
        self.giants = tuple(torch.unique(offsets // self.baby).tolist())
        self.rows = [
            torch.stack(
                [
                    torch.roll(
                        (offsets == g * self.baby + b).to(torch.float64),
                        -g * self.baby * self.unit,
                    )
                    for b in range(self.baby)
                ]
            )
            for g in self.giants
        ]

    def __call__(self, x: Ciphertext) -> Ciphertext:
        ctx, e = self.ctx, self.ctx.engine
        target = ctx.scale(ctx.chain.next(x.prime_ids))
        p_scale = target * ctx.rho(x.prime_ids) / x.scale
        pts = [
            ctx.plaintext(
                ("cache-permutation", self.name, g), row, x.prime_ids, p_scale
            )
            for g, row in zip(self.giants, self.rows)
        ]
        babies = ctx.rotations(
            x, [b * self.unit for b in range(self.baby)], output_domain="ntt"
        )
        values = ctx.product_groups(babies, pts).unbind_batch()
        result = e.sum_rotations(
            [
                (
                    ctx.coef(v),
                    None
                    if g == 0
                    else ctx.key(g * self.baby * self.unit % ctx.slots, v.prime_ids),
                )
                for g, v in zip(self.giants, values)
            ],
            rescale=True,
        )
        return e.reinterpret_at_scale(result, target)


class CachePacking:
    """Projection order, fixed cache units, and conversion from prefill pages."""

    def __init__(
        self, ctx: Context, spec: R.Spec, weights: R.Weights[R.Int8Weight]
    ) -> None:
        self.ctx, self.spec = ctx, spec
        self.tokens = ctx.slots // spec.hidden
        self.real_blocks = spec.head_dim // (LANES // spec.heads)
        order = (
            torch.arange(spec.hidden, device=ctx.device)
            .reshape(spec.heads, spec.head_dim)
            .T.reshape(-1)
        )
        self.query_order = order
        self.kv_order = (order // spec.head_dim) // (
            spec.heads // spec.kv_heads
        ) * spec.head_dim + order % spec.head_dim
        self.units = []
        for w in weights.layers:
            gamma = w.ln1.double()[:, None]
            bounds = [
                math.sqrt(spec.hidden)
                * torch.linalg.vector_norm(gamma * R.dense(mat), dim=0).max()
                for mat in (w.wk, w.wv)
            ]
            self.units.append(tuple(0.25 / float(bound) for bound in bounds))
        high = int(math.log2(self.tokens)) + 5
        s = torch.arange(1 << (high + 3), device=ctx.device)
        a, b = s & 7, (s >> high) & 7
        source = s ^ a ^ (b << high) ^ b ^ (a << high)
        self.permutations = [SlotPermutation(ctx, f"swap-lane-{high}", source)]
        if self.tokens == 16:
            s = torch.arange(512, device=ctx.device)
            self.permutations.append(
                SlotPermutation(ctx, "token-bit-rotation", (s >> 1) | ((s & 1) << 8))
            )

    def _exchange_pages(
        self, values: Sequence[Ciphertext], unit: float, kind: str
    ) -> list[Ciphertext]:
        ctx = self.ctx
        split = [ctx.split(z) for z in values]
        parts = [a for a, _ in split] + [b for _, b in split]
        parts = [ctx.at(x, ctx.chain[2]) for x in parts]
        block = ctx.slots // self.real_blocks
        slot = torch.arange(ctx.slots, device=ctx.device)
        target = ctx.scale(ctx.chain[1])
        p_scale = target * ctx.rho(ctx.chain[2]) / parts[0].scale
        masks = torch.stack(
            [
                (slot // block == c).to(torch.float64)
                * unit
                / 4
                * (-1 if kind == "k" and c >= len(split) else 1)
                for c in range(self.real_blocks)
            ]
        )
        pts = ctx.plaintext(
            ("local", "cache-exchange", kind), masks, ctx.chain[2], p_scale
        )
        out = []
        for page in range(self.real_blocks):
            terms = [
                ctx.ntt(ctx.rotate(x, (c - page) * block)) for c, x in enumerate(parts)
            ]
            y = ctx.product_groups(terms, [pts])
            out.append(ctx.rescale(y, target).unbind_batch()[0])
        return out

    def from_prefill(self, caches: Sequence[KVLayer]) -> KVCache:
        """Convert retained prefill ciphertexts, preserving their encryption key."""
        ctx = self.ctx
        previous = ctx.bound
        out = []
        try:
            for (keys, values), (ku, vu) in zip(caches, self.units):
                ctx.bound = {}
                k = self._exchange_pages(keys, ku, "k")
                v = self._exchange_pages(values, vu, "v")
                pages = ctx.refresh(k + v)
                for permutation in self.permutations:
                    pages = [permutation(x) for x in pages]
                pages = [ctx.move(x, ctx.chain[2]) for x in pages]
                out.append((pages[: len(k)], pages[len(k) :]))
        finally:
            ctx.bound = previous
        return KVCache(out, TOKENS)

    def encrypt(self, caches: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> KVCache:
        """Client-side packing of a clear cache for synthetic performance inputs."""
        ctx, spec = self.ctx, self.spec
        length = caches[0][0].shape[1]
        layers = []
        group = spec.heads // spec.kv_heads
        for kv, units in zip(caches, self.units):
            packed = []
            for value, unit in zip(kv, units):
                x = (
                    value.repeat_interleave(group, 0)
                    .permute(1, 2, 0)
                    .reshape(length, spec.hidden)
                    .to(device=ctx.device, dtype=torch.float64)
                )
                pages = []
                for start in range(0, length, self.tokens):
                    message = torch.zeros(
                        (spec.hidden, self.tokens),
                        dtype=torch.float64,
                        device=ctx.device,
                    )
                    rows = x[start : start + self.tokens]
                    message[:, : len(rows)] = rows.T * unit
                    pages.append(
                        ctx.engine.encrypt_message(
                            message.reshape(-1),
                            cast(PublicKey, ctx.public_key),
                            basis=ctx.chain[2],
                        )
                    )
                packed.append(pages)
            layers.append(tuple(packed))
        return KVCache(layers, length)
