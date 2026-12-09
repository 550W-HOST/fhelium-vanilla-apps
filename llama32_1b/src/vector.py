"""Interleaved replicated packing for encrypted single-token matrix products.

A vector of length ``a*d`` occupies slots ``t*(i % d) + (t/a)*(i // d)``,
where ``t = slots/d``. Linear maps expand the sparse input, accumulate weight
 diagonals with BSGS, and reduce the replication lanes. Their meaningful output
slots follow the same layout; the following elementwise operation masks the
other slots. At least one of the input and output widths equals ``d``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from fhelium.values import Ciphertext

from . import reference as R

if TYPE_CHECKING:
    from .decoder import Basis, Context, MaterialTable, Plain
import math
from functools import cached_property

import torch


@dataclass(frozen=True)
class VectorLayout:
    """Positions of the meaningful entries of an interleaved vector."""

    base: int
    width: int
    slots: int = 32768
    device: torch.device | str = "cpu"

    @property
    def stride(self) -> int:
        return self.slots // self.width

    @cached_property
    def positions(self) -> torch.Tensor:
        i = torch.arange(self.width, device=self.device)
        return (i % self.base) * (self.slots // self.base) + (
            i // self.base
        ) * self.stride

    @cached_property
    def mask(self) -> torch.Tensor:
        mask = torch.zeros(self.slots, dtype=torch.float64, device=self.device)
        mask[self.positions] = 1.0
        return mask

    def pack(self, values: torch.Tensor) -> torch.Tensor:
        result = torch.zeros(self.slots, dtype=values.dtype, device=self.device)
        result[self.positions[: len(values)]] = values.to(self.device)
        return result

    def unpack(self, slots: torch.Tensor) -> torch.Tensor:
        return slots[self.positions]


class InterleavedLinear:
    r"""Compute ``x @ W`` in one multiplicative level using replicated diagonals.

    With ``d=min(input_width, output_width)``, ``t=S/d`` and ``r=S/max(input_width, output_width)``, the ordinary map has ``d/r`` diagonals. Rectangular real maps with multiple partial output blocks pair those blocks in the real and imaginary components, halve the diagonal count, then split and combine those blocks. Both forms use the same sparse input and output layouts.
    """

    def __init__(
        self,
        ctx: Context,
        name: str,
        weight: R.Int8Weight,
        input_width: int,
        output_width: int,
        baby: int | None = None,
        *,
        input_scale: float | torch.Tensor = 1.0,
        output_scale: float | torch.Tensor = 1.0,
    ) -> None:
        self.ctx, self.name = ctx, ("local", "vector", name)
        self.weight: torch.Tensor | None = weight.values.contiguous()
        self.complex_weights = self.weight.ndim == 3
        self.input_scale = (
            torch.as_tensor(input_scale, dtype=torch.float64, device=ctx.device)
            .reshape(-1)
            .expand(self.weight.shape[0])
            .contiguous()
            .to(ctx.device)
        )
        self.output_scale = weight.scales.to(
            device=ctx.device, dtype=torch.float64
        ) * torch.as_tensor(output_scale, dtype=torch.float64, device=ctx.device)
        self.encoding: tuple[Basis, float] | None = None
        self.input_width, self.output_width = input_width, output_width
        self.base = min(input_width, output_width)
        self.t = ctx.slots // self.base
        self.r = ctx.slots // max(input_width, output_width)
        count = self.base // self.r
        per_block = max(1, self.base * self.base // ctx.slots)
        self.output_blocks = (
            count // per_block
            if not self.complex_weights and input_width != output_width
            else 1
        )
        self.diagonals_per_block = per_block if self.output_blocks > 1 else count
        self.block_pairs = self.output_blocks // 2 if self.output_blocks > 1 else 1
        self.diagonal_count = self.diagonals_per_block * self.block_pairs
        self.baby = baby or 1 << round(math.log2(math.sqrt(self.diagonal_count)))
        self.giants_per_block = math.ceil(self.diagonals_per_block / self.baby)
        self.giants = self.giants_per_block * self.block_pairs
        self.input = VectorLayout(self.base, input_width, ctx.slots, ctx.device)
        self.output = VectorLayout(self.base, output_width, ctx.slots, ctx.device)
        self.row_step = self.t if self.output_blocks > 1 else self.r
        self.step = self.t * self.row_step
        key = (
            "vector-gather",
            self.input_width,
            self.output_width,
            self.baby,
            (self.output_blocks > 1),
        )
        if key not in ctx.cache:
            slot = torch.arange(ctx.slots, dtype=torch.int32, device=ctx.device)
            row, lane = slot // self.t, slot % self.t
            baby_indices = torch.arange(
                self.baby, dtype=torch.int32, device=ctx.device
            )[:, None]
            low = (
                row + lane % self.input.stride + baby_indices * self.row_step
            ) % self.base
            high = (lane // self.input.stride) * self.base
            if self.output_blocks > 1:
                block = torch.arange(
                    2 * self.block_pairs, dtype=torch.int32, device=ctx.device
                )[:, None]
                m = (
                    slot // self.output.stride
                    - block * self.t * self.r // self.output.stride
                ) % self.output_width
                a = self.output_width // self.base
                destination = m // a + (m % a) * self.base
            else:
                destination = (
                    row
                    if self.output_width == self.base
                    else row + (lane // self.r) * self.base
                )
            ctx.cache[key] = (low, high, destination, baby_indices)
        self.gather_plan = cast(
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
            ctx.cache[key],
        )

    def dense_weight(self) -> torch.Tensor:
        weight = cast(torch.Tensor, self.weight)
        values = (
            weight.to(device=self.ctx.device, dtype=torch.float64) * self.output_scale
        )
        if self.complex_weights:
            values = values * self.input_scale[:, None, None]
            values = torch.complex(values[..., 0], values[..., 1])
        else:
            values = values * self.input_scale[:, None]
        return values

    def diagonals(self, index: int, weight: torch.Tensor | None = None) -> torch.Tensor:
        """Weight rows counter-rotated for one giant-step group."""
        weight = self.dense_weight() if weight is None else weight
        pair, giant = divmod(index, self.giants_per_block)
        s = torch.arange(self.ctx.slots, device=self.ctx.device)
        row, lane = s // self.t, s % self.t
        q = (giant * self.baby + torch.arange(self.baby, device=self.ctx.device))[
            :, None
        ]
        source = (row + lane % self.input.stride + q * self.row_step) % self.base + (
            lane // self.input.stride
        ) * self.base

        def gather(destination: torch.Tensor) -> torch.Tensor:
            valid = (
                (source < weight.shape[0])
                & (destination[None, :] < weight.shape[1])
                & (q < self.diagonals_per_block)
            )
            values = weight[
                source.clamp_max(weight.shape[0] - 1),
                destination.clamp_max(weight.shape[1] - 1)[None, :],
            ]
            return values * valid

        if self.output_blocks > 1:
            destinations = []
            for block in (2 * pair, 2 * pair + 1):
                m = (
                    s // self.output.stride
                    - block * self.t * self.r // self.output.stride
                ) % self.output_width
                a = self.output_width // self.base
                destinations.append(m // a + (m % a) * self.base)
            values = (gather(destinations[0]) + 1j * gather(destinations[1])) / 2
        else:
            destination = (
                row
                if self.output_width == self.base
                else row + (lane // self.r) * self.base
            )
            values = gather(destination)
        return torch.roll(values, giant * self.baby * self.step, dims=-1)

    def encode(self, weight: torch.Tensor) -> list[Plain]:
        basis, p_scale = cast("tuple[Basis, float]", self.encoding)
        ctx = self.ctx
        low, high, destination, baby = self.gather_plan
        output = []
        for index in range(self.giants):
            pair, giant = divmod(index, self.giants_per_block)
            q = giant * self.baby + baby
            source = (low + giant * self.baby * self.row_step) % self.base + high

            def gather(dest: torch.Tensor) -> torch.Tensor:
                valid = (
                    (source < weight.shape[0])
                    & (dest[None, :] < weight.shape[1])
                    & (q < self.diagonals_per_block)
                )
                rows = source.clamp_max(weight.shape[0] - 1)
                columns = dest.clamp_max(weight.shape[1] - 1)[None, :]
                values = weight[rows, columns].double() * self.output_scale[columns]
                if self.complex_weights:
                    values = values * self.input_scale[rows][..., None]
                    values = torch.complex(values[..., 0], values[..., 1])
                else:
                    values = values * self.input_scale[rows]
                return values * valid

            if self.output_blocks > 1:
                values = (
                    torch.complex(
                        gather(destination[2 * pair]), gather(destination[2 * pair + 1])
                    )
                    / 2
                )
            else:
                values = gather(destination)
            values = torch.roll(values, giant * self.baby * self.step, dims=-1)
            output.append(
                ctx.engine.prepare_compressed_plaintext(
                    values, basis=basis, scale=p_scale
                )
            )
        return output

    def __call__(
        self, materials: MaterialTable, x: Ciphertext, scale: float | None = None
    ) -> Ciphertext:
        """Apply the linear map with one rescale and the requested output scale.

        Plaintexts use output_scale * rescale_divisor / input_scale; the output basis follows the input basis independently of that scale.
        """
        ctx, e = self.ctx, self.ctx.engine
        if self.name not in materials:
            target = ctx.scale(ctx.chain.next(x.prime_ids)) if scale is None else scale
            self.encoding = (x.prime_ids, target * ctx.rho(x.prime_ids) / x.scale)
            weight = cast(torch.Tensor, self.weight)
            materials[self.name] = self.encode(weight.to(ctx.device))
        x = ctx.lane_sum(
            x,
            [(1 - self.t) * (1 << j) for j in range(int(math.log2(self.input.stride)))],
        )
        babies = ctx.rotations(
            x, [-b * self.step for b in range(self.baby)], output_domain="ntt"
        )
        matrices = cast("list[Plain]", materials[self.name])
        values = ctx.product_groups(babies, matrices).unbind_batch()
        partials = []
        for pair in range(self.block_pairs):
            start = pair * self.giants_per_block
            result = e.sum_rotations(
                [
                    (
                        ctx.coef(v),
                        None
                        if g == 0
                        else ctx.key(
                            -g * self.baby * self.step % ctx.slots, v.prime_ids
                        ),
                    )
                    for g, v in enumerate(values[start : start + self.giants_per_block])
                ],
                rescale=True,
            )
            result = e.reinterpret_at_scale(
                result, ctx.scale(result.prime_ids) if scale is None else scale
            )
            partials.extend(ctx.split(result) if self.output_blocks > 1 else [result])
        result = partials[-1]
        for partial in reversed(partials[:-1]):
            result = e.add(partial, ctx.rotate(result, -self.t * self.r))
        return ctx.lane_sum(
            result, [-(1 << j) for j in range(int(math.log2(self.output.stride)))]
        )

    def plaintext(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate the slot algorithm on clear vectors for layout verification."""
        expanded = self.input.pack(x)
        for j in range(int(math.log2(self.input.stride))):
            expanded = expanded + torch.roll(expanded, (1 - self.t) * (1 << j))
        weight = self.dense_weight()
        blocks = torch.zeros(
            (self.block_pairs, self.ctx.slots),
            dtype=torch.complex128,
            device=self.ctx.device,
        )
        for index in range(self.giants):
            pair, giant = divmod(index, self.giants_per_block)
            group = self.diagonals(index, weight)
            value = expanded * group[0]
            for b in range(1, self.baby):
                value = value + torch.roll(expanded, -b * self.step) * group[b]
            blocks[pair] += torch.roll(value, -giant * self.baby * self.step)
        partials = (
            [part for z in blocks for part in (2 * z.real, 2 * z.imag)]
            if self.output_blocks > 1
            else list(blocks)
        )
        result = partials[-1]
        for partial in reversed(partials[:-1]):
            result = partial + torch.roll(result, -self.t * self.r)
        for j in range(int(math.log2(self.output.stride))):
            result += torch.roll(result, -(1 << j))
        return self.output.unpack(result)[: weight.shape[1]]
