"""Host storage and CUDA prefetch for linear weights and encoded plaintexts."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, cast

from . import reference as R

if TYPE_CHECKING:
    from .decoder import Context, Head, Linear, Materials, Plain
    from .vector import InterleavedLinear

import torch

type LinearMap = Linear | Head | InterleavedLinear
type PrefillMap = Linear | Head


def storage_bytes(
    ctx: Context, spec: R.Spec, layers: int, wide: bool
) -> tuple[int, int]:
    """Count int32 NTT payloads for the prefill and decode linear layouts."""
    h, f, slots = spec.hidden, spec.ffn, ctx.slots

    def rows(level: int) -> int:
        return len(ctx.chain[level])

    prefill = (
        sum(
            (ni // 256) * (no // 512) * 511 * rows(level) * 512 * 4
            for ni, no, level in [(h, 3 * h, 4), (h, h, 1), (h, 2 * f, 3), (f, h, 1)]
        )
        * layers
    )
    pairs = math.ceil(spec.vocab / (2 * slots))
    prefill += pairs * h * rows(1) * ctx.ring * 4
    padded = 1 << (f - 1).bit_length()
    decode = 0
    for ni, no, level, paired in [
        (h, h, 4, False),
        (h, spec.kv_heads * spec.head_dim, 4, False),
        (h, h, 2, False),
        (h, padded, 3 if wide else 4, False),
        (padded, h, 2, True),
    ]:
        count = min(ni, no) // (slots // max(ni, no))
        decode += count // (2 if paired else 1) * rows(level) * ctx.ring * 4
    decode = decode * layers + pairs * h * rows(4) * ctx.ring * 4
    return prefill, decode


class PlaintextStream:
    """Retain encoded maps on the host and alternate two fixed CUDA buffers."""

    def __init__(self, ctx: Context, capacity: int, staging_capacity: int) -> None:
        self.ctx, self.capacity = ctx, capacity
        self.transfer_stream = torch.cuda.Stream(device=ctx.device)
        self.buffers = [
            torch.empty(staging_capacity // 4, dtype=torch.int32, device=ctx.device)
            for _ in range(2)
        ]
        self.ready = [torch.cuda.Event() for _ in range(2)]
        self.done: list[torch.cuda.Event | None] = [None, None]
        self.frames: list[tuple[LinearMap, ...]] = [(), ()]
        self.resident: dict[LinearMap, tuple[int, Plain]] = {}
        self.arena: torch.Tensor | None = None
        self.offset = 0
        self.records: dict[LinearMap, tuple[Plain, list[tuple[int, ...]]]] = {}

    def record(self, linear: LinearMap, values: Sequence[Plain]) -> None:
        """Copy a map's encoded rows into its host slice without re-encoding."""
        if self.arena is None:
            shape = torch.empty(self.capacity // 4, dtype=torch.int32, device="meta")
            self.arena = cast(torch.Tensor, torch.ops.fhelium.empty_pinned_like(shape))
        payloads = [cast(torch.Tensor, value.data) for value in values]
        shapes = [tuple(payload.shape) for payload in payloads]
        count = sum(math.prod(shape[:-2]) for shape in shapes)
        limbs, width = shapes[0][-2:]
        size = count * limbs * width
        end = self.offset + size
        data = self.arena[self.offset : end].reshape(count, limbs, width)
        start = 0
        for payload, shape in zip(payloads, shapes):
            rows = math.prod(shape[:-2])
            data[start : start + rows].copy_(payload.reshape(rows, limbs, width))
            start += rows
        self.records[linear] = replace(values[0], data=data), shapes
        self.offset = end
        linear.weight = None

    def transfer(self, linears: Sequence[LinearMap], slot: int = 0) -> None:
        """Copy a layer into a buffer after its previous compute readers finish."""
        linears = tuple(linear for linear in linears if linear in self.records)
        if not linears or self.frames[slot] == linears:
            return
        done = self.done[slot]
        if done is not None:
            self.transfer_stream.wait_event(done)
        for linear in self.frames[slot]:
            self.resident.pop(linear)
        offset = 0
        for linear in linears:
            value, _ = self.records[linear]
            source = cast(torch.Tensor, value.data)
            end = offset + source.numel()
            data = self.buffers[slot][offset:end].reshape(source.shape)
            data.copy_(source, non_blocking=True)
            self.resident[linear] = slot, replace(value, data=data)
            offset = end
        self.frames[slot] = linears
        self.ready[slot].record(self.transfer_stream)

    def prefetch(self, linears: Sequence[LinearMap], slot: int = 0) -> None:
        with torch.cuda.stream(self.transfer_stream):
            self.transfer(linears, slot)

    def unpack(self, linear: LinearMap, value: Plain) -> list[Plain]:
        rows, start = [], 0
        data = cast(torch.Tensor, value.data)
        for shape in self.records[linear][1]:
            count = math.prod(shape[:-2])
            rows.append(
                replace(
                    value,
                    data=data[start : start + count].reshape(shape),
                )
            )
            start += count
        return rows

    @contextmanager
    def bind(
        self, linears: Sequence[LinearMap], materials: Materials
    ) -> Iterator[None]:
        """Bind buffer views for one stage and mark completion on the compute stream."""
        existing = [linear for linear in linears if linear in self.records]
        occupied = {
            self.resident[linear][0] for linear in existing if linear in self.resident
        }
        for linear in existing:
            if linear not in self.resident:
                slot = next(index for index in range(2) if index not in occupied)
                self.prefetch((linear,), slot)
                occupied.add(slot)
        stream = torch.cuda.current_stream(self.ctx.device)
        for slot in occupied:
            stream.wait_event(self.ready[slot])
        for linear in existing:
            materials.values[linear.name] = self.unpack(
                linear, self.resident[linear][1]
            )
        try:
            yield
            for linear in linears:
                if linear not in self.records:
                    self.record(
                        linear, cast("list[Plain]", materials.values[linear.name])
                    )
        finally:
            for linear in linears:
                materials.values.pop(linear.name, None)
            for slot in occupied:
                done = self.done[slot]
                if done is None:
                    done = torch.cuda.Event()
                    self.done[slot] = done
                done.record(stream)


class WeightStream:
    """Prefetch int8 weights and encode each stage on its compute stream."""

    def __init__(self, ctx: Context, linears: Sequence[PrefillMap]) -> None:
        self.ctx = ctx
        self.transfer_stream = torch.cuda.Stream(device=ctx.device)
        self.frames: list[dict[PrefillMap, torch.Tensor]] = [{}, {}]
        self.ready = [torch.cuda.Event() for _ in range(2)]
        self.resident: dict[PrefillMap, int] = {}
        self.weight_bytes = 0
        for linear in linears:
            weight = cast(torch.Tensor, linear.weight)
            linear.weight = weight.pin_memory()
            self.weight_bytes += linear.weight.numel() * linear.weight.element_size()

    def transfer(self, linears: Sequence[PrefillMap], slot: int = 0) -> None:
        """Copy one int8 frame and record when its transfer finishes."""
        for linear in self.frames[slot]:
            self.resident.pop(linear)
        frame: dict[PrefillMap, torch.Tensor] = {}
        for linear in linears:
            weight = cast(torch.Tensor, linear.weight)
            frame[linear] = weight.to(self.ctx.device, non_blocking=True)
        self.frames[slot] = frame
        for linear in linears:
            self.resident[linear] = slot
        self.ready[slot].record(self.transfer_stream)

    def prefetch(self, linears: Sequence[PrefillMap], slot: int = 0) -> None:
        linears = tuple(linears)
        if tuple(self.frames[slot]) == linears:
            return
        with torch.cuda.stream(self.transfer_stream):
            self.transfer(linears, slot)

    @contextmanager
    def bind(
        self, linears: Sequence[PrefillMap], materials: Materials
    ) -> Iterator[None]:
        """Encode the current stage after its weight transfer completes."""
        if any(linear not in self.resident for linear in linears):
            self.prefetch(linears)
        stream = torch.cuda.current_stream(self.ctx.device)
        for slot in {self.resident[linear] for linear in linears}:
            stream.wait_event(self.ready[slot])
        for linear in linears:
            weight = self.frames[self.resident[linear]][linear]
            weight.record_stream(stream)
            if linear.encoding is None:
                linear.pending_weight = weight
            else:
                materials.values[linear.name] = linear.encode(weight)
        try:
            yield
        finally:
            for linear in linears:
                linear.pending_weight = None
                materials.values.pop(linear.name, None)
