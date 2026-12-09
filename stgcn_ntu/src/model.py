r"""Encrypted original ST-GCN with compact channel planes.

Each ciphertext packs 2, 4 or 8 channels at 300, 150 or 75 frames. Channel planes contain 25 joints per person and use pi_b to place the remaining stride bits above contiguous frame blocks. Temporal convolution combines stride compaction and channel reassignment in its plaintext masks, consuming one rescale level. Integer matrix products mix ciphertext groups independently for each source and destination channel lane. Per-channel normalization ranges are folded into graph, temporal, residual and classifier weights.

Linear layers map level one to level zero. Bootstrap restores nineteen application levels. The three sign stages consume seventeen levels and the positive-part product consumes one, returning the result to level one. The network has 704 activation ciphertexts and performs 704 bootstraps.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Sequence
from pathlib import Path
from typing import Literal, TypedDict, cast

import torch
from fhelium import bootstrap
from fhelium import compile as fc
from fhelium.algorithms import polynomial as P
from fhelium.config import CkksParameters
from fhelium.eager import Engine
from fhelium.values import (
    Ciphertext,
    CompressedPlaintext,
    Plaintext,
    PolynomialDomain,
    RotationKey,
)

from . import reference as R
from .parameters import build_parameters

type PreparedMessage = Plaintext | CompressedPlaintext
type QuantizedWeights = tuple[torch.Tensor, int, int]
type IntegerMatrix = tuple[torch.Tensor, float, int]
type MaskKey = tuple[int, ...]
type GatherTerms = list[tuple[int, MaskKey]]
type PreparedTerm = tuple[IntegerMatrix, tuple[int, ...], tuple[PreparedMessage, ...]]


class LinearMaterial(TypedDict):
    keys: tuple[RotationKey, ...]
    zero: int | None
    groups: tuple[tuple[PreparedTerm, ...], ...]
    product_scale: float
    bias: PreparedMessage | None


# Joint v (0-based NTU index) -> position in its 25-slot block; every skeleton edge has |p(i)-p(j)| in {1, 2}.
PLACEMENT = (
    16,
    14,
    13,
    15,
    11,
    9,
    7,
    5,
    10,
    8,
    6,
    4,
    17,
    19,
    21,
    23,
    18,
    20,
    22,
    24,
    12,
    1,
    3,
    0,
    2,
)
OFFSETS = (0, 1, -1, 2, -2)
TAPS = tuple(range(-(R.KERNEL // 2), R.KERNEL // 2 + 1))
# Integer weight scale 2^b and mask scale share the linear map's rescale divisor.
# Dense masks have encoding error about sqrt(N/12)/scale per slot, so their weights use fewer bits.
DENSE_MASK_WEIGHT_BITS = 17
COMPONENTS = (
    "ctx.gcn",
    "ctx.activation",
    "ctx.tcn",
    "ctx.gathers",
    "ctx.mix",
    "ctx.refresh_program",
    "ctx.relu_program",
    "head",
)


def weight_scale(peak: float, bits: int = 22) -> int:
    """Binary scale exponent for integer weights with magnitude below ``2**bits``."""
    return bits - 1 - math.floor(math.log2(peak)) if peak > 0 else 0


BASE_FRAMES = R.FRAMES // math.prod(R.STRIDES)


def pi_b(f: torch.Tensor, b: int) -> torch.Tensor:
    """Place the lowest b frame-index bits above the contiguous frame blocks."""
    reverse = torch.zeros_like(f)
    for bit in range(b):
        reverse |= ((f >> bit) & 1) << (b - 1 - bit)
    return (f >> b) + BASE_FRAMES * reverse


class Layout:
    """Channel planes within one ciphertext, with 25 joints per person."""

    def __init__(
        self, channels: int, frames: int, *, device: torch.device | str
    ) -> None:
        self.device = device
        self.channels, self.frames = channels, frames
        self.plane = 1 << (frames * R.PERSONS * R.JOINTS - 1).bit_length()
        self.lanes = 32768 // self.plane
        self.groups = (channels + self.lanes - 1) // self.lanes
        self.bits = (frames // BASE_FRAMES).bit_length() - 1
        self.positions = (
            50 * pi_b(torch.arange(frames, device=device), self.bits)[:, None, None]
            + 25 * torch.arange(2, device=device)[None, :, None]
            + torch.tensor(PLACEMENT, device=device)[None, None, :]
        )

    def pack(self, values: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((self.groups, 32768), dtype=values.dtype, device=self.device)
        for c in range(self.channels):
            group, lane = divmod(c, self.lanes)
            out[group, lane * self.plane + self.positions] = values[c].permute(0, 2, 1)
        return out

    def bias(self, values: torch.Tensor) -> torch.Tensor:
        return self.pack(
            values[:, None, :, None].expand(self.channels, self.frames, 25, 2)
        )


class Context:
    """Engine, keys, plaintext cache and the CKKS helpers shared by the layers."""

    activation_scale: float
    prepared_bootstrap: bootstrap.PreparedBootstrap

    def __init__(
        self,
        device: torch.device | str,
        parameters: CkksParameters | None = None,
        bootstrap_input_scale: float | None = None,
        execution: Literal["eager", "compile", "graph"] = "graph",
    ) -> None:
        self.device = torch.device(device)
        self.engine = Engine(
            parameters=parameters if parameters is not None else build_parameters(),
            allow_automatic_key_generation=False,
        )
        e = self.engine
        self.chain = e.parameters.chain
        self.slots = e.num_slots
        self.linear_basis = self.chain[1]
        self.refresh_basis = self.chain[0]
        self.plan = bootstrap.plan(
            e,
            "3/38",
            intermediate_weight=48,
            message_domain="real",
            slots=self.slots,
            input_scale=bootstrap_input_scale,
        )
        self.blocked = P.BlockedChebyshevPlan()
        self.generating = False
        for program in (
            self.refresh_program,
            self.relu_program,
            self.gcn,
            self.tcn,
            self.head_program,
        ):
            program.graph = execution == "graph"
            program.on_miss = "compile"
        self.relu = Relu(self, R.sign_stages())
        self.secret_key = e.create_secret_key(device=self.device)
        self.public_key = e.create_public_key(self.secret_key)
        self.rotation_keys: dict[tuple[int, tuple[int, ...]], RotationKey] = {}
        self.cache: dict[Hashable, PreparedMessage | QuantizedWeights] = {}

    def scale(self, basis: tuple[int, ...]) -> float:
        return self.chain.scale(basis)

    def rho(self, basis: tuple[int, ...]) -> float:
        return float(self.engine.parameters.rescale_divisor(basis))

    # keys -------------------------------------------------------------------------
    def create_keys(self, plan: dict[tuple[int, ...], set[int]]) -> None:
        """Prepare rotations on their source bases and the polynomial relinearization inventory."""
        e, sk = self.engine, self.secret_key
        bootstrap.create_evaluation_keys(e, self.plan, sk, into=e.keys)
        for basis, steps in plan.items():
            for step in steps:
                key = e.create_rotation_key(
                    step, sk, source_basis=basis, device=self.device
                )
                e.keys.add(key)
                self.rotation_keys[(step % self.slots, basis)] = key
        for level in range(self.chain.level(self.plan.output_basis), 0, -1):
            basis = self.chain[level]
            key = e.create_relinearization_key(
                sk, source_basis=basis, device=self.device
            )
            e.keys.add(key)
        like = e.encrypt_message(
            torch.zeros(self.slots, device=self.device, dtype=torch.float64),
            self.public_key,
            basis=self.refresh_basis,
            scale=self.plan.input_scale,
        )
        self.prepared_bootstrap = bootstrap.prepare(e, self.plan, like)
        self.generating = True
        refreshed = self.prepared_bootstrap(self.coef(like))
        self.activation_scale = self.relu(refreshed).scale
        self.generating = False

    def gather_keys(
        self, offsets: Sequence[int], basis: tuple[int, ...]
    ) -> tuple[RotationKey, ...]:
        return tuple(self.rotation_keys[(-d % self.slots, basis)] for d in offsets if d)

    def gathers(
        self, x: Ciphertext, keys: Sequence[RotationKey], zero: int | None
    ) -> list[Ciphertext]:
        """Hoisted gathers with the unrotated input inserted at ``zero``."""
        values = self.engine.rotate_many_with_keys(x, keys, output_domain="ntt")
        if zero is not None:
            values.insert(zero, self.ntt(x))
        return values

    # plaintexts --------------------------------------------------------------------
    def plaintext(
        self,
        key: Hashable,
        message: torch.Tensor,
        basis: tuple[int, ...],
        scale: float,
        domain: PolynomialDomain = "ntt",
    ) -> PreparedMessage:
        """Cached prepared plaintext; messages shorter than the slot count are periodic (compressed)."""
        entry = cast(
            PreparedMessage | None, self.cache.get((key, basis, scale, domain))
        )
        if entry is None:
            e = self.engine
            tensor = message.contiguous()
            if tensor.shape[-1] == self.slots:
                encoded = e.encode(tensor, basis=basis, scale=scale, device=self.device)
                entry = (
                    e.prepare_plaintext_for_multiplication(encoded)
                    if domain == "ntt"
                    else e.prepare_plaintext_for_addition(
                        encoded, polynomial_domain=domain
                    )
                )
            else:
                entry = e.prepare_compressed_plaintext(
                    tensor,
                    basis=basis,
                    scale=scale,
                    polynomial_domain=domain,
                    device=self.device,
                )
            self.cache[(key, basis, scale, domain)] = entry
        return entry

    def matrix(
        self, key: Hashable, weights: torch.Tensor, b: int | None = None
    ) -> QuantizedWeights:
        """Prepare integer weights once; they remain ordinary Tensor arguments."""
        entry = cast(QuantizedWeights | None, self.cache.get(("matrix", key)))
        if entry is None:
            b = weight_scale(float(weights.abs().max())) if b is None else b
            integers = (weights * 2.0**b).round().to(torch.int64)
            entry = (
                integers,
                b,
                int(integers.abs().max()).bit_length(),
            )
            self.cache[("matrix", key)] = entry
        return entry

    def ntt(self, x: Ciphertext) -> Ciphertext:
        return (
            x
            if x.polynomial_domain == "ntt"
            else self.engine.coefficient_domain_to_ntt_domain(x)
        )

    def at(self, x: Ciphertext, basis: tuple[int, ...]) -> Ciphertext:
        return x if x.prime_ids == basis else self.engine.mod_switch(x, basis)

    def mix(self, x: Ciphertext, matrix: IntegerMatrix) -> Ciphertext:
        weights, scale, bits = matrix
        return self.engine.sum_integer_scalar_products(
            x, weights, weight_scale=scale, weight_bits=bits
        )

    def coef(self, x: Ciphertext) -> Ciphertext:
        return (
            x
            if x.polynomial_domain == "coefficient"
            else self.engine.ntt_domain_to_coefficient_domain(x)
        )

    def multiply(self, a: Ciphertext, b: Ciphertext) -> Ciphertext:
        level = min(self.chain.level(a.prime_ids), self.chain.level(b.prime_ids))
        basis = self.chain[level]
        return self.engine.relinearize(
            self.engine.multiply(
                self.ntt(self.at(a, basis)), self.ntt(self.at(b, basis))
            ),
            rescale=True,
        )

    @fc.compile
    def refresh_program(self, x: Ciphertext) -> Ciphertext:
        return self.prepared_bootstrap(self.coef(x))

    @fc.compile
    def relu_program(self, x: Ciphertext) -> Ciphertext:
        return self.relu(x)

    def activation(self, x: Ciphertext) -> Ciphertext:
        # Each channel is independent. Reuse a scalar specialization and release
        # its bootstrap temporaries before moving to the next channel.
        return Ciphertext.stack_batch(
            [
                self.relu_program(self.refresh_program(x.select_batch(i)))
                for i in range(x.batch_shape[0])
            ]
        )

    def linear(self, x: Ciphertext, material: LinearMaterial) -> Ciphertext:
        """Apply lane-specific integer matrices to masked gathers, without rescaling."""
        e = self.engine
        rotated = self.gathers(x, material["keys"], material["zero"])
        lanes = []
        for groups in material["groups"]:
            terms = []
            for matrix, indices, masks in groups:
                gathered = e.sum_plaintext_products(
                    [rotated[j] for j in indices], masks
                )
                terms.append(self.mix(gathered, matrix))
            lanes.append(e.sum_ciphertexts(terms))
        return e.reinterpret_at_scale(
            e.sum_ciphertexts(lanes), material["product_scale"]
        )

    @fc.compile
    def gcn(self, x: Ciphertext, material: LinearMaterial) -> Ciphertext:
        r"""$Z=\sum_k W_k(XA_k)+b$, with edge importance, folded BN and channel ranges; one rescale to the next chain basis."""
        e = self.engine
        return e.add_plaintext(
            e.rescale(self.linear(x, material)), cast(PreparedMessage, material["bias"])
        )

    @fc.compile
    def tcn(
        self,
        h: Ciphertext,
        x: Ciphertext,
        material: LinearMaterial,
        residual: LinearMaterial | None,
    ) -> Ciphertext:
        r"""Nine temporal taps plus the residual, with channel packing folded into the linear map; one rescale to the next chain basis."""
        e = self.engine
        out = self.linear(h, material)
        if residual is not None:
            out = e.add(out, self.linear(x, residual))
        return e.add_plaintext(e.rescale(out), cast(PreparedMessage, material["bias"]))

    @fc.compile
    def head_program(
        self,
        x: Ciphertext,
        matrices: tuple[IntegerMatrix, ...],
        selector: PreparedMessage,
        bias: PreparedMessage,
        pool_keys: tuple[RotationKey, ...],
        lane_keys: tuple[RotationKey | None, ...],
        pack_keys: tuple[RotationKey, ...],
    ) -> Ciphertext:
        """Pool, classify, and pack the 60 class logits into slots 0 through 59."""
        e = self.engine
        x = self.coef(x)
        for key in pool_keys:
            x = e.add(x, e.rotate_with_key(x, key))
        terms = []
        for matrix, key in zip(matrices, lane_keys):
            aligned = x if key is None else e.rotate_with_key(x, key)
            terms.append(self.mix(aligned, matrix))
        classified = e.sum_ciphertexts(terms)
        selected = self.coef(
            e.rescale(e.multiply_plaintext(self.ntt(classified), selector))
        )
        packed = [selected.select_batch(i) for i in range(R.CLASSES)]
        for key in pack_keys:
            packed = [
                e.add(packed[i], e.rotate_with_key(packed[i + 1], key))
                if i + 1 < len(packed)
                else packed[i]
                for i in range(0, len(packed), 2)
            ]
        return e.add_plaintext(packed[0], bias)


class Linear:
    """A channel map whose spatial masks and lane moves share one rescale."""

    material: LinearMaterial

    def __init__(
        self,
        ctx: Context,
        name: str,
        source: Layout,
        target: Layout,
        weights: Sequence[torch.Tensor],
        terms: Callable[[int, int, int], GatherTerms],
        masks: dict[MaskKey, torch.Tensor],
        bias: torch.Tensor | None = None,
    ) -> None:
        self.ctx, self.name = ctx, name
        self.source, self.target = source, target
        self.masks, self.bias = masks, bias
        self.exponent = weight_scale(
            max(float(w.abs().max()) for w in weights), DENSE_MASK_WEIGHT_BITS
        )
        self.raw_groups: list[list[tuple[torch.Tensor, GatherTerms]]] = [
            [] for _ in range(target.lanes)
        ]
        offsets = set()
        padded = [
            torch.nn.functional.pad(
                w,
                (
                    0,
                    source.groups * source.lanes - source.channels,
                    0,
                    target.groups * target.lanes - target.channels,
                ),
            )
            for w in weights
        ]
        for a in range(target.lanes):
            for i in range(source.lanes):
                for t, weight in enumerate(padded):
                    matrix = weight[a :: target.lanes, i :: source.lanes]
                    if not matrix.any():
                        continue
                    row = terms(t, a, i)
                    offsets.update(shift % ctx.slots for shift, key in row)
                    self.raw_groups[a].append((matrix, row))
        self.offsets = sorted(offsets)

    def prepare(self, input_scale: float) -> None:
        ctx = self.ctx
        product_scale = ctx.plan.input_scale * ctx.rho(ctx.linear_basis)
        scale = product_scale / (input_scale * 2.0**self.exponent)
        index = {offset: j for j, offset in enumerate(self.offsets)}
        plaintexts = {
            key: ctx.plaintext((self.name, key), value, ctx.linear_basis, scale)
            for key, value in self.masks.items()
        }
        groups = []
        for a, lane in enumerate(self.raw_groups):
            prepared = []
            for j, (weights, row) in enumerate(lane):
                matrix, exponent, bits = ctx.matrix(
                    (self.name, a, j), weights, self.exponent
                )
                prepared.append(
                    (
                        (matrix, 2.0**exponent, bits),
                        tuple(index[shift % ctx.slots] for shift, key in row),
                        tuple(plaintexts[key] for shift, key in row),
                    )
                )
            groups.append(tuple(prepared))
        self.material = {
            "keys": ctx.gather_keys(self.offsets, ctx.linear_basis),
            "zero": self.offsets.index(0) if 0 in self.offsets else None,
            "groups": tuple(groups),
            "product_scale": product_scale,
            "bias": None
            if self.bias is None
            else ctx.plaintext(
                (self.name, "bias"),
                self.target.bias(self.bias),
                ctx.refresh_basis,
                ctx.plan.input_scale,
            ),
        }


def temporal_map(
    ctx: Context,
    name: str,
    source: Layout,
    target: Layout,
    weights: Sequence[torch.Tensor],
    stride: int,
    taps: Sequence[int],
    bias: torch.Tensor | None = None,
) -> Linear:
    masks: dict[MaskKey, torch.Tensor] = {}
    frame = torch.arange(target.frames, device=ctx.device)

    def terms(t: int, a: int, i: int) -> GatherTerms:
        src = stride * frame + taps[t]
        valid = (src >= 0) & (src < source.frames)
        dst = frame[valid]
        delta = 50 * (pi_b(src[valid], source.bits) - pi_b(dst, target.bits))
        row = []
        for d in torch.unique(delta).tolist():
            key = (t, a, int(d))
            if key not in masks:
                mask = torch.zeros(ctx.slots, dtype=torch.float64, device=ctx.device)
                mask[a * target.plane + target.positions[dst[delta == d]]] = 1.0
                masks[key] = mask
            row.append((i * source.plane - a * target.plane + int(d), key))
        return row

    return Linear(ctx, name, source, target, weights, terms, masks, bias)


class Block:
    """An original ST-GCN block with per-channel range normalization."""

    def __init__(
        self,
        ctx: Context,
        weights: R.Block,
        index: int,
        source: Layout,
        r_in: torch.Tensor,
        r1: torch.Tensor,
        r2: torch.Tensor,
        data_bn: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        self.ctx, self.w, self.index = ctx, weights, index
        self.cin, self.cout = weights.channels
        self.source = source
        self.hidden = Layout(self.cout, source.frames, device=ctx.device)
        self.target = Layout(
            self.cout, source.frames // weights.stride, device=ctx.device
        )
        self.r_in, self.r1, self.r2 = r_in, r1, r2
        w = weights
        s0, t0 = w.bn0
        adjacency = w.adjacency
        graph_weights = [
            s0[:, None] * w.gcn_w[k] * r_in[None, :] / r1[:, None] for k in range(3)
        ]
        bias = (
            s0[:, None] * torch.einsum("kc,kw->cw", w.gcn_b, adjacency.sum(dim=1))
            + t0[:, None]
        )
        if data_bn is not None:
            ds, db = data_bn
            shifted = torch.einsum("kvw,vc->kcw", adjacency, db)
            bias += s0[:, None] * torch.einsum("koc,kcw->ow", w.gcn_w, shifted)
        masks: dict[MaskKey, torch.Tensor] = {}
        placement = torch.tensor(PLACEMENT, device=ctx.device)
        inverse = torch.empty_like(placement)
        inverse[placement] = torch.arange(25, device=ctx.device)
        joint_pairs = {}
        for d in OFFSETS:
            position = placement + d
            valid = (position >= 0) & (position < 25)
            joint_pairs[d] = (
                inverse[position[valid]],
                torch.arange(25, device=ctx.device)[valid],
            )

        def graph_terms(k: int, a: int, i: int) -> GatherTerms:
            row = []
            for d in OFFSETS:
                src, dst = joint_pairs[d]
                if data_bn is None:
                    values = torch.zeros(25, dtype=torch.float64, device=ctx.device)
                    values[dst] = adjacency[k, src, dst]
                else:
                    ds = data_bn[0]
                    values = torch.zeros(
                        (source.groups, 25), dtype=torch.float64, device=ctx.device
                    )
                    groups = torch.arange(source.groups, device=ctx.device)
                    channels = groups * source.lanes + i
                    valid = channels < source.channels
                    values[groups[valid, None], dst[None, :]] = (
                        adjacency[k, src, dst][None, :]
                        * ds[src[None, :], channels[valid, None]]
                    )
                if not values.any():
                    continue
                key = (k, a, i if data_bn is not None else 0, d)
                if key not in masks:
                    positions = a * self.hidden.plane + self.hidden.positions
                    if data_bn is None:
                        mask = torch.zeros(
                            ctx.slots, dtype=torch.float64, device=ctx.device
                        )
                        mask[positions] = values[None, None, :]
                    else:
                        mask = torch.zeros(
                            (source.groups, ctx.slots),
                            dtype=torch.float64,
                            device=ctx.device,
                        )
                        mask[:, positions] = values[:, None, None, :]
                    masks[key] = mask
                row.append((i * source.plane - a * self.hidden.plane + d, key))
            return row

        self.spatial = Linear(
            ctx,
            f"block{index}.graph",
            source,
            self.hidden,
            graph_weights,
            graph_terms,
            masks,
            bias / r1[:, None],
        )
        s1, t1 = w.bn1
        temporal_weights = [
            s1[:, None] * w.tcn_w[:, :, t] * r1[None, :] / r2[:, None]
            for t in range(R.KERNEL)
        ]
        bias = (s1 * w.tcn_b + t1) / r2
        self.residual: Linear | None = None
        if w.residual != "none":
            if w.residual == "identity":
                residual_weights = torch.diag(r_in / r2)
            else:
                rs, rt = cast(tuple[torch.Tensor, torch.Tensor], w.res_bn)
                residual_weights = (
                    rs[:, None]
                    * cast(torch.Tensor, w.res_w)
                    * r_in[None, :]
                    / r2[:, None]
                )
                bias += (rs * cast(torch.Tensor, w.res_b) + rt) / r2
            self.residual = temporal_map(
                ctx,
                f"block{index}.residual",
                source,
                self.target,
                [residual_weights],
                w.stride,
                (0,),
            )
        self.temporal = temporal_map(
            ctx,
            f"block{index}.temporal",
            self.hidden,
            self.target,
            temporal_weights,
            w.stride,
            TAPS,
            bias[:, None].expand(-1, R.JOINTS),
        )

    def maps(self) -> list[Linear]:
        return [self.spatial, self.temporal] + (
            [] if self.residual is None else [self.residual]
        )

    def prepare(self, input_scale: float) -> None:
        self.spatial.prepare(input_scale)
        self.temporal.prepare(self.ctx.activation_scale)
        if self.residual is not None:
            self.residual.prepare(input_scale)

    def forward(self, x: Ciphertext) -> Ciphertext:
        h = self.ctx.activation(self.ctx.gcn(x, self.spatial.material))
        y = self.ctx.tcn(
            h,
            x,
            self.temporal.material,
            None if self.residual is None else self.residual.material,
        )
        return self.ctx.activation(y)


class Stgcn:
    """Ten-block ST-GCN with 2/4/8 feature channels per ciphertext."""

    head_weights: tuple[IntegerMatrix, ...]
    head_selector: PreparedMessage
    pack_keys: tuple[RotationKey, ...]
    head_bias: PreparedMessage
    pool_keys: tuple[RotationKey, ...]
    lane_keys: tuple[RotationKey | None, ...]
    pool_steps: tuple[int, ...]
    lane_steps: tuple[int, ...]

    def __init__(
        self,
        *,
        device: torch.device | str = "cuda:0",
        ranges: Path | None = None,
        parameters: CkksParameters | None = None,
        bootstrap_input_scale: float | None = None,
        execution: Literal["eager", "compile", "graph"] = "graph",
    ) -> None:
        self.weights = R.load(device=device)
        self.ranges = R.activation_ranges(ranges)
        self.ctx = ctx = Context(
            device, parameters, bootstrap_input_scale, execution=execution
        )
        self.engine = ctx.engine
        self.input_layout = Layout(3, R.FRAMES, device=ctx.device)
        source, r_in = (
            self.input_layout,
            torch.ones(3, dtype=torch.float64, device=ctx.device),
        )
        self.blocks: list[Block] = []
        for i, w in enumerate(self.weights.blocks):
            r1, r2 = (
                torch.tensor(
                    self.ranges[f"block{i}.relu{j}"],
                    dtype=torch.float64,
                    device=ctx.device,
                )
                for j in (1, 2)
            )
            block = Block(
                ctx,
                w,
                i,
                source,
                r_in,
                r1,
                r2,
                self.weights.data_bn if i == 0 else None,
            )
            self.blocks.append(block)
            source, r_in = block.target, r2
        self.output_layout, self.output_range = source, r_in
        self.pool = source.frames * R.JOINTS * R.PERSONS
        self.head_scale = 2.0**36
        self.pack_steps = tuple(1 << i for i in range((R.CLASSES - 1).bit_length()))

    def create_keys(self) -> None:
        steps = {
            -offset % self.ctx.slots
            for block in self.blocks
            for linear in block.maps()
            for offset in linear.offsets
            if offset
        }
        self.pool_steps = tuple(
            -(1 << i) % self.ctx.slots
            for i in range(self.output_layout.plane.bit_length() - 1)
        )
        self.lane_steps = tuple(
            -i * self.output_layout.plane % self.ctx.slots
            for i in range(self.output_layout.lanes)
        )
        steps.update(self.pool_steps)
        steps.update(s for s in self.lane_steps if s)
        self.ctx.create_keys(
            {self.ctx.linear_basis: steps, self.ctx.refresh_basis: set(self.pack_steps)}
        )

    def encrypt_input(self, x: torch.Tensor) -> Ciphertext:
        message = self.input_layout.pack(x)
        return self.engine.encrypt_message(
            message, self.ctx.public_key, basis=self.ctx.linear_basis
        )

    def prepare(self, x: Ciphertext) -> None:
        scale = x.scale
        for block in self.blocks:
            block.prepare(scale)
            scale = self.ctx.activation_scale
        factor = self.head_scale * self.ctx.rho(self.ctx.linear_basis) / scale
        # Share the scaling budget between integer weights and the slot selector.
        exponent = round(math.log2(factor) / 2)
        matrices = (
            self.weights.fc_w[:, i :: self.output_layout.lanes]
            * self.output_range[None, i :: self.output_layout.lanes]
            / self.pool
            for i in range(self.output_layout.lanes)
        )
        prepared = []
        for i, matrix in enumerate(matrices):
            integers, _, width = self.ctx.matrix(("fc", i), matrix, exponent)
            prepared.append((integers, 2.0**exponent, width))
        self.head_weights = tuple(prepared)
        selector = torch.zeros(
            self.ctx.slots, dtype=torch.float64, device=self.ctx.device
        )
        selector[0] = 1.0
        self.head_selector = self.ctx.plaintext(
            "fc-selector", selector, self.ctx.linear_basis, factor / 2.0**exponent
        )
        bias = torch.zeros(self.ctx.slots, dtype=torch.float64, device=self.ctx.device)
        bias[: R.CLASSES] = self.weights.fc_b
        self.head_bias = self.ctx.plaintext(
            "fc-bias", bias, self.ctx.refresh_basis, self.head_scale, "coefficient"
        )
        self.pack_keys = tuple(
            self.ctx.rotation_keys[(step, self.ctx.refresh_basis)]
            for step in self.pack_steps
        )
        self.pool_keys = tuple(
            self.ctx.rotation_keys[(step, self.ctx.linear_basis)]
            for step in self.pool_steps
        )
        self.lane_keys = tuple(
            None if step == 0 else self.ctx.rotation_keys[(step, self.ctx.linear_basis)]
            for step in self.lane_steps
        )

    def forward(self, x: Ciphertext) -> Ciphertext:
        for block in self.blocks:
            x = block.forward(x)
        return self.head(x)

    def head(self, x: Ciphertext) -> Ciphertext:
        return self.ctx.head_program(
            x,
            self.head_weights,
            self.head_selector,
            self.head_bias,
            self.pool_keys,
            self.lane_keys,
            self.pack_keys,
        )

    def decrypt_logits(self, y: Ciphertext) -> torch.Tensor:
        return (
            self.engine.decrypt_message(y, self.ctx.secret_key)
            .real[: R.CLASSES]
            .double()
        )


class Relu:
    r"""Evaluate the normalized positive part $u\,h(u)$ with three composite sign stages.

    Each blocked Chebyshev stage advances on the parameter chain from the input basis. Bootstrap refreshes the sign value when the remaining levels cannot hold the next stage and final product. Prepared polynomial materials are keyed by input basis and actual input/output scales. The final product returns to the linear-input basis through modulus switching.
    """

    def __init__(self, ctx: Context, stages: tuple[tuple[float, ...], ...]) -> None:
        self.ctx = ctx
        self.polynomials = [
            P.Polynomial("chebyshev", tuple(float(c) for c in s), name=f"sign{n}")
            for n, s in enumerate(stages)
        ]
        self.polynomial_levels = (
            sum(ctx.blocked.consumed_levels(p) for p in self.polynomials) + 1
        )
        remaining = ctx.chain.level(ctx.plan.output_basis)
        self.intermediate_refreshes = 0
        for n, polynomial in enumerate(self.polynomials):
            consumed = ctx.blocked.consumed_levels(polynomial) + int(
                n == len(self.polynomials) - 1
            )
            if remaining < consumed:
                self.intermediate_refreshes += 1
                remaining = ctx.chain.level(ctx.plan.output_basis)
            remaining -= consumed
        self.prepared: list[
            dict[tuple[tuple[int, ...], float, float | None], P.PreparedPolynomial]
        ] = [{} for _ in self.polynomials]

    def __call__(self, u: Ciphertext) -> Ciphertext:
        ctx, e = self.ctx, self.ctx.engine
        s = u
        for n, p in enumerate(self.polynomials):
            needed = ctx.blocked.consumed_levels(p) + int(
                n == len(self.polynomials) - 1
            )
            if ctx.chain.level(s.prime_ids) < needed:
                s = e.multiply_constant(
                    ctx.at(s, ctx.linear_basis),
                    1.0,
                    rescale=True,
                    output_scale=ctx.plan.input_scale,
                )
                s = ctx.prepared_bootstrap(ctx.coef(s))
            out_basis = ctx.chain[
                ctx.chain.level(s.prime_ids) - ctx.blocked.consumed_levels(p)
            ]
            scale = None
            if n == len(self.polynomials) - 1:
                # A modulus switch between non-nested bases changes the actual scale, so use u on the product basis.
                u = ctx.at(u, out_basis)
                scale = (
                    ctx.scale(ctx.chain.next(out_basis)) * ctx.rho(out_basis) / u.scale
                )
            state = (s.prime_ids, s.scale, scale)
            materials = self.prepared[n]
            if ctx.generating and state not in materials:
                materials[state] = P.prepare(
                    e, s, p, ctx.blocked, keys=e.keys, output_scale=scale
                )
            s = P.evaluate(e, s, prepared=materials[state])
        return ctx.at(ctx.multiply(u, s), ctx.linear_basis)
