r"""Encrypted ImageNet MobileNetV2 on one 224×224 image under CKKS.

**Parameters.** ``slots32768-scale40-levels29-boot13`` ($N=2^{16}$, int32 residues, 40-bit scale) with the real-message ``3/38`` bootstrap (zero to 13 remaining rescale levels), as for ResNet-20 (:mod:`mobilenetv2_imagenet.cnn`).

**Packing.** The client sends the image as a 2×2 space-to-depth tensor (12 channels at 112×112), so the stride-2 stem becomes a stride-1 3×3 convolution. Every activation uses the multiplexed layout of :mod:`mobilenetv2_imagenet.cnn` on a 112×112 physical plane with two planes per ciphertext (25088 of 32768 slots, period 32768): gap $g=112/H$ (1, 2, 4, 8, 16 at 112, 56, 28, 14, 7), $2g^2$ channels per ciphertext. The 96×112×112 expansion of block 1 occupies 48 ciphertexts; the 7×7 stage 2–3. Depthwise convolutions are maps with 9 offsets per ciphertext (stride 2 writes the gap-doubled layout); pointwise convolutions are block maps over all (input, output) ciphertext pairs, $3(2g-1)^2$ offsets per pair.

**Activations.** ReLU6 is $\mathrm{ReLU}(z)-\mathrm{ReLU}(z-6)$. The producing convolution emits $u=z/R$ with a design-time bound $R\ge\max(|z|,|z-6|)$, and the two ReLUs $u\,h(u)$ and $v\,h(v)$, $v=u-6/R$, are evaluated as one batch (composite sign $h$ of :mod:`mobilenetv2_imagenet.reference`). Every ReLU6 uses sign degrees (15, 31), 12 rescale levels, except the last one, (15, 15), 11 rescale levels.

**Bootstrap placement.** Every ReLU6 input is refreshed and linear layers run at the bottom of the chain: refresh (13 levels remaining) → ReLU6 (1) → depthwise (0) → refresh → ReLU6 (1) → projection (0), residual add (0) → refresh → next expansion (1 → 0) → refresh. One refresh per ciphertext of every expansion and depthwise output and of every block output that feeds an expansion or the last convolution.

**Plaintexts.** The default :class:`PlaintextStream` encodes the 52 convolution maps once into operation-ready plaintexts (51.6 GiB), keeps them in pinned host memory and transfers each map on an independent stream when that map is reached. Residency leases protect the operands of shared direct programs; completion events govern release of CUDA copies. Original float diagonals and biases are released after encoding. Refresh and the two ReLU6 variants share compiled programs across the network.

**Head.** After the last ReLU6 (2 levels remaining), global average pooling sums the 7×7 positions of each channel with hoisted rotations, a sparse map gathers the 1280 pooled values into consecutive slots (1 level remaining), and :class:`BsgsLinear` applies the classifier with 16 identical tokens of 2048 lanes (0 levels remaining); logits are in slots 0..999.
"""

from __future__ import annotations

import time
from typing import Literal

import torch
from fhelium import compile as fc
from fhelium import knobs
from fhelium.residency import (
    PINNED_HOST,
    ReplicaMode,
    ResidencyHandle,
    ResidencyManager,
    cuda_location,
)
from fhelium.runtime import pin_value_tree
from fhelium.values import Ciphertext

from . import reference as R
from .cnn import (
    Context,
    Layout,
    Relu,
    conv_diagonals,
    materials,
    prepare_map,
    triplet_diagonals,
)
from .pcmm import BsgsLinear, DiagonalBsgs, EncodedPlaintext
from .reference import sign_stages

PLANE = 112

COMPONENTS = (
    "stem.stem",
    "blocks.block#",
    "head.head",
    "act.refresh#",
    "act.relu_a#",
    "act.relu_b#",
    "streamed.map",
)


def layout(channels: int, size: int) -> Layout:
    return Layout(channels, size, size, PLANE // size, planes_per_ciphertext=2)


def space_to_depth(image: torch.Tensor) -> torch.Tensor:
    """[3, 224, 224] → [12, 112, 112], channel 4c + 2p + q holding x[c, 2i+p, 2j+q]."""
    c, h, w = image.shape
    return (
        image.reshape(c, h // 2, 2, w // 2, 2)
        .permute(0, 2, 4, 1, 3)
        .reshape(4 * c, h // 2, w // 2)
    )


def stem_weight(weight: torch.Tensor) -> torch.Tensor:
    """The stride-2 3×3 stem on the space-to-depth input as a stride-1 3×3 convolution with 12 input channels."""
    out = torch.zeros(
        (weight.shape[0], 12, 3, 3), dtype=torch.float64, device=weight.device
    )
    tap = {0: (1, -1), 1: (0, 0), 2: (1, 0)}  # kernel tap → (phase, input offset)
    for c in range(3):
        for dy, (p, i) in tap.items():
            for dx, (q, j) in tap.items():
                out[:, 4 * c + 2 * p + q, i + 1, j + 1] += weight[:, c, dy, dx]
    return out


class StreamedBsgs(DiagonalBsgs):
    """A diagonal map encoded once into operation-ready streaming materials."""

    bias_present: tuple[bool, ...] | None

    def device_tensors(
        self,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor | None] | None]:
        """The float diagonal blocks [terms, period] and bias vectors [1, period] of this map copied to the device."""
        blocks = [block.to(self.device) for block in self._blocks]
        bias = (
            None
            if self.bias is None
            else [None if v is None else v[None].to(self.device) for v in self.bias]
        )
        return blocks, bias

    def encode_tensors(
        self,
        blocks: list[torch.Tensor],
        bias: list[torch.Tensor | None] | None,
        input_scale: float,
    ) -> None:
        """Encode device diagonal blocks and bias vectors into the plaintexts of one call for inputs of actual scale ``input_scale``."""
        self.plaintexts = [
            list(self.prepare_rows(block, input_scale).unbind_batch())
            for block in blocks
        ]
        self.bias_plaintexts = (
            None
            if bias is None
            else [
                None if v is None else self.prepare_bias(v).unbind_batch()[0]
                for v in bias
            ]
        )

    def prepare_rows(
        self, tensor: torch.Tensor, input_scale: float
    ) -> EncodedPlaintext:
        """Operation-ready plaintexts at the map basis of the diagonal rows ``tensor`` [terms, period] for inputs of actual scale ``input_scale``; sets the output scale."""
        cfg, d = self.engine.parameters, self.basis
        self.target = cfg.chain.scale(cfg.chain.next(d))
        return self.prepare_plaintext(
            tensor, d, self.target * float(cfg.rescale_divisor(d)) / input_scale, True
        )

    def prepare_bias(self, tensor: torch.Tensor) -> EncodedPlaintext:
        """Addition-ready plaintexts at the output basis and scale of the bias vectors ``tensor`` [count, period]."""
        return self.prepare_plaintext(
            tensor, self.engine.parameters.chain.next(self.basis), self.target, False
        )

    def prepare_plaintext(
        self, tensor: torch.Tensor, basis: tuple[int, ...], scale: float, multiply: bool
    ) -> EncodedPlaintext:
        e = self.engine
        if self.period < self.slots:
            return e.prepare_compressed_plaintext(
                tensor,
                basis=basis,
                scale=scale,
                polynomial_domain="ntt" if multiply else "coefficient",
            )
        plaintext = e.encode(tensor, basis=basis, scale=scale)
        return (
            e.prepare_plaintext_for_multiplication(plaintext)
            if multiply
            else e.prepare_plaintext_for_addition(plaintext)
        )

    def encode(self, input_scale: float) -> None:
        self.encode_tensors(*self.device_tensors(), input_scale)
        self._blocks, self.bias = [], None

    def encode_batched(
        self, input_scale: float
    ) -> tuple[EncodedPlaintext, EncodedPlaintext | None]:
        """All plaintexts of this map as one batch over the concatenated rows, and the bias plaintexts as one batch (``None`` without bias), for inputs of actual scale ``input_scale``."""
        blocks, bias = self.device_tensors()
        self.bias_present = None if bias is None else tuple(v is not None for v in bias)
        plaintexts = self.prepare_rows(torch.cat(blocks), input_scale)
        vectors = [] if bias is None else [v for v in bias if v is not None]
        return plaintexts, (self.prepare_bias(torch.cat(vectors)) if vectors else None)

    def bind(
        self, items: list[EncodedPlaintext], bias_items: list[EncodedPlaintext]
    ) -> None:
        """Set the per-row plaintexts and per-output bias plaintexts from the items of the two batches of :meth:`encode_batched` in order."""
        self.plaintexts, start = [], 0
        for _, _, terms in self.rows:
            self.plaintexts.append(items[start : start + len(terms)])
            start += len(terms)
        biases = iter(bias_items)
        self.bias_plaintexts = (
            None
            if self.bias_present is None
            else [next(biases) if present else None for present in self.bias_present]
        )

    def release(self) -> None:
        self.plaintexts = []
        self.bias_plaintexts = None


def with_keys(ctx: Context, bsgs: DiagonalBsgs) -> None:
    if not bsgs.keys:
        bsgs.keys = {s: ctx.key(s, bsgs.basis) for s in bsgs.rotation_steps()}


class PlaintextStream:
    """Pinned plaintexts streamed on a transfer stream and borrowed by each map.

    Recording encodes and pins each map once. Execution ensures its CUDA replica,
    borrows it for computation, and releases completed replicas by CUDA events.
    """

    def __init__(self, ctx: Context) -> None:
        self.ctx = ctx
        self.manager = ResidencyManager()
        self.location = cuda_location(torch.device(ctx.device))
        self.transfer = torch.cuda.Stream(device=ctx.device)
        self.handles: dict[
            int,
            tuple[
                tuple[ResidencyHandle[EncodedPlaintext], ...],
                tuple[ResidencyHandle[EncodedPlaintext], ...],
            ],
        ] = {}
        self.resident: dict[StreamedMap, torch.cuda.Event] = {}
        self.record_seconds = {"encode": 0.0, "pin": 0.0}

    def map(self, m: "StreamedMap", xs: list[Ciphertext]) -> list[Ciphertext]:
        if id(m) not in self.handles:
            return self.record(m, xs)
        rows, bias = self.handles[id(m)]
        self.ensure(m)
        compute = torch.cuda.current_stream(self.ctx.device)
        with self.manager.acquire(
            rows + bias, at=self.location, consumer_stream=compute
        ) as lease:
            m.bsgs.bind(
                [p for h in rows for p in lease[h].unbind_batch()],
                [p for h in bias for p in lease[h].unbind_batch()],
            )
            try:
                ys = m.call(xs, materials(m.bsgs))
            finally:
                m.bsgs.release()
        done = torch.cuda.Event()
        done.record(compute)
        self.resident[m] = done
        self.reap()
        return ys

    def record(self, m: "StreamedMap", xs: list[Ciphertext]) -> list[Ciphertext]:
        """Encode, evaluate in Eager and adopt the pinned plaintexts of ``m`` on its first call."""
        b = m.bsgs
        torch.cuda.synchronize()
        start = time.perf_counter()
        rows, bias = b.encode_batched(xs[0].scale)
        torch.cuda.synchronize()
        middle = time.perf_counter()
        pinned = [[pin_value_tree(v)] if v is not None else [] for v in (rows, bias)]
        torch.cuda.synchronize()
        self.record_seconds["encode"] += middle - start
        self.record_seconds["pin"] += time.perf_counter() - middle
        b.bind(
            list(rows.unbind_batch()), [] if bias is None else list(bias.unbind_batch())
        )
        m.call = prepare_map(self.ctx, b, graph=False)
        ys = DiagonalBsgs.__call__(b, xs)
        b.release()
        b._blocks, b.bias = [], None
        row_handles, bias_handles = (
            tuple(
                self.manager.adopt(
                    v, at=PINNED_HOST, replica_mode=ReplicaMode.REPLICABLE
                )
                for v in group
            )
            for group in pinned
        )
        self.handles[id(m)] = row_handles, bias_handles
        return ys

    def ensure(self, m: "StreamedMap") -> None:
        for h in sum(self.handles[id(m)], ()):
            self.manager.ensure(h, self.location, stream=self.transfer)

    def reap(self) -> None:
        """Drop CUDA replicas after their compute-stream completion events."""
        finished = [m for m, done in self.resident.items() if done.query()]
        for m in finished:
            rows, bias = self.handles[id(m)]
            for handle in rows + bias:
                self.manager.drop(handle, self.location)
            del self.resident[m]


class StreamedMap:
    """A convolution with folded BatchNorm between two layouts as a :class:`StreamedBsgs` at a fixed input basis."""

    def __init__(
        self,
        ctx: Context,
        name: str,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        stride: int,
        groups: int,
        source: Layout,
        target: Layout,
        basis: tuple[int, ...],
    ) -> None:
        self.ctx, self.name, self.basis = ctx, name, basis
        self.call: fc.CompiledCallable[..., list[Ciphertext]]
        d = conv_diagonals(
            weight.to(ctx.device), stride, weight.shape[-1] // 2, source, target, groups
        )
        candidates = {
            source.plane_width << t
            for t in range(16)
            if source.plane_width << t <= d.input_period
        }
        bias_vectors = (
            None
            if bias is None
            else [
                v[: d.period]
                for v in target.pack(
                    bias.to(ctx.device)[:, None, None].expand(
                        target.channels, target.height, target.width
                    )
                )
            ]
        )
        self.bsgs = StreamedBsgs(
            ctx.engine,
            d.diagonals,
            period=d.period,
            basis=basis,
            outputs=d.outputs,
            baby_candidates=candidates,
            bias=bias_vectors,
            device=ctx.device,
        )
        self.products = self.bsgs.plaintext_products

    def map(self, xs: list[Ciphertext]) -> list[Ciphertext]:
        """Evaluate this layer with the configured plaintext residency and execution mode."""
        b = self.bsgs
        with_keys(self.ctx, b)
        xs = [self.ctx.at(x, self.basis) for x in xs]
        return self.ctx.stream.map(self, xs)


class Activation:
    """Refresh and the two ReLU6 variants, compiled per ciphertext batch shape and shared by all layers."""

    def __init__(self, ctx: Context) -> None:
        self.ctx = ctx
        self.a, self.b = (
            Relu(ctx, sign_stages(*R.SIGN_A)),
            Relu(ctx, sign_stages(*R.SIGN_B)),
        )
        for program in (self.refresh, self.relu_a, self.relu_b):
            program.graph, program.on_miss = ctx.graph, "compile"

    @fc.compile
    def refresh(self, z: Ciphertext) -> Ciphertext:
        return self.ctx.refresh(z)

    @fc.compile
    def relu_a(self, uv: Ciphertext) -> Ciphertext:
        return self.a(uv)

    @fc.compile
    def relu_b(self, uv: Ciphertext) -> Ciphertext:
        return self.b(uv)

    def relu6(self, zs: list[Ciphertext], shift: float, kind: str) -> list[Ciphertext]:
        """Refresh each ciphertext of $u=z/R$, then $\\mathrm{ReLU6}(z)/R=\\rho(u)-\\rho(u-6/R)$ for all of them as one batch."""
        e = self.ctx.engine
        us = [self.ctx.coef(self.refresh(z)) for z in zs]
        batch = type(us[0]).stack_batch(us + [e.add_scalar(u, -shift) for u in us])
        r = (self.relu_a if kind == "a" else self.relu_b)(batch).unbind_batch()
        n = len(us)
        return [e.subtract(r[i], r[n + i]) for i in range(n)]


class Stem:
    def __init__(
        self, ctx: Context, act: Activation, w: R.Weights, bound: float
    ) -> None:
        self.ctx, self.act, self.bound = ctx, act, bound
        self.conv = StreamedMap(
            ctx,
            "stem",
            stem_weight(w.stem.weight.to(ctx.device)) / bound,
            w.stem.bias / bound,
            1,
            1,
            layout(12, 112),
            layout(32, 112),
            ctx.chain[1],
        )

    def stem(self, x: list[Ciphertext]) -> list[Ciphertext]:
        return self.act.relu6(self.conv.map(x), 6 / self.bound, "a")


class Block:
    def __init__(
        self,
        ctx: Context,
        act: Activation,
        name: str,
        b: R.Block,
        size: int,
        channels: int,
        r_in: float,
        bounds: dict[str, float],
    ) -> None:
        self.ctx, self.act, self.residual = ctx, act, b.residual
        hidden = b.depthwise.weight.shape[0]
        out = size // b.depthwise.stride
        self.expand = None
        if b.expand is not None:
            r = self.r_expand = bounds[name + ".expand"]
            self.expand = StreamedMap(
                ctx,
                name + ".expand",
                b.expand.weight / r,
                b.expand.bias / r,
                1,
                1,
                layout(channels, size),
                layout(hidden, size),
                ctx.chain[1],
            )
            r_in = r
        r = self.r_dw = bounds[name + ".depthwise"]
        self.depthwise = StreamedMap(
            ctx,
            name + ".depthwise",
            b.depthwise.weight * r_in / r,
            b.depthwise.bias / r,
            b.depthwise.stride,
            hidden,
            layout(hidden, size),
            layout(hidden, out),
            ctx.chain[1],
        )
        cout = b.project.weight.shape[0]
        self.project = StreamedMap(
            ctx,
            name + ".project",
            b.project.weight * r,
            b.project.bias,
            1,
            1,
            layout(hidden, out),
            layout(cout, out),
            ctx.chain[1],
        )
        self.out_size, self.out_channels = out, cout

    def block(self, x: list[Ciphertext]) -> list[Ciphertext]:
        """``x``: block input in true units on the level-0 basis (``list``), or for block 0 the normalized stem activation with one rescale level remaining."""
        h = x
        if self.expand is not None:
            h = self.act.relu6(
                self.expand.map([self.act.refresh(v) for v in x]),
                6 / self.r_expand,
                "a",
            )
        h = self.act.relu6(self.depthwise.map(h), 6 / self.r_dw, "a")
        y = self.project.map(h)
        if self.residual:
            e = self.ctx.engine
            y = [
                e.add(self.ctx.coef(a), self.ctx.coef(self.ctx.settle(b, a.scale)))
                for a, b in zip(y, x)
            ]
        return y


class Head:
    """Last 1×1 convolution and ReLU6, global average pooling, gather into consecutive slots, and the classifier."""

    def __init__(self, ctx: Context, act: Activation, w: R.Weights, r: float) -> None:
        self.ctx, self.act, self.r = ctx, act, r
        self.last = StreamedMap(
            ctx,
            "last",
            w.last.weight / r,
            w.last.bias / r,
            1,
            1,
            layout(320, 7),
            layout(1280, 7),
            ctx.chain[1],
        )
        src = layout(1280, 7)
        g = src.gap
        self.pool_steps = [-g * k for k in range(7)], [-g * PLANE * k for k in range(7)]
        ct, slot = src.positions(ctx.device)
        ct, slot = ct[:, 0, 0], slot[:, 0, 0]
        c = torch.arange(1280, device=ctx.device)
        # Gather: pooled sum of channel c (ciphertext ct[c], slot slot[c]) → slot c of one 2048-periodic ciphertext, scaled by R/49.
        d = triplet_diagonals(
            torch.zeros(1280, dtype=torch.int64, device=ctx.device),
            c,
            ct,
            slot,
            torch.full((1280,), r / 49, dtype=torch.float64, device=ctx.device),
            period=32768,
            input_period=32768,
            inputs=src.ciphertexts,
            outputs=1,
        )
        self.gather = StreamedBsgs(
            ctx.engine,
            d.diagonals,
            period=32768,
            basis=ctx.chain[2],
            outputs=1,
            baby_candidates=(PLANE,),
            device=ctx.device,
        )
        self.gather.plaintexts = []
        self.fc = BsgsLinear(
            ctx.engine,
            w.fc_weight.T.to(ctx.device),
            tokens=16,
            basis=ctx.chain[1],
            bias=w.fc_bias.to(ctx.device),
            device=ctx.device,
        )

    def pool(self, x: Ciphertext) -> Ciphertext:
        """Sum the 7 positions along w, then along h, each with one hoisted rotation group."""
        e = self.ctx.engine
        for steps in self.pool_steps:
            x = self.ctx.coef(x)
            rotated = e.rotate_many_with_keys(
                x, [self.ctx.key(s % self.ctx.slots, x.prime_ids) for s in steps[1:]]
            )
            for v in rotated:
                x = e.add(x, v)
        return x

    def head(self, x: list[Ciphertext]) -> list[Ciphertext]:
        h = self.act.relu6(
            self.last.map([self.act.refresh(v) for v in x]), 6 / self.r, "b"
        )
        pooled = [self.pool(v) for v in h]
        with_keys(self.ctx, self.gather)
        if not self.gather.plaintexts:
            self.gather.encode(pooled[0].scale)
        g = DiagonalBsgs.__call__(self.gather, pooled)
        if not self.fc.keys:
            with_keys(self.ctx, self.fc)
            self.fc.prepare(input_scale=g[0].scale)
        return self.fc(g)


class MobileNetV2:
    """Encrypted MobileNetV2; :meth:`forward` maps the encrypted space-to-depth image to encrypted logits in slots 0..999."""

    def __init__(
        self,
        *,
        weights: str = "random",
        device: torch.device | str = "cuda:0",
        seed: int = 0,
        bounds: dict[str, float] | None = None,
        execution: Literal["eager", "compile", "graph"] = "graph",
    ) -> None:
        """Stream prepared convolution plaintexts from pinned host memory."""
        self.ctx = ctx = Context(device, execution=execution)
        ctx.stream = PlaintextStream(ctx)
        self.engine = ctx.engine
        self.weights = w = R.load_weights(weights, seed)
        self.bounds = bounds = R.bounds(w, weights) if bounds is None else bounds
        self.act = Activation(ctx)
        self.stem = Stem(ctx, self.act, w, bounds["stem"])
        self.blocks = []
        size, channels, r_in = 112, 32, bounds["stem"]
        for n, b in enumerate(w.blocks):
            block = Block(ctx, self.act, f"block{n}", b, size, channels, r_in, bounds)
            self.blocks.append(block)
            size, channels, r_in = block.out_size, block.out_channels, 1.0
        self.head = Head(ctx, self.act, w, bounds["last"])
        self.streamed = self.maps()

    def maps(self) -> list[StreamedMap]:
        maps = [self.stem.conv]
        for b in self.blocks:
            maps += ([b.expand] if b.expand else []) + [b.depthwise, b.project]
        return maps + [self.head.last]

    def create_keys(self) -> None:
        self.ctx.create_keys()

    def encrypt_image(self, image: torch.Tensor) -> list[Ciphertext]:
        return self.ctx.encrypt(
            layout(12, 112).pack(space_to_depth(image.to(self.ctx.device))),
            self.ctx.chain[1],
        )

    def prepare(self, x: list[Ciphertext]) -> None:
        """Generate rotation keys and prepare streamed, gather and classifier plaintexts with one Eager pass."""
        previous = knobs.compile_disable
        knobs.compile_disable, self.ctx.generating = True, True
        try:
            self.forward(x)
        finally:
            knobs.compile_disable, self.ctx.generating = previous, False

    def forward(self, x: list[Ciphertext]) -> list[Ciphertext]:
        x = self.stem.stem(x)
        for block in self.blocks:
            x = block.block(x)
        return self.head.head(x)

    def decrypt_logits(self, y: list[Ciphertext]) -> torch.Tensor:
        return self.ctx.decrypt(y)[0][:1000]
