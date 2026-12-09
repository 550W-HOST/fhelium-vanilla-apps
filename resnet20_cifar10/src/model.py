r"""Encrypted CIFAR-10 ResNet-20 on one 32×32 image under CKKS.

**Parameters.** A custom 35-bit application chain ($N=2^{16}$, 32768 complex slots, int32 residues, approximately 35-bit application scale) with the real-message ``3/38`` bootstrap over an encapsulated sparse intermediate secret of Hamming weight 48, planned for each activation period (sparse-slot plans with ``slots`` 16384, 8192 and 4096). A refresh maps the level-0 basis to the basis with 13 rescale levels remaining.

**Packing** (:mod:`resnet20_cifar10.cnn`). Every activation is one ciphertext in a multiplexed layout on a 32×32 physical plane: the input image with gap 1 (3 planes, period 4096), stage 1 with gap 1 (16 planes, period 16384), stage 2 with gap 2 (32 channels in 8 planes, period 8192) and stage 3 with gap 4 (64 channels in 4 planes, period 4096); each message is repeated to fill the slots. Every convolution, with its folded BatchNorm, is a generalized-diagonal map evaluated by baby-step/giant-step rotations and one grouped plaintext weighted sum (one rescale); a stride-2 convolution writes the gap-doubled layout directly, so its offsets do not depend on the output position.

**ReLU.** Every ReLU input $z$ has a design-time bound $R$ (:mod:`resnet20_cifar10.reference`); the producing convolution emits $u=z/R$ and the ReLU evaluates $u\,h(u)$, $h=\tfrac12(1+p_2(p_1(u)))$, with odd near-minimax stages of degree 15 and 31 (5 + 6 rescales) and one ciphertext product, 12 rescale levels in total. The factor $R$ is folded into the consumers.

**Bootstrap placement.** Every ReLU input is refreshed, and the linear layers run at the bottom of the modulus chain: refresh output (13 levels remaining) → ReLU (1) → convolution (0) → refresh. At level 1 a ciphertext has 3 Q rows instead of 17 at level 13, so plaintext diagonals, weighted sums and rotation key switching are about 5.7× smaller than with the convolution placed after the refresh. The encrypted image enters at level 1. Residual blocks add the second convolution and the shortcut at level 0 (a projection convolution, or the identity moved by a constant product that also rescales it to $R_x/R_z$). The network has 19 ReLUs and 19 refreshes; global average pooling (rotations) and the classifier (one map) follow the last ReLU, so the logits are on the level-0 basis.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from fhelium import compile as fc
from fhelium import knobs
from fhelium.values import Ciphertext

from . import reference as R
from .cnn import (
    PERIODS,
    Context,
    DiagonalMap,
    EncodedPlaintext,
    Layout,
    MapMaterials,
    Relu,
    conv_diagonals,
    run_with,
    triplet_diagonals,
)

COMPONENTS = (
    "stem.stem",
    "blocks.block#",
    "head.head",
    "stem.conv.conv",
    "blocks.conv1.conv",
    "blocks.residual",
    "act.relu#",
    "act.refresh#",
)

INPUT = Layout(3, 32, 32, 1)
STAGES = (Layout(16, 32, 32, 1), Layout(32, 16, 16, 2), Layout(64, 8, 8, 4))


class Conv:
    """A convolution with folded BatchNorm between two layouts, with input and output units folded into the weights."""

    def __init__(
        self,
        ctx: Context,
        name: str,
        conv: R.Conv,
        source: Layout,
        target: Layout,
        scale: float,
        bias_scale: float,
    ) -> None:
        self.ctx = ctx
        d = conv_diagonals(
            conv.weight.to(ctx.device) * scale,
            conv.stride,
            conv.padding,
            source,
            target,
        )
        bias = target.pack(
            (conv.bias.to(ctx.device) * bias_scale)[:, None, None].expand(
                target.channels, target.height, target.width
            )
        )
        self.map = DiagonalMap(ctx, name, d, widths=(source.plane_width,), bias=bias)

    def conv(self, x: list[Ciphertext]) -> list[Ciphertext]:
        return self.map(x)


class Activation:
    """Refresh and ReLU, one instance for the whole network (the ranges are folded into the convolutions); the refresh program has one specialization per activation period."""

    def __init__(self, ctx: Context, relu: Relu) -> None:
        self.ctx, self.relu_ = ctx, relu
        for program in (self.relu, self.refresh):
            program.graph, program.on_miss = ctx.graph, "compile"

    @fc.compile
    def relu(self, u: list[Ciphertext]) -> list[Ciphertext]:
        return [self.relu_(v) for v in u]

    @fc.compile
    def refresh(self, y: list[Ciphertext], period: int) -> list[Ciphertext]:
        return [self.ctx.refresh(v, period) for v in y]


class Stem:
    def __init__(
        self, ctx: Context, conv: R.Conv, r_out: float, act: Activation
    ) -> None:
        self.conv = Conv(ctx, "stem", conv, INPUT, STAGES[0], 1.0 / r_out, 1.0 / r_out)
        self.period = STAGES[0].period
        self.act = act

    def stem(self, x: list[Ciphertext]) -> list[Ciphertext]:
        return self.act.relu(self.act.refresh(self.conv.conv(x), self.period))


class Block:
    def __init__(
        self,
        ctx: Context,
        name: str,
        block: R.Block,
        source: Layout,
        target: Layout,
        r_x: float,
        r1: float,
        r2: float,
        act: Activation,
    ) -> None:
        self.ctx = ctx
        self.conv1 = Conv(
            ctx, name + ".conv1", block.conv1, source, target, r_x / r1, 1 / r1
        )
        self.conv2 = Conv(
            ctx, name + ".conv2", block.conv2, target, target, r1 / r2, 1 / r2
        )
        self.shortcut = (
            None
            if block.shortcut is None
            else Conv(
                ctx,
                name + ".shortcut",
                block.shortcut,
                source,
                target,
                r_x / r2,
                1 / r2,
            )
        )
        self.identity = r_x / r2
        self.period = target.period
        self.act = act
        self.factor = None
        self.residual_program: fc.CompiledCallable[..., list[Ciphertext]] | None = None

    def residual(self, h: list[Ciphertext], x: list[Ciphertext]) -> list[Ciphertext]:
        if self.residual_program is None:
            self.residual_program = self.prepare_residual(h, x)
        shortcut = self.factor if self.shortcut is None else self.shortcut.map.materials
        return self.residual_program(h, x, self.conv2.map.materials, shortcut)

    def prepare_residual(
        self, h: list[Ciphertext], x: list[Ciphertext]
    ) -> fc.CompiledCallable[..., list[Ciphertext]]:
        """Prepare the shared residual program and its layer-specific materials."""
        ctx, e = self.ctx, self.ctx.engine
        c2, sc = (
            self.conv2.map,
            self.shortcut.map if self.shortcut is not None else None,
        )
        c2.ensure(h)
        if sc is not None:
            sc.ensure(x)
            t2, ts = c2.template(), sc.template()

            def projection(
                h: list[Ciphertext],
                x: list[Ciphertext],
                m2: MapMaterials,
                ms: MapMaterials,
            ) -> list[Ciphertext]:
                return [
                    e.add(ctx.coef(a), ctx.coef(b))
                    for a, b in zip(run_with(t2, h, m2), run_with(ts, x, ms))
                ]

            return ctx.program(("projection", c2.key, sc.key), projection)
        basis = c2.bsgs.basis
        if self.factor is None:
            v = ctx.at(x[0], basis)
            scale = ctx.scale(ctx.chain.next(basis)) * ctx.rho(basis) / v.scale
            self.factor = e.prepare_compressed_plaintext(
                torch.full(
                    (self.period,),
                    self.identity,
                    dtype=torch.float64,
                    device=ctx.device,
                ),
                basis=basis,
                scale=scale,
            )
        t2 = c2.template()

        def identity(
            h: list[Ciphertext],
            x: list[Ciphertext],
            m2: MapMaterials,
            factor: EncodedPlaintext,
        ) -> list[Ciphertext]:
            y = run_with(t2, h, m2)
            s = [
                ctx.settle(
                    e.rescale(e.multiply_plaintext(ctx.ntt(ctx.at(v, basis)), factor)),
                    y[0].scale,
                )
                for v in x
            ]
            return [e.add(ctx.coef(a), ctx.coef(b)) for a, b in zip(y, s)]

        return ctx.program(("identity", c2.key), identity)

    def block(self, x: list[Ciphertext]) -> list[Ciphertext]:
        h = self.act.relu(self.act.refresh(self.conv1.conv(x), self.period))
        return self.act.relu(self.act.refresh(self.residual(h, x), self.period))


class Head:
    """Global average pooling by rotate-and-add within each plane, then the classifier as one map to slots 0..9."""

    def __init__(self, ctx: Context, w: R.Weights, r_x: float) -> None:
        self.ctx = ctx
        layout = STAGES[2]
        g, pw = layout.gap, layout.plane_width
        self.shifts = [-(g << t) for t in range(int(math.log2(layout.width)))] + [
            -(g * pw << t) for t in range(int(math.log2(layout.height)))
        ]
        c = torch.arange(layout.channels, device=ctx.device)
        _, slots = layout.positions(ctx.device)
        source = slots[
            :, 0, 0
        ]  # the pooled sum of channel c lands at its (h, w) = (0, 0) slot
        o, cc = torch.meshgrid(torch.arange(10, device=ctx.device), c, indexing="ij")
        weight = (
            w.fc_weight.to(ctx.device)[o, cc] * r_x / (layout.height * layout.width)
        )
        d = triplet_diagonals(
            torch.zeros(o.numel(), dtype=torch.int64, device=ctx.device),
            o.reshape(-1),
            torch.zeros(o.numel(), dtype=torch.int64, device=ctx.device),
            source[cc.reshape(-1)],
            weight.reshape(-1),
            period=layout.period,
            input_period=layout.period,
            inputs=1,
            outputs=1,
        )
        bias = torch.zeros(ctx.slots, dtype=torch.float64, device=ctx.device)
        bias[:10] = w.fc_bias.to(ctx.device)
        self.map = DiagonalMap(ctx, "fc", d, widths=(pw,), bias=[bias])
        self.head.graph, self.head.on_miss = ctx.graph, "compile"

    @fc.compile
    def head(self, x: list[Ciphertext]) -> list[Ciphertext]:
        ctx, e = self.ctx, self.ctx.engine
        v = ctx.coef(x[0])
        for shift in self.shifts:
            v = e.add(v, ctx.rotate(v, shift))
        return self.map([v])


class ResNet20:
    """Encrypted ResNet-20; :meth:`forward` maps the encrypted image to encrypted logits in slots 0..9."""

    def __init__(
        self,
        *,
        weights: str = "random",
        device: torch.device | str = "cuda:0",
        seed: int = 0,
        execution: Literal["eager", "compile", "graph"] = "graph",
    ) -> None:
        self.ctx = ctx = Context(device, periods=PERIODS, execution=execution)
        self.engine = ctx.engine
        self.plaintext_model = R.load_model(weights, seed)
        self.weights = R.fold(self.plaintext_model)
        self.ranges = R.ranges(self.weights, weights)
        relu = Relu(ctx, R.sign_stages())
        self.relu_levels = relu.consumed_levels
        self.act = act = Activation(ctx, relu)
        rg = self.ranges
        self.stem = Stem(ctx, self.weights.stem, rg["stem"], act)
        self.blocks = []
        r_x, source = rg["stem"], STAGES[0]
        for index, block in enumerate(self.weights.blocks):
            name = f"layer{index // 3 + 1}.{index % 3}"
            target = STAGES[index // 3]
            r1, r2 = rg[name + ".relu1"], rg[name + ".relu2"]
            self.blocks.append(
                Block(ctx, name, block, source, target, r_x, r1, r2, act)
            )
            r_x, source = r2, target
        self.head = Head(ctx, self.weights, r_x)

    def maps(self) -> list[DiagonalMap]:
        maps = [self.stem.conv.map]
        for b in self.blocks:
            maps += [b.conv1.map, b.conv2.map] + (
                [b.shortcut.map] if b.shortcut else []
            )
        return maps + [self.head.map]

    def create_keys(self) -> None:
        self.ctx.create_keys()

    def encrypt_image(self, image: torch.Tensor) -> list[Ciphertext]:
        return self.ctx.encrypt(
            INPUT.pack(image.to(self.ctx.device)), self.ctx.chain[1]
        )

    def prepare(self, x: list[Ciphertext]) -> None:
        """Encode plaintexts and generate the rotation keys of this circuit by one Eager pass."""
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
        return self.ctx.decrypt(y)[0][:10]
