"""Encrypted single-token Llama decoding with persistent ciphertext K/V pages."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import cast

import torch
from fhelium import compile as fc
from fhelium import knobs
from fhelium.algorithms import polynomial as P
from fhelium.values import Ciphertext, PublicKey

from . import reference as R
from .cache import CachePacking, KVCache
from .decoder import (
    Basis,
    Context,
    Decoder,
    HeadOutput,
    Layer,
    Materials,
    Plain,
    PolynomialDomain,
    RmsNorm,
    chebyshev,
    evaluate_silu,
    silu_polynomial,
)
from .head import finish_logits
from .plaintexts import PlaintextStream
from .vector import InterleavedLinear, VectorLayout


class VectorRmsNorm(RmsNorm[Ciphertext]):
    """Normalize an interleaved vector using the scalar or vector refresh selected by its interval."""

    def __init__(
        self,
        source: RmsNorm[list[Ciphertext]],
        layout: VectorLayout,
        unit: float,
        name: str,
    ) -> None:
        self.ctx, self.spec, self.ratio = source.ctx, source.spec, source.ratio
        self.layout, self.key = layout, ("local", name)
        low = float(source.low[1])
        self.vector_refresh = source.vector_refresh
        self.c = (
            1 / (2 * math.sqrt(self.spec.hidden))
            if self.vector_refresh
            else unit * math.sqrt(low) / 2
        )
        self.polynomial, self.correction = source.polynomial, source.correction
        self.alpha = layout.mask * (
            2 / (low * (self.ratio - 1) * self.spec.hidden * unit**2)
        )
        self.beta = torch.full(
            (layout.slots,),
            2 * (self.spec.eps / low - 1) / (self.ratio - 1) - 1,
            dtype=torch.float64,
            device=self.ctx.device,
        )
        self.factor = layout.mask * (self.c / (unit * math.sqrt(low)))

    def coordinate(self, x: Ciphertext) -> Ciphertext:
        ctx = self.ctx
        s = ctx.lane_sum(
            ctx.square_sum([x]),
            [
                -self.layout.stride * (1 << j)
                for j in range(int(math.log2(self.layout.width)))
            ],
        )
        s = ctx.multiply_plaintext(self.key + ("alpha",), s, self.alpha)
        return ctx.add_plaintext(self.key + ("beta",), ctx.coef(s), self.beta)

    def __call__(self, x: Ciphertext) -> Ciphertext:
        ctx = self.ctx
        if not self.vector_refresh:
            inverse = ctx.at(super().__call__(x), ctx.chain[5])
            return ctx.multiply(ctx.at(x, ctx.chain[5]), inverse)
        corrected = self.corrected_factor(x)
        product = ctx.multiply(x, corrected)
        scaled = ctx.multiply_plaintext(
            self.key + ("F",), product, lambda: self.factor / 2
        )
        refreshed = ctx.refresh([scaled])[0]
        return ctx.multiply_plaintext(self.key + ("mask",), refreshed, self.layout.mask)

    def scalar_factor(self, x: Ciphertext, output_layout: VectorLayout) -> Ciphertext:
        r"""Average $r\approx\sqrt{\ell/(\operatorname{mean}(X^2)+\epsilon)}$ over the hidden features and replicate it on the consumer's slots.

        The corrected factor consumes one rescale, from level 2 to 1; its mean and layout replication use rotations and additions.
        """
        ctx = self.ctx
        factor = self.corrected_factor(x)
        factor = ctx.multiply_plaintext(
            ("rms-factor-mean", self.layout.width),
            factor,
            lambda: self.layout.mask / self.spec.hidden,
        )
        shifts = [
            -self.layout.stride * (1 << j)
            for j in range(int(math.log2(self.layout.width)))
        ]
        shifts += [
            -output_layout.stride * (1 << j)
            for j in range(int(math.log2(self.layout.stride // output_layout.stride)))
        ]
        return ctx.lane_sum(factor, shifts)


class PositionMaterials:
    """RoPE and attention masks shared by all layers at the current decode position."""

    def __init__(self, ctx: Context, spec: R.Spec) -> None:
        self.ctx, self.spec = ctx, spec
        self.layout = VectorLayout(spec.hidden, spec.hidden, ctx.slots, ctx.device)
        slots = torch.arange(ctx.slots, device=ctx.device)
        stride = self.layout.stride
        group = spec.heads // spec.kv_heads
        self.position_index = (slots // (spec.heads * stride)) * stride + slots % stride
        self.rope_indices = torch.arange(spec.hidden, device=ctx.device) // spec.heads
        self.rope_frequency = R.rope_angles(
            spec, torch.ones(1, dtype=torch.int64, device=ctx.device)
        )[0]
        self.rope_sign = torch.where(self.rope_indices < spec.head_dim // 2, -1, 1)
        self.kv_masks = torch.stack(
            [
                (slots % (stride * group) == stride * index).to(torch.float64)
                for index in range(group)
            ]
        )
        self.position: int | None = None
        self.masks: dict[str, torch.Tensor] = {}
        self.encoded: dict[tuple[str, Basis, float, PolynomialDomain], Plain] = {}

    def set_position(self, position: int) -> None:
        if position == self.position:
            return
        valid = (self.position_index <= position).to(torch.float64)
        theta = position * self.rope_frequency
        indices = self.rope_indices % (self.spec.head_dim // 2)
        cosine = self.layout.pack(torch.cos(theta[indices]))
        sine = self.layout.pack(torch.sin(theta[indices]) * self.rope_sign)
        self.masks = {
            "rope": torch.stack([cosine, sine]),
            "kv-rope": torch.cat([self.kv_masks * cosine, self.kv_masks * sine]),
            "invalid-score": -0.5 * (1 - valid),
            "valid-exp": valid,
        }
        self.encoded.clear()
        self.position = position

    def plaintext(
        self, name: str, basis: Basis, scale: float, domain: PolynomialDomain
    ) -> Plain:
        signature = (name, basis, scale, domain)
        if signature not in self.encoded:
            self.encoded[signature] = self.ctx.engine.prepare_compressed_plaintext(
                self.masks[name], basis=basis, scale=scale, polynomial_domain=domain
            )
        return self.encoded[signature]


class DecodeLayer:
    """Single-token projections, attention and FFN in interleaved layouts."""

    def __init__(
        self,
        ctx: Context,
        spec: R.Spec,
        w: R.Layer[R.Int8Weight],
        source: Layer,
        packing: CachePacking,
        units: tuple[float, float],
        polynomials: tuple[P.Polynomial, P.Polynomial, P.Polynomial, P.Polynomial],
        silu_radius: float,
        position_materials: PositionMaterials,
    ) -> None:
        self.ctx, self.spec = ctx, spec
        self.position_materials = position_materials
        self.layout = VectorLayout(spec.hidden, spec.hidden, ctx.slots, ctx.device)
        self.ffn_layout = VectorLayout(
            spec.hidden, 1 << (spec.ffn - 1).bit_length(), ctx.slots, ctx.device
        )
        self.units = [float(u[1]) for u in source.units]
        self.ku, self.vu = units
        self.norm1 = VectorRmsNorm(source.norm1, self.layout, self.units[0], "norm1")
        self.norm2 = VectorRmsNorm(source.norm2, self.layout, self.units[1], "norm2")
        (
            self.abs_polynomial,
            self.exp_polynomial,
            self.inv_polynomial,
            self.silu_polynomial,
        ) = polynomials
        self.silu_radius = silu_radius
        self.denominator_range = (0.125, ctx.slots // spec.heads + 2.0)
        self.project_materials = Materials({})
        self.attention_materials = Materials({})
        self.ffn_materials = Materials({})
        self.step_signatures: dict[str, tuple[Basis, float, PolynomialDomain]] = {}
        self.t = self.layout.stride
        self.group_slots = spec.heads * self.t
        self.token_shifts = [1 << j for j in range(int(math.log2(self.t)))]
        self.feature_shifts = [
            self.group_slots * (1 << j) for j in range(int(math.log2(spec.head_dim)))
        ]
        slots = torch.arange(ctx.slots, device=ctx.device)
        self.head_origin = ((slots < self.group_slots) & (slots % self.t == 0)).to(
            torch.float64
        )
        self.valid_features = (slots % self.t == 0).to(torch.float64)
        self.page_mask = (slots < self.group_slots).to(torch.float64)

        def n(x: torch.Tensor) -> torch.Tensor:
            return x.to(device=ctx.device, dtype=torch.float64)

        gamma = n(w.ln1) / self.norm1.c
        self.q_linear = InterleavedLinear(
            ctx,
            "q",
            w.wq.select(columns=packing.query_order),
            spec.hidden,
            spec.hidden,
            input_scale=gamma,
            output_scale=source.us / (math.sqrt(spec.head_dim) * self.ku),
        )
        group = spec.heads // spec.kv_heads
        kv_width = spec.kv_heads * spec.head_dim
        compact_order = packing.kv_order[::group]
        input_order = (
            VectorLayout(kv_width, spec.hidden, ctx.slots, ctx.device).positions
            // self.layout.stride
        )
        kv_weight = R.Int8Weight(
            torch.stack(
                [
                    w.wk.values[:, compact_order.cpu()],
                    w.wv.values[:, compact_order.cpu()],
                ],
                dim=-1,
            ),
            torch.stack(
                [
                    w.wk.scales[compact_order.cpu()].double() * self.ku,
                    w.wv.scales[compact_order.cpu()].double() * self.vu,
                ],
                dim=-1,
            )
            / 2,
        )
        self.kv_linear = InterleavedLinear(
            ctx,
            "kv",
            kv_weight.select(rows=input_order),
            spec.hidden,
            kv_width,
            input_scale=gamma[input_order],
        )
        self.kv_shifts = [self.t * j for j in range(group)]
        self.out_linear = InterleavedLinear(
            ctx,
            "out",
            w.wo.select(rows=packing.query_order),
            spec.hidden,
            spec.hidden,
            output_scale=self.units[1] / (4 * self.vu),
        )
        if self.norm2.vector_refresh:
            gamma2 = n(w.ln2) / (self.units[1] * math.sqrt(float(source.norm2.low[1])))
            gate_scale = 1 / (2 * self.silu_radius)
            down_scale = self.units[2] * self.silu_radius / 2
        else:
            gamma2 = n(w.ln2) / self.norm2.c
            gate_scale = 1 / (4 * self.silu_radius)
            down_scale = self.units[2] * self.silu_radius
        gate_up = R.Int8Weight(
            torch.stack([w.w_gate.values, w.w_up.values], dim=-1),
            torch.stack([w.w_gate.scales, w.w_up.scales], dim=-1),
        )
        self.gate_up_linear = InterleavedLinear(
            ctx,
            "gate-up",
            gate_up,
            spec.hidden,
            self.ffn_layout.width,
            input_scale=gamma2,
            output_scale=gate_scale,
        )
        self.down_linear = InterleavedLinear(
            ctx,
            "down",
            w.w_down,
            self.ffn_layout.width,
            spec.hidden,
            output_scale=down_scale,
        )
        self.project_linears = (self.q_linear, self.kv_linear)
        self.attention_linears = (self.out_linear,)
        self.ffn_linears = (self.gate_up_linear, self.down_linear)
        self.linears = self.project_linears + self.attention_linears + self.ffn_linears

    def bind_position(self) -> None:
        for name, (basis, scale, domain) in self.step_signatures.items():
            key = (("local", "step", name), basis, scale, domain)
            materials = (
                self.project_materials
                if name in ("rope", "kv-rope")
                else self.attention_materials
            )
            materials.values[key] = self.position_materials.plaintext(
                name, basis, scale, domain
            )

    def step_plaintext(
        self, name: str, basis: Basis, scale: float, domain: PolynomialDomain = "ntt"
    ) -> Plain:
        if self.ctx.generating:
            self.step_signatures[name] = (basis, scale, domain)
            key = (("local", "step", name), basis, scale, domain)
            materials = (
                self.project_materials
                if name in ("rope", "kv-rope")
                else self.attention_materials
            )
            materials.values[key] = self.position_materials.plaintext(
                name, basis, scale, domain
            )
        return self.ctx.plaintext(
            ("local", "step", name),
            lambda: self.position_materials.masks[name],
            basis,
            scale,
            domain,
        )

    def rope(self, x: Ciphertext) -> Ciphertext:
        ctx = self.ctx
        target = ctx.scale(ctx.chain.next(x.prime_ids))
        pt = self.step_plaintext(
            "rope", x.prime_ids, target * ctx.rho(x.prime_ids) / x.scale
        )
        y = ctx.product_groups(
            [ctx.ntt(x), ctx.ntt(ctx.rotate(x, ctx.slots // 2))], [pt]
        )
        return ctx.rescale(y, target).unbind_batch()[0]

    def expand_kv(self, k: Ciphertext, v: Ciphertext) -> tuple[Ciphertext, Ciphertext]:
        """Replicate GQA heads and apply K's RoPE in one plaintext-product basis."""
        ctx = self.ctx
        target = ctx.scale(ctx.chain.next(k.prime_ids))
        p_scale = target * ctx.rho(k.prime_ids) / k.scale
        rope = self.step_plaintext("kv-rope", k.prime_ids, p_scale)
        shifts = self.kv_shifts + [step + ctx.slots // 2 for step in self.kv_shifts]
        k = ctx.rescale(
            ctx.product_groups(ctx.rotations(k, shifts, output_domain="ntt"), [rope]),
            target,
        ).unbind_batch()[0]
        masks = ctx.plaintext(
            ("kv-replication",),
            self.position_materials.kv_masks,
            v.prime_ids,
            target * ctx.rho(v.prime_ids) / v.scale,
        )
        v = ctx.rescale(
            ctx.product_groups(
                ctx.rotations(v, self.kv_shifts, output_domain="ntt"), [masks]
            ),
            target,
        ).unbind_batch()[0]
        return k, v

    def project(
        self, x: Ciphertext, materials: Materials
    ) -> tuple[Ciphertext, Ciphertext, Ciphertext]:
        ctx = self.ctx
        ctx.bound = m = materials.values
        xn = ctx.at(self.norm1(x), ctx.chain[4])
        q = self.rope(self.q_linear(m, xn))
        k, v = self.expand_kv(*ctx.split(self.kv_linear(m, xn)))
        return q, k, v

    def scores(self, q: Ciphertext, keys: Sequence[Ciphertext]) -> Ciphertext:
        ctx = self.ctx
        q = ctx.lane_sum(q, self.token_shifts)
        pages = []
        for p, k in enumerate(keys):
            score = ctx.multiply(q, k)
            score = ctx.lane_sum(score, [-s for s in self.feature_shifts])
            score = ctx.multiply_plaintext(
                ("score-page",), score, lambda: self.page_mask / 2
            )
            pages.append((score, p * self.group_slots))
        score = ctx.refresh([ctx.sum_rotations(pages)])[0]
        invalid = self.step_plaintext(
            "invalid-score", score.prime_ids, score.scale, "coefficient"
        )
        return ctx.engine.add_plaintext(ctx.coef(score), invalid)

    def half_maximum(self, a: Ciphertext, b: Ciphertext, start: Basis) -> Ciphertext:
        ctx, e = self.ctx, self.ctx.engine
        a, b = ctx.at(a, start), ctx.at(b, start)
        p = ctx.polynomial(e.subtract(a, b), self.abs_polynomial, ctx.even)
        mean = ctx.move(e.add(a, b), p.prime_ids, 0.25, p.scale)
        return e.add(ctx.coef(p), ctx.coef(mean))

    def maximum(self, score: Ciphertext, page_count: int) -> Ciphertext:
        ctx = self.ctx
        page_bits = (page_count - 1).bit_length()
        shifts = self.token_shifts + [
            self.group_slots * (1 << j) for j in range(page_bits)
        ]
        x = score
        for j, shift in enumerate(shifts):
            last = j + 1 == len(shifts)
            start = ctx.chain[10 if last else 9]
            a = ctx.at(x, start)
            x = self.half_maximum(a, ctx.rotate(a, -shift), start)
            if last:
                x = ctx.multiply_plaintext(("head-origin",), x, self.head_origin)
                x = ctx.lane_sum(x, self.token_shifts + self.feature_shifts)
            x = ctx.refresh([x])[0]
        return x

    def exponent(self, scores: Ciphertext, maximum: Ciphertext) -> Ciphertext:
        ctx, e = self.ctx, self.ctx.engine
        x = e.subtract(ctx.coef(scores), ctx.coef(maximum))
        x = ctx.polynomial(x, self.exp_polynomial, ctx.recursive)
        for _ in range(4):
            x = ctx.multiply(x, x)
        return x

    def inverse(self, exponentials: Ciphertext, page_count: int) -> Ciphertext:
        ctx, e = self.ctx, self.ctx.engine
        lo, hi = self.denominator_range
        target = ctx.scale(ctx.chain.next(exponentials.prime_ids))
        mask = self.step_plaintext(
            "valid-exp",
            exponentials.prime_ids,
            target * ctx.rho(exponentials.prime_ids) / exponentials.scale,
        )
        total = ctx.rescale(e.multiply_plaintext(ctx.ntt(exponentials), mask), target)
        shifts = self.token_shifts + [
            self.group_slots * (1 << j) for j in range((page_count - 1).bit_length())
        ]
        total = ctx.lane_sum(total, [-s for s in shifts])
        coordinate = ctx.multiply_plaintext(
            ("denominator-coordinate",), total, lambda: self.head_origin / (hi - lo)
        )
        coordinate = ctx.lane_sum(coordinate, self.token_shifts + self.feature_shifts)
        coordinate = e.add_scalar(ctx.coef(coordinate), -(lo / (hi - lo) + 0.5))
        physical = ctx.multiply_plaintext(
            ("denominator-physical",), total, self.head_origin
        )
        physical = ctx.lane_sum(physical, self.feature_shifts)
        coordinate = ctx.refresh([coordinate])[0]
        y = ctx.polynomial(coordinate, self.inv_polynomial, ctx.recursive)
        y2 = ctx.multiply(y, y)
        correction = ctx.multiply(physical, y2)
        lead = ctx.multiply_plaintext(
            ("inverse-lead",),
            ctx.at(y, ctx.chain[ctx.chain.level(correction.prime_ids) + 1]),
            lambda: 2 * self.valid_features,
            correction.scale,
        )
        return e.subtract(ctx.coef(lead), ctx.coef(correction))

    def av(
        self,
        exponentials: Ciphertext,
        values: Sequence[Ciphertext],
        inverse: Ciphertext,
    ) -> Ciphertext:
        ctx, e = self.ctx, self.ctx.engine
        terms = []
        for p, v in enumerate(values):
            score = ctx.rotate(exponentials, -p * self.group_slots)
            score = ctx.multiply_plaintext(("av-page",), score, self.page_mask)
            score = ctx.lane_sum(score, self.feature_shifts)
            terms.append(ctx.multiply(score, v))
        total = terms[0]
        for term in terms[1:]:
            total = e.add(total, term)
        total = ctx.lane_sum(total, [-s for s in self.token_shifts])
        total = ctx.multiply(total, inverse)
        # The inverse is supported only at the output vector's meaningful slots.
        # Cache units bound the weighted average before this refresh.
        return ctx.refresh([total])[0]

    def residual(self, x: Ciphertext, update: Ciphertext, stage: int) -> Ciphertext:
        ctx = self.ctx
        basis = min((x.prime_ids, update.prime_ids), key=ctx.chain.level)
        update = ctx.at(update, basis)
        x = ctx.move(x, basis, scale=update.scale)
        target = ctx.scale(ctx.chain.next(basis))
        p_scale = target * ctx.rho(basis) / update.scale
        mask = self.layout.mask
        pts = ctx.plaintext(
            ("local", "residual", stage),
            lambda: torch.stack(
                [mask, mask * self.units[stage + 1] / (2 * self.units[stage])]
            ),
            basis,
            p_scale,
        )
        total = ctx.product_groups([ctx.ntt(update), ctx.ntt(x)], [pts])
        total = ctx.rescale(total, target).unbind_batch()[0]
        return ctx.refresh([total])[0]

    def attention(
        self,
        x: Ciphertext,
        q: Ciphertext,
        keys: Sequence[Ciphertext],
        values: Sequence[Ciphertext],
        materials: Materials,
    ) -> tuple[Ciphertext, Ciphertext]:
        ctx = self.ctx
        ctx.bound = m = materials.values
        scores = self.scores(q, keys)
        maximum = self.maximum(scores, len(keys))
        exp = self.exponent(scores, maximum)
        inv = self.inverse(exp, len(keys))
        output = self.av(exp, values, inv)
        output = self.out_linear(m, ctx.at(output, ctx.chain[2]))
        h = self.residual(x, output, 0)
        return h, self.ffn_normalization(h)

    def ffn_normalization(self, h: Ciphertext) -> Ciphertext:
        """Prepare the normalized vector or shared inverse-RMS factor consumed by the FFN."""
        if self.norm2.vector_refresh:
            return self.norm2.scalar_factor(h, self.ffn_layout)
        return self.ctx.at(self.norm2(h), self.ctx.chain[4])

    def ffn(
        self, h: Ciphertext, normalization: Ciphertext, materials: Materials
    ) -> Ciphertext:
        r"""Evaluate the gated FFN and refresh its residual sum.

        For the wide RMS interval, $h=uX$ and $r=\sqrt{\ell/(\operatorname{mean}(X^2)+\epsilon)}$. The projection folds $\gamma/(2Ru\sqrt{\ell})$ into both weight matrices. Multiplication by $r$ consumes level 1 and the joint refresh returns $G/R$ and $U/R$ at level 13.
        """
        ctx = self.ctx
        ctx.bound = m = materials.values
        if self.norm2.vector_refresh:
            clean = ctx.multiply_plaintext(
                ("ffn-input-mask",), ctx.at(h, ctx.chain[4]), self.layout.mask
            )
            projected = self.gate_up_linear(m, clean, scale=normalization.scale)
            projected = ctx.multiply(projected, normalization)
            gate, up = ctx.refresh_pairs([projected])
        else:
            gate, up = ctx.split(self.gate_up_linear(m, normalization))
            gate = ctx.multiply_plaintext(("clean-gate",), gate, self.ffn_layout.mask)
            gate = ctx.refresh([gate])[0]
        gate = evaluate_silu(ctx, [gate], [self.silu_polynomial], [self.silu_radius])[0]
        gate = ctx.multiply_plaintext(("clean-silu",), gate, self.ffn_layout.mask)
        product = ctx.multiply(gate, up)
        update = self.down_linear(m, product)
        return self.residual(h, update, 1)


class DecodeHead:
    """Encrypted vector mean square and unnormalized vocabulary logits."""

    def __init__(
        self, ctx: Context, spec: R.Spec, weights: R.Weights[R.Int8Weight], unit: float
    ) -> None:
        self.ctx, self.spec = ctx, spec
        layout = VectorLayout(spec.hidden, spec.hidden, ctx.slots, ctx.device)
        self.layout, self.unit = layout, unit
        self.materials = Materials({})
        self.maps = []
        gamma = weights.norm.to(device=ctx.device, dtype=torch.float64)
        slots = ctx.slots
        for start in range(0, spec.vocab, 2 * slots):
            block = weights.head.select(columns=slice(start, start + 2 * slots))
            padding = 2 * slots - block.values.shape[1]
            values = (
                torch.nn.functional.pad(block.values, (0, padding))
                .reshape(spec.hidden, 2, slots)
                .transpose(1, 2)
            )
            scales = (
                torch.nn.functional.pad(block.scales, (0, padding)).reshape(2, slots).T
            )
            weight = R.Int8Weight(values, scales)
            self.maps.append(
                InterleavedLinear(
                    ctx, f"head-{start}", weight, spec.hidden, slots, input_scale=gamma
                )
            )

    def __call__(self, x: Ciphertext, materials: Materials) -> HeadOutput:
        ctx = self.ctx
        ctx.bound = m = materials.values
        mean_square = self.mean_square(x)
        x = ctx.multiply_plaintext(
            ("head-units",), x, lambda: self.layout.mask / self.unit
        )
        x = ctx.at(x, ctx.chain[4])
        return [linear(m, x) for linear in self.maps], mean_square

    def mean_square(self, x: Ciphertext) -> Ciphertext:
        """Return the mean square of the meaningful hidden entries in true units."""
        ctx = self.ctx
        total = ctx.lane_sum(
            ctx.square_sum([x]),
            [
                -self.layout.stride * (1 << j)
                for j in range(int(math.log2(self.spec.hidden)))
            ],
        )
        total = ctx.multiply_plaintext(
            ("head-mean-square",),
            total,
            lambda: self.layout.mask / (self.spec.hidden * self.unit**2),
        )
        return ctx.at(total, ctx.chain[1])

    def decrypt(self, output: HeadOutput) -> torch.Tensor:
        values, mean_square = output
        parts = []
        for linear, value in zip(self.maps, values):
            z = self.ctx.engine.decrypt_message(
                self.ctx.coef(value), self.ctx.secret_key
            )
            z = linear.output.unpack(z)
            parts.extend([z.real, z.imag])
        numerators = torch.cat(parts)[: self.spec.vocab]
        ms = self.ctx.engine.decrypt_message(
            self.ctx.coef(mean_square), self.ctx.secret_key, is_real=True
        )[0]
        return finish_logits(numerators, ms, self.spec.eps)


class Decode:
    """Server evaluation of an encrypted embedding against an encrypted KV cache.

    ``forward((embedding, cache))`` returns encrypted logits and exposes the new
    cache as ``cache``. The input cache remains usable for replay. A client
    decrypts logits, selects a token and calls ``encrypt_token`` for its next
    request. A single attention-map ciphertext supports up to 1024 tokens.
    """

    def __init__(self, prefill: Decoder) -> None:
        self.ctx, self.engine, self.spec = prefill.ctx, prefill.engine, prefill.spec
        for name in ("project", "attention", "ffn", "head"):
            setattr(
                self,
                name,
                fc.compile(
                    getattr(self, name),
                    engine=self.engine,
                    graph=self.ctx.graph,
                    on_miss="compile",
                ),
            )
        if self.ctx.plaintexts is None:
            self.ctx.plaintexts = PlaintextStream(
                self.ctx, self.ctx.decode_plaintext_bytes, self.ctx.decode_staging_bytes
            )
        self.weights = prefill.weights
        hi = self.ctx.slots // self.spec.heads + 2.0
        self.ranges = replace(prefill.ranges, denominator=(0.125, hi))
        self.packing = CachePacking(self.ctx, self.spec, self.weights)
        inverse = chebyshev(
            lambda x: 1 / (0.125 + (x + 1) * (hi - 0.125) / 2), 255, name="1/D"
        )
        radius = self.ranges.gate_cap
        if prefill.layers[0].norm2.vector_refresh:
            up_bound = math.sqrt(self.spec.hidden) * max(
                float(
                    torch.linalg.vector_norm(
                        w.ln2.double()[:, None] * R.dense(w.w_up), dim=0
                    ).max()
                )
                for w in self.weights.layers
            )
            radius = max(radius, math.ceil(up_bound))
            self.ranges = replace(self.ranges, gate_cap=radius)
        silu = silu_polynomial(radius)
        polynomials = (
            prefill.layers[0].abs_polynomial,
            prefill.layers[0].exp_polynomial,
            inverse,
            silu,
        )
        self.position_materials = PositionMaterials(self.ctx, self.spec)
        self.layers = [
            DecodeLayer(
                self.ctx,
                self.spec,
                w,
                source,
                self.packing,
                units,
                polynomials,
                radius,
                self.position_materials,
            )
            for w, source, units in zip(
                self.weights.layers, prefill.layers, self.packing.units
            )
        ]
        self.head_projection = DecodeHead(
            self.ctx, self.spec, self.weights, self.layers[-1].units[2]
        )
        self.plaintext_h2d_bytes = self.ctx.decode_plaintext_bytes

    def encrypt_token(self, token: int) -> Ciphertext:
        layer = self.layers[0]
        x = (
            self.weights.embed[token].to(device=self.ctx.device, dtype=torch.float64)
            * layer.units[0]
        )
        return self.engine.encrypt_message(
            layer.layout.pack(x),
            cast(PublicKey, self.ctx.public_key),
            basis=self.ctx.refresh_output,
        )

    def prepare(self, request: tuple[Ciphertext, KVCache]) -> HeadOutput:
        previous = knobs.compile_disable
        knobs.compile_disable, self.ctx.generating = True, True
        try:
            for step in range(1, self.packing.tokens):
                self.ctx.key(step, self.ctx.chain[2])
            return self.forward(request)
        finally:
            knobs.compile_disable, self.ctx.generating = previous, False

    def forward(self, request: tuple[Ciphertext, KVCache]) -> HeadOutput:
        x, cache = request
        if cache.length >= self.ctx.slots // self.spec.heads:
            raise ValueError("the attention-map capacity is 1024 tokens")
        position = cache.length
        self.position_materials.set_position(position)
        for layer in self.layers:
            layer.bind_position()
        out = []
        stream = cast(PlaintextStream, self.ctx.plaintexts)
        stream.prefetch(self.layers[0].linears)
        for index, (layer, (keys, values)) in enumerate(zip(self.layers, cache.layers)):
            following = (
                self.layers[index + 1].linears
                if index + 1 < len(self.layers)
                else self.head_projection.maps[:1]
            )
            stream.prefetch(following, (index + 1) % 2)
            with stream.bind(layer.project_linears, layer.project_materials):
                if self.ctx.generating:
                    q, k, v = layer.project(x, layer.project_materials)
                else:
                    q, k, v = self.project(x, layer.project_materials)
            offset = position % self.packing.tokens
            k, v = self.ctx.rotate(k, offset), self.ctx.rotate(v, offset)
            if offset:
                k = self.engine.add(self.ctx.coef(keys[-1]), self.ctx.coef(k))
                v = self.engine.add(self.ctx.coef(values[-1]), self.ctx.coef(v))
                keys, values = [*keys[:-1], k], [*values[:-1], v]
            else:
                keys, values = [*keys, k], [*values, v]
            keys[-1], values[-1] = keys[-1].clone(), values[-1].clone()
            out.append((keys, values))
            with stream.bind(layer.attention_linears, layer.attention_materials):
                if self.ctx.generating:
                    h, normalization = layer.attention(
                        x, q, keys, values, layer.attention_materials
                    )
                else:
                    h, normalization = self.attention(
                        x, q, keys, values, layer.attention_materials
                    )
            with stream.bind(layer.ffn_linears, layer.ffn_materials):
                if self.ctx.generating:
                    x = layer.ffn(h, normalization, layer.ffn_materials)
                else:
                    x = self.ffn(h, normalization, layer.ffn_materials)
        self.cache = KVCache(out, position + 1)
        self.hidden = x
        for index, linear in enumerate(self.head_projection.maps[1:], 1):
            stream.prefetch((linear,), (len(self.layers) + index) % 2)
        with stream.bind(self.head_projection.maps, self.head_projection.materials):
            return self.head(x, self.head_projection.materials)

    def project(
        self, x: Ciphertext, materials: Materials
    ) -> tuple[Ciphertext, Ciphertext, Ciphertext]:
        return self.layers[0].project(x, materials)

    def attention(
        self,
        x: Ciphertext,
        q: Ciphertext,
        keys: Sequence[Ciphertext],
        values: Sequence[Ciphertext],
        materials: Materials,
    ) -> tuple[Ciphertext, Ciphertext]:
        return self.layers[0].attention(x, q, keys, values, materials)

    def ffn(
        self, h: Ciphertext, normalization: Ciphertext, materials: Materials
    ) -> Ciphertext:
        return self.layers[0].ffn(h, normalization, materials)

    def head(self, x: Ciphertext, materials: Materials) -> HeadOutput:
        return self.head_projection(x, materials)

    def decrypt_logits(self, values: HeadOutput) -> torch.Tensor:
        return self.head_projection.decrypt(values)
