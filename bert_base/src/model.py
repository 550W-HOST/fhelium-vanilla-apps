r"""Encrypted BERT-base encoder, pooler and classifier on one 128-token request under CKKS.

**Parameters.** ``slots32768-scale40-levels29-boot13`` ($N=2^{16}$, int32 residues, 40-bit scale) with the ``3/38`` full-slot bootstrap over an encapsulated sparse intermediate secret. Values carry their prime basis and actual scale. Level counts the remaining rescale transitions: the bootstrap maps level 0 (``chain[0]``) to level 13 (``chain[13]``). Each refresh packs two real ciphertexts $a,b$ as $z=a+ib$ ($ib$ is the product with the monomial $X^{N/2}$) and recovers $2a=z+\bar z$ and $2b=-i(z-\bar z)$; producers of refreshed values therefore emit half of the value the consumer expects.

**Packing.** Slot $s=256t+\ell$ holds token $t\in[0,128)$ and lane $\ell\in[0,256)$; $\mathrm{Rot}_k$ follows ``torch.roll(..., shifts=k)``.

- Token-major layout $L_T$: hidden vectors of width $n$ occupy $\lceil n/256\rceil$ ciphertexts, lane $\ell$ of ciphertext $j$ holding feature $256j+\ell$ (three for the residual stream, twelve for the FFN hidden layer, whose features are ordered by GELU input bound).
- Head-wise layout $L_H$ (HALO): $Q$, $K$, $V$ and the attention output occupy four ciphertexts; lane $16h+u$ ($h<12$, $u<16$) of ciphertext $c$ holds feature $64h+16c+u$; lanes $192\ldots255$ are zero.
- Score layout $L_S$: eight ciphertexts; lane $16h+i$ of ciphertext $a$ at token $t$ holds the score of query $t$ and key $(t+16a+i)\bmod 128$ in head $h$.

**Operations.** A linear map between layouts is a block-diagonal sum $y_o=\sum_i\sum_k d^{(io)}_k\odot\mathrm{Rot}_k(x_i)$ over within-token offsets $|k|<256$, evaluated as $y_o=\sum_g\mathrm{Rot}_{Bg}\big(\sum_{i,b}\mathrm{Rot}_{-Bg}(d^{(io)}_{Bg+b})\odot\mathrm{Rot}_b(x_i)\big)$ with baby rotations shared by all outputs and 256-periodic compressed plaintext diagonals. Scores: $P_{a,i}=\sum_c\mathrm{Rot}_{4096a}(Q_c)\,\mathrm{Rot}_{-256i}(K_c)$, then the 16-lane sum of head $h$ is placed in lane $i$ by $S_a=\sum_{\delta}\mathrm{Rot}_{\delta-4096a}\big(\sum_i M_{i,\delta}\odot P_{a,i}\big)$ with one-hot lane masks ($\delta=i-u$). Softmax: row maximum $c$ by a pairwise tournament $\max(a,b)=\tfrac{a+b}2+\tfrac{|a-b|}2$ (three rounds across ciphertexts, four lane rounds), $E=\big(p(S-c)\big)^{32}$ with $p\approx e^{x/32}$ (degree 7, five squarings), denominator $D$ by lane sums, $1/D$ by a Chebyshev initial value and Newton steps $y\leftarrow 2y-Dy^2$. $AV$: lane $i$ of $\mathrm{Rot}_{4096a}(E_a)$ is broadcast to the 16 lanes of each head by masked rotations, multiplied by $\mathrm{Rot}_{-256i}(V_c)$ and summed, and the giant rotation $\mathrm{Rot}_{-4096a}$ completes the token shift. LayerNorm: lane sums give $\mu$ and $\sigma^2$; $\sigma^{-1}$ is a Chebyshev initial value refined by Newton steps $y\leftarrow \tfrac32y-\tfrac12\sigma^2y^3$; the first FFN matrix reads $h$ directly with $\gamma$ and the centering $(h-\mu)A=h(A-\bar A_{\text{rows}})$ folded into its weights, and its output is multiplied by $\sigma^{-1}$. GELU of hidden channel $\ell$ is the Chebyshev interpolant of $\mathrm{GELU}(R_\ell x)$ on $x\in[-1,1]$, $R_\ell$ the channel's input bound, with per-lane coefficients evaluated as plaintext operands (:meth:`Context.lane_chebyshev`); the degree of a hidden ciphertext is $127$ for $R\le34$, $255$ for $R\le64$, and after a refresh $511$ for $R\le128$ or $1023$ otherwise, taking the largest tier among the layers so that all layers share one program.

**FFN refresh.** The first LayerNorm produces $\sigma^{-1}/2$. The wide GELU inputs $g_j=u_j\sigma^{-1}+b_j$ are formed as half-values from the unrefreshed inverse and packed with it for refresh, recovering both at level 13. For the pretrained 12-layer model, $g_{11}$ shares one bootstrap with the inverse, giving 19 bootstraps per layer.

**Shared programs.** All layers run one compiled attention program and one compiled FFN program. Layer weights and polynomial coefficients are prepared batched plaintext arguments. Linear maps pass a grouped plaintext matrix to the native weighted sum; rebinding those arguments selects the current layer.

**Range assumptions** (fixed at design time, :class:`Ranges`): attention scores $|s|\le 40$, LayerNorm input variances in fixed intervals, GELU input bounds per hidden channel from $|x\cdot w+b|\le\sqrt{767}\,\|\gamma\odot w\|_2+|\beta\cdot w+b|$ for LayerNorm outputs $x$, and the same bound, rounded up to a multiple of 8, for the pooler input of $\tanh$ (54.6 for the SST-2 checkpoint).

**Padding.** For a request with $n<128$ real tokens (the token count is public), padded keys receive the score offset $-80$ after the score refresh, so they stay below every valid score in the maximum and in $\exp$; the denominator multiplies $E$ by the key mask and $V$ rows of padded tokens are zeroed.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import cast

import fhelium as fh
import numpy as np
import torch
from fhelium import bootstrap, knobs
from fhelium import compile as fc
from fhelium.algorithms import Arithmetic
from fhelium.algorithms import polynomial as P
from fhelium.algorithms.polynomial._blocked import _plan
from fhelium.eager import Engine
from fhelium.values import (
    Ciphertext,
    CompressedPlaintext,
    EvaluationKeySet,
    Plaintext,
    PolynomialDomain,
    RelinearizationKey,
    RotationKey,
)
from numpy.typing import NDArray

from . import reference as R

type MaterialName = tuple[str | int | float, ...]
type MaterialId = tuple[MaterialName, tuple[int, ...], float, PolynomialDomain]
type PreparedPlaintext = Plaintext | CompressedPlaintext
type Materials = dict[MaterialId, PreparedPlaintext]
type PolynomialPlan = P.BlockedChebyshevPlan | P.EvenChebyshevPlan
type RelinearizationSelection = (
    RelinearizationKey | EvaluationKeySet | Mapping[int, RelinearizationKey]
)

TOKENS, LANES, HEADS, HEAD_LANES, HEAD_CTS = 128, 256, 12, 16, 4
TOKEN_SHIFT = LANES  # one token in slots
GROUP_SHIFT = 16 * LANES  # 16 tokens

COMPONENTS = (
    "layers.attention",
    "layers.ffn",
    "layers.qkv",
    "layers.scores",
    "layers.maximum",
    "layers.exponent",
    "layers.denominator",
    "layers.inverse",
    "layers.av",
    "layers.output",
    "layers.ln1",
    "layers.gelu",
    "layers.ln2",
    "layers.qkv_linear",
    "layers.output_linear",
    "layers.ffn1_linear",
    "layers.ffn2_linear",
    "head",
    "ctx.refresh",
)


@dataclass(frozen=True)
class Ranges:
    """Design-time value ranges (true model units)."""

    score: float = 40.0
    ln1_variance: tuple[float, float] = (2.0**-6, 2.0**2)
    ln2_variance: tuple[float, float] = (2.0**-1, 2.0**11)
    denominator: tuple[float, float] = (0.1, 256.0)


# Padded keys: score offset below the score range (true units); see Layer.scores.
PAD_OFFSET = 80.0

# Message units: residual stream X is stored as X * UNIT_X; scores as s * UNIT_S.
UNIT_X = 1 / 32
UNIT_S = 1 / 160


def token_layout(
    width: int, order: torch.Tensor | None = None, *, device: torch.device | None = None
) -> list[torch.Tensor]:
    features = torch.arange(width, device=device) if order is None else order
    return [
        features[j * LANES : (j + 1) * LANES] for j in range(math.ceil(width / LANES))
    ]


def head_layout(*, device: torch.device) -> list[torch.Tensor]:
    layout = []
    head = torch.arange(HEADS, device=device)[:, None]
    feature = torch.arange(HEAD_LANES, device=device)[None, :]
    for c in range(HEAD_CTS):
        lanes = torch.full((LANES,), -1, dtype=torch.int64, device=device)
        lanes[: HEADS * HEAD_LANES] = (64 * head + 16 * c + feature).reshape(-1)
        layout.append(lanes)
    return layout


def pack(matrix: torch.Tensor, layout: list[torch.Tensor]) -> list[torch.Tensor]:
    """Rows are tokens; return one slot vector per ciphertext."""
    out = []
    for lanes in layout:
        block = matrix.new_zeros((matrix.shape[0], LANES))
        valid = lanes >= 0
        block[:, valid] = matrix[:, lanes[valid]]
        out.append(block.reshape(-1))
    return out


def unpack(
    vectors: list[torch.Tensor], layout: list[torch.Tensor], width: int
) -> torch.Tensor:
    matrix = vectors[0].new_zeros((TOKENS, width))
    for vector, lanes in zip(vectors, layout):
        block = vector.reshape(TOKENS, LANES)
        valid = lanes >= 0
        matrix[:, lanes[valid]] = block[:, valid]
    return matrix


def lane_vector(values: torch.Tensor) -> torch.Tensor:
    """A per-lane vector repeated for every token, as one 256-slot period."""
    return values.to(dtype=torch.float64)


def chebyshev(
    function: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    degree: int,
    interval: tuple[float, float] = (-1.0, 1.0),
    name: str = "p",
    even: bool = False,
) -> P.Polynomial:
    """Chebyshev series in the message coordinate $x\\in[-1,1]$ interpolating ``function`` on ``interval``."""
    lo, hi = interval
    nodes = np.cos(np.pi * (np.arange(degree + 1) + 0.5) / (degree + 1))
    x = lo + (nodes + 1) * (hi - lo) / 2
    coefficients = np.polynomial.chebyshev.Chebyshev.fit(
        x, function(x), degree, domain=[-1, 1]
    ).coef
    if even:
        coefficients[1::2] = 0.0
    return P.Polynomial("chebyshev", tuple(coefficients), name=name)


class LaneChebyshevPlan:
    r"""Evaluate per-lane Chebyshev coefficients with a shared blocked basis.

    The plan supplies its layer-specific coefficient plaintexts through Context and uses the polynomial preparation interface for scalar constants and keys.
    """

    def __init__(
        self, ctx: Context, key: MaterialName, coefficients: torch.Tensor
    ) -> None:
        self.ctx, self.key = ctx, key
        degree = coefficients.shape[0] - 1
        schedule = _plan(P.Polynomial("chebyshev", (1.0,) * (degree + 1)), None)
        m = schedule.baby_step
        count = degree // m
        work = coefficients.clone()
        blocks = work.new_zeros((count + 1, m, work.shape[1]))
        for n in range(degree, m - 1, -1):
            j, i = divmod(n, m)
            if i:  # T_{jm+i} = 2 T_{jm} T_i - T_{jm-i}
                blocks[j, i] += 2 * work[n]
                work[j * m - i] -= work[n]
            else:
                blocks[j, 0] += work[n]
            work[n] = 0.0
        blocks[0] = work[:m]
        self.schedule, self.blocks = schedule, blocks

    def consumed_levels(self, polynomial: P.Polynomial) -> int:
        return self.schedule.consumed_levels

    def evaluate(
        self,
        arithmetic: Arithmetic,
        x: Ciphertext,
        polynomial: P.Polynomial,
        *,
        relinearization_key: RelinearizationSelection,
    ) -> Ciphertext:
        ctx, key = self.ctx, self.key
        e, schedule, blocks = ctx.engine, self.schedule, self.blocks
        m, levels = schedule.baby_step, schedule.consumed_levels
        count = len(blocks) - 1
        final = arithmetic.level(x) - levels
        target = ctx.scale(ctx.chain[final])
        ops = arithmetic.for_input(x, levels - 1)
        values, advanced = {1: ctx.ntt(x)}, {}

        def at_level(index: int, level: int) -> Ciphertext:
            value = values[index]
            while ops.level(value) > level:
                next_level = ops.level(value) - 1
                if (index, next_level) not in advanced:
                    advanced[(index, next_level)] = ops.consume_level(value)
                value = advanced[(index, next_level)]
            return value

        for n, _ in schedule.basis_consumed_levels:
            if n == 1:
                continue
            left, right = n // 2, n // 2 + n % 2
            level = min(ops.level(values[left]), ops.level(values[right]))
            product = ops.multiply_relinearize_rescale(
                at_level(left, level),
                at_level(right, level),
                relinearization_key=relinearization_key,
            )
            doubled = e.add(product, product)
            values[n] = (
                e.subtract(doubled, at_level(1, ops.level(doubled)))
                if n % 2
                else ops.add_scalar(doubled, -1.0)
            )
        babies = [
            ctx.ntt(e.mod_switch(values[k], ctx.chain[final + 2])) for k in range(1, m)
        ]
        # The multiply-accumulate needs equal term scales: babies are relabeled at one scale S and coefficient k is multiplied by S / S_k.
        common = babies[-1].scale
        relabel = tuple(common / b.scale for b in babies)
        babies = [e.reinterpret_at_scale(b, common) for b in babies]
        giants = {j: ctx.ntt(at_level(j * m, final + 1)) for j in range(1, count + 1)}
        giant_scale = giants[1].scale
        reference = ops.target_scales[final + 2]
        preferred = (
            target
            * ctx.rho(ctx.chain[final + 1])
            / giant_scale
            * ctx.rho(ctx.chain[final + 2])
            / reference
        )
        plain_scale = reference * preferred / common
        product_scale = common * plain_scale
        factor = target / (
            product_scale
            / ctx.rho(ctx.chain[final + 2])
            * giant_scale
            / ctx.rho(ctx.chain[final + 1])
        )
        weights = ctx.plaintext(
            key + ("c",),
            lambda: (
                blocks[:, 1:]
                * (
                    factor
                    * torch.tensor(relabel, dtype=torch.float64, device=ctx.device)
                )[None, :, None]
            ),
            ctx.chain[final + 2],
            plain_scale,
        )
        block = e.rescale(ctx.product_groups(babies, weights))
        constants = ctx.plaintext(
            key + ("c0",),
            lambda: blocks[:, 0] * factor,
            block.prime_ids,
            block.scale,
            block.polynomial_domain,
        )
        # Select the group axis before broadcasting each constant over request batches.
        parts = [
            ctx.ntt(e.add_plaintext(b, c))
            for b, c in zip(block.unbind_batch(), constants.unbind_batch())
        ]
        one = ctx.plaintext(
            ("one",),
            lambda: torch.ones(LANES, dtype=torch.float64, device=ctx.device),
            parts[0].prime_ids,
            giant_scale,
        )
        zero = e.multiply_plaintext(parts[0], one)
        pending = e.multiply(parts[1], giants[1])
        for j in range(2, count + 1):
            pending = e.add(pending, e.multiply(parts[j], giants[j]))
        y = e.add(
            ops.relinearize(
                pending, relinearization_key, rescale=True, output_domain="ntt"
            ),
            e.rescale(zero),
        )
        return e.reinterpret_at_scale(y, target)


class Context:
    """Engine, keys, cached plaintexts and the arithmetic helpers shared by all components."""

    prepared: bootstrap.PreparedBootstrap
    valid: int
    token_mask: torch.Tensor
    key_mask: torch.Tensor
    score_offset: list[torch.Tensor]

    def __init__(
        self, device: str | torch.device, intermediate_weight: int = 48
    ) -> None:
        self.device = torch.device(device)
        self.engine = Engine(
            parameters=fh.CkksParameters.parse(
                fh.Preset.slots32768_scale40_levels29_boot13
            ),
            allow_automatic_key_generation=False,
        )
        e = self.engine
        self.chain = e.parameters.chain
        self.slots, self.ring = e.num_slots, e.ring_dimension
        self.plan = bootstrap.plan(e, "3/38", intermediate_weight=intermediate_weight)
        self.secret_key = e.create_secret_key(device=self.device)
        self.public_key = e.create_public_key(self.secret_key)
        self.cache: Materials = {}
        self.mask_buffers: Materials = {}
        self.rotation_keys: dict[tuple[int, tuple[int, ...]], RotationKey] = {}
        self.materials: Materials = {}
        self.polynomials: dict[
            tuple[
                P.Polynomial,
                PolynomialPlan,
                tuple[int, ...],
                float,
                PolynomialDomain,
                float,
            ],
            P.PreparedPolynomial,
        ] = {}
        self.lane_polynomials: dict[MaterialId, P.PreparedPolynomial] = {}
        self.generating = False
        self.set_valid(TOKENS)
        self.refresh_source_basis = self.plan.source_basis
        self.refresh_output_basis = self.plan.output_basis
        # The boot13 chain is not nested over the application bases, which RecursiveChebyshevPlan requires.
        self.recursive = P.BlockedChebyshevPlan()
        self.even = P.EvenChebyshevPlan(P.BlockedChebyshevPlan())

    def set_valid(self, valid: int) -> None:
        """Masks of a request whose first ``valid`` tokens are real (the token count is public)."""
        self.valid = int(valid)
        t = torch.arange(TOKENS, device=self.device)[:, None]
        lane = torch.arange(LANES, device=self.device)[None, :]
        used = lane < HEADS * HEAD_LANES
        self.token_mask = (
            ((t < valid) & used).expand(TOKENS, LANES).to(torch.float64).reshape(-1)
        )
        # Key validity per score ciphertext a (lane 16h+i of token t holds key t+16a+i); unused lanes count as valid.
        keys = [
            ((t + HEAD_LANES * a + lane % HEAD_LANES) % TOKENS < valid) | ~used
            for a in range(TOKENS // HEAD_LANES)
        ]
        self.key_mask = torch.stack([k.to(torch.float64).reshape(-1) for k in keys])
        self.score_offset = [-PAD_OFFSET * UNIT_S * (1.0 - k) for k in self.key_mask]
        messages: dict[MaterialName, torch.Tensor] = {
            ("valid", "tokens"): self.token_mask,
            ("valid", "keys"): self.key_mask[None, :],
        }
        messages.update(
            {
                ("valid", "score-offset", a): offset
                for a, offset in enumerate(self.score_offset)
            }
        )
        if valid == TOKENS:
            return
        for (key, basis, scale, domain), buffer in self.mask_buffers.items():
            encoded = self._encode(
                (key[0], self.valid, *key[1:]), messages[key], basis, scale, domain
            )
            buffer_data = cast(torch.Tensor, buffer.data)
            encoded_data = cast(torch.Tensor, encoded.data)
            buffer_data.copy_(encoded_data)

    def scale(self, basis: tuple[int, ...]) -> float:
        return self.chain.scale(basis)

    def rho(self, basis: tuple[int, ...]) -> float:
        return float(self.engine.parameters.rescale_divisor(basis))

    # keys and bootstrap ------------------------------------------------------
    def create_keys(self) -> None:
        e, sk = self.engine, self.secret_key
        e.keys.update(bootstrap.create_evaluation_keys(e, self.plan, sk))
        for basis in reversed(
            self.chain.bases[1 : self.chain.level(self.refresh_output_basis) + 1]
        ):
            e.keys.add(
                e.create_relinearization_key(sk, source_basis=basis, device=self.device)
            )
        e.keys.add(
            e.create_conjugation_key(
                sk, source_basis=self.refresh_output_basis, device=self.device
            )
        )

    def prepare_bootstrap(self) -> None:
        like = self.engine.encrypt_message(
            torch.zeros(self.slots, dtype=torch.float64, device=self.device),
            self.public_key,
            basis=self.refresh_source_basis,
        )
        self.prepared = bootstrap.prepare(self.engine, self.plan, like)

    # plaintexts ----------------------------------------------------------------
    @staticmethod
    def material_key(
        key: MaterialName,
        basis: tuple[int, ...],
        scale: float,
        domain: PolynomialDomain,
    ) -> MaterialId:
        """Name program parameters independently of the layer and token count."""
        head = key[0]
        if isinstance(head, str) and head.startswith("layer"):
            key = (head.partition(".")[2],) + tuple(key[1:])
        elif head == "valid":
            key = (head,) + tuple(key[2:])
        return (key, basis, scale, domain)

    def plaintext(
        self,
        key: MaterialName,
        message: Callable[[], torch.Tensor],
        basis: tuple[int, ...],
        scale: float,
        domain: PolynomialDomain = "ntt",
    ) -> PreparedPlaintext:
        """Prepared plaintext, recorded during preparation and supplied as a program argument during inference."""
        identity = self.material_key(key, basis, scale, domain)
        if self.generating:
            value = self._encode(key, message(), basis, scale, domain)
            if key[0] == "valid":
                if identity not in self.mask_buffers:
                    self.mask_buffers[identity] = value.clone()
                value = self.mask_buffers[identity]
            self.materials[identity] = value
            return value
        return self.materials[identity]

    def _encode(
        self,
        key: MaterialName,
        message: torch.Tensor,
        basis: tuple[int, ...],
        scale: float,
        domain: PolynomialDomain = "ntt",
    ) -> PreparedPlaintext:
        entry = self.cache.get((key, basis, scale, domain))
        if entry is None:
            tensor = message
            if (
                tensor.shape[-1] == self.slots
            ):  # token-dependent message: ordinary encoding
                encoded = self.engine.encode(
                    tensor, basis=basis, scale=scale, device=self.device
                )
                entry = (
                    self.engine.prepare_plaintext_for_multiplication(encoded)
                    if domain == "ntt"
                    else self.engine.prepare_plaintext_for_addition(
                        encoded, polynomial_domain=domain
                    )
                )
            else:
                entry = self.engine.prepare_compressed_plaintext(
                    tensor,
                    basis=basis,
                    scale=scale,
                    polynomial_domain=domain,
                    device=self.device,
                )
            self.cache[(key, basis, scale, domain)] = entry
        return entry

    def product_groups(
        self, terms: list[Ciphertext], rows: PreparedPlaintext
    ) -> Ciphertext:
        """Native grouped weighted sum over a prepared [groups, terms] plaintext batch."""
        return self.engine.sum_plaintext_product_groups(terms, rows.unbind_batch())

    # domain, basis and scale helpers -------------------------------------------
    def ntt(self, x: Ciphertext) -> Ciphertext:
        return (
            x
            if x.polynomial_domain == "ntt"
            else self.engine.coefficient_domain_to_ntt_domain(x)
        )

    def coef(self, x: Ciphertext) -> Ciphertext:
        return (
            x
            if x.polynomial_domain == "coefficient"
            else self.engine.ntt_domain_to_coefficient_domain(x)
        )

    def at(self, x: Ciphertext, basis: tuple[int, ...]) -> Ciphertext:
        return x if x.prime_ids == basis else self.engine.mod_switch(x, basis)

    def settle(self, x: Ciphertext, scale: float) -> Ciphertext:
        if x.scale != scale:
            assert abs(x.scale / scale - 1) < 1e-9, (x.scale, scale)
            x = self.engine.reinterpret_at_scale(x, scale)
        return x

    def move(
        self,
        x: Ciphertext,
        basis: tuple[int, ...],
        factor: float = 1.0,
        scale: float | None = None,
    ) -> Ciphertext:
        """Scale the message by ``factor`` and rescale from the preceding chain basis to ``basis`` at the requested scale."""
        x = self.at(x, self.chain[self.chain.level(basis) + 1])
        target = self.scale(basis) if scale is None else scale
        output = self.multiply_plaintext(
            ("scale-factor", factor),
            x,
            lambda: torch.tensor([factor], dtype=torch.float64, device=self.device),
            scale=target,
        )
        return self.coef(output) if x.polynomial_domain == "coefficient" else output

    def rescale(self, x: Ciphertext, scale: float | None = None) -> Ciphertext:
        x = self.engine.rescale(x)
        return x if scale is None else self.settle(x, scale)

    def multiply(
        self, a: Ciphertext, b: Ciphertext, scale: float | None = None
    ) -> Ciphertext:
        """Ciphertext product, relinearized and rescaled once."""
        basis = self.chain[
            min(self.chain.level(a.prime_ids), self.chain.level(b.prime_ids))
        ]
        y = self.engine.relinearize(
            self.engine.multiply(
                self.ntt(self.at(a, basis)), self.ntt(self.at(b, basis))
            ),
            rescale=True,
            output_domain="ntt",
        )
        return y if scale is None else self.settle(y, scale)

    def square_sum(self, xs: list[Ciphertext]) -> Ciphertext:
        """$\\sum_j x_j^2$, relinearized and rescaled once."""
        e = self.engine
        first = self.ntt(xs[0])
        total = e.multiply(first, first)
        for x in xs[1:]:
            n = self.ntt(x)
            total = e.add(total, e.multiply(n, n))
        return e.relinearize(total, rescale=True, output_domain="ntt")

    def multiply_plaintext(
        self,
        key: MaterialName,
        x: Ciphertext,
        message: Callable[[], torch.Tensor],
        scale: float | None = None,
    ) -> Ciphertext:
        """``x * message`` (one period or full slots), rescaled to ``scale``."""
        basis = x.prime_ids
        target = self.scale(self.chain.next(basis)) if scale is None else scale
        pt = self.plaintext(key, message, basis, target * self.rho(basis) / x.scale)
        return self.rescale(self.engine.multiply_plaintext(self.ntt(x), pt), target)

    def add_plaintext(
        self, key: MaterialName, x: Ciphertext, message: Callable[[], torch.Tensor]
    ) -> Ciphertext:
        pt = self.plaintext(key, message, x.prime_ids, x.scale, x.polynomial_domain)
        return self.engine.add_plaintext(x, pt)

    def key(self, step: int, basis: tuple[int, ...]) -> RotationKey:
        """Rotation key for ``step`` and the source prime basis, generated only during preparation."""
        entry = self.rotation_keys.get((step, basis))
        if entry is None:
            if not self.generating:
                raise KeyError(f"no rotation key for step {step} on basis {basis}")
            entry = self.engine.create_rotation_key(
                step, self.secret_key, source_basis=basis, device=self.device
            )
            self.engine.keys.add(entry)
            self.rotation_keys[(step, basis)] = entry
        return entry

    def rotate(self, x: Ciphertext, step: int) -> Ciphertext:
        step %= self.slots
        return (
            x
            if step == 0
            else self.engine.rotate_with_key(self.coef(x), self.key(step, x.prime_ids))
        )

    def rotations(self, x: Ciphertext, steps: Sequence[int]) -> list[Ciphertext]:
        """``[Rot_s(x) for s in steps]`` with one hoisted key-switch preparation."""
        x = self.coef(x)
        nonzero = [s % self.slots for s in steps if s % self.slots]
        keys = [self.key(s, x.prime_ids) for s in nonzero]
        rotated = (
            iter(self.engine.rotate_many_with_keys(x, keys)) if nonzero else iter(())
        )
        return [x if s % self.slots == 0 else next(rotated) for s in steps]

    def lane_sum(self, x: Ciphertext, shifts: Sequence[int]) -> Ciphertext:
        """Lane 0 of each block receives the sum of the following lanes (shifts are negative powers of two)."""
        for shift in shifts:
            x = self.engine.add(self.coef(x), self.rotate(x, shift))
        return x

    def polynomial(
        self,
        x: Ciphertext,
        p: P.Polynomial,
        plan: PolynomialPlan,
        scale: float | None = None,
    ) -> Ciphertext:
        """Evaluate the polynomial at the requested output scale."""
        target = (
            self.scale(
                self.chain[self.chain.level(x.prime_ids) - plan.consumed_levels(p)]
            )
            if scale is None
            else scale
        )
        identity = (p, plan, x.prime_ids, x.scale, x.polynomial_domain, target)
        if self.generating and identity not in self.polynomials:
            self.polynomials[identity] = P.prepare(
                self.engine, x, p, plan, keys=self.engine.keys, output_scale=target
            )
        return P.evaluate(self.engine, x, prepared=self.polynomials[identity])

    def lane_chebyshev(
        self, x: Ciphertext, key: MaterialName, coefficients: torch.Tensor
    ) -> Ciphertext:
        r"""Evaluate $\sum_k c_k\odot T_k(x)$ using prepared scalar and per-lane coefficients."""
        identity = (key, x.prime_ids, x.scale, x.polynomial_domain)
        if self.generating and identity not in self.lane_polynomials:
            selected = LaneChebyshevPlan(self, key, coefficients)
            p = P.Polynomial("chebyshev", (1.0,) * len(coefficients))
            self.lane_polynomials[identity] = P.prepare(
                self.engine,
                x,
                p,
                selected,
                keys=self.engine.keys,
                output_scale=self.scale(
                    self.chain[
                        self.chain.level(x.prime_ids) - selected.consumed_levels(p)
                    ]
                ),
            )
        return P.evaluate(self.engine, x, prepared=self.lane_polynomials[identity])

    def refresh(self, values: list[Ciphertext]) -> list[Ciphertext]:
        """Refresh real ciphertexts, two per bootstrap, returning twice each message on the bootstrap output basis."""
        e, half = self.engine, self.ring // 2
        out = []
        for index in range(0, len(values), 2):
            pair = [
                self.coef(self.to_refresh_basis(v)) for v in values[index : index + 2]
            ]
            z = (
                pair[0]
                if len(pair) == 1
                else e.add(pair[0], e.multiply_by_monomial(pair[1], half))
            )
            r = self.prepared(z)
            conjugate = e.conjugate(r)
            out.append(e.add(r, conjugate))
            if len(pair) == 2:
                out.append(e.multiply_by_monomial(e.subtract(r, conjugate), 3 * half))
        return out

    def to_refresh_basis(self, x: Ciphertext) -> Ciphertext:
        if x.prime_ids == self.refresh_source_basis:
            return self.settle(x, self.scale(self.refresh_source_basis))
        return self.move(x, self.refresh_source_basis)


class Linear:
    """Block-diagonal BSGS map between packed layouts; see the module docstring."""

    def __init__(
        self,
        ctx: Context,
        name: str,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        inputs: list[torch.Tensor],
        outputs: list[torch.Tensor],
        *,
        baby: int,
    ) -> None:
        self.ctx, self.name, self.baby = ctx, name, baby
        self.giants = list(range(-(LANES // baby), LANES // baby))
        self.inputs, self.outputs = len(inputs), len(outputs)
        f = torch.arange(LANES, device=ctx.device)
        babies = torch.arange(baby, device=ctx.device)[:, None]
        input_lanes = torch.stack(inputs)
        rows = []
        for o, out_lanes in enumerate(outputs):
            for g in self.giants:
                src = f[None, :] - (baby * g + babies)
                inside = (src >= 0) & (src < LANES)
                fi = input_lanes[:, src.clamp(0, LANES - 1)]
                fo = out_lanes[None, None, :]
                valid = inside[None, :, :] & (fi >= 0) & (fo >= 0)
                if bool(valid.any()):
                    block = torch.where(
                        valid, weight[fi.clamp_min(0), fo.clamp_min(0)], 0.0
                    )
                    block = torch.roll(block, -baby * g, dims=-1)
                    rows.append((o, g, block.reshape(self.inputs * baby, LANES)))
        self.rows = [(o, g) for o, g, _ in rows]
        self.weights = torch.stack([block for _, _, block in rows])
        self.bias = (
            None
            if bias is None
            else [
                torch.where(lanes >= 0, bias[lanes.clamp_min(0)], 0.0)
                for lanes in outputs
            ]
        )

    def __call__(
        self, xs: list[Ciphertext], scale: float | None = None
    ) -> list[Ciphertext]:
        ctx, e = self.ctx, self.ctx.engine
        basis = xs[0].prime_ids
        target = ctx.scale(ctx.chain.next(basis)) if scale is None else scale
        p_scale = target * ctx.rho(basis) / xs[0].scale
        babies = []
        for x in xs:
            babies.extend(ctx.ntt(r) for r in ctx.rotations(x, range(self.baby)))
        groups = ctx.plaintext(
            (self.name, "weights"), lambda: self.weights, basis, p_scale
        )
        accumulated = ctx.rescale(ctx.product_groups(babies, groups), target)
        accumulated = ctx.coef(accumulated).unbind_batch()
        outputs: list[Ciphertext] = []
        # Rows are grouped by output ciphertext.
        for (o, g), value in zip(self.rows, accumulated):
            term = ctx.rotate(value, self.baby * g)
            if o == len(outputs):
                outputs.append(term)
            else:
                outputs[o] = e.add(outputs[o], term)
        if self.bias is not None:
            outputs = [
                ctx.add_plaintext((self.name, "bias", o), y, lambda: b)
                for o, (y, b) in enumerate(zip(outputs, self.bias))
            ]
        return outputs


def linear_bounds(
    g: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Per-channel bound from the LayerNorm gain and shift and linear weights."""
    g, b, w, bias = (t.to(device=device, dtype=torch.float64) for t in (g, b, w, bias))
    return (
        math.sqrt(767) * torch.linalg.vector_norm(g[:, None] * w, dim=0)
        + (b @ w + bias).abs()
    )


def gelu_bounds(layer: R.Layer, *, device: torch.device) -> torch.Tensor:
    return linear_bounds(layer.ln1_g, layer.ln1_b, layer.w1, layer.b1, device=device)


def gelu_tier(radius: float) -> int:
    """Chebyshev degree for GELU on [-R, R]."""
    return (
        127 if radius <= 34 else 255 if radius <= 64 else 511 if radius <= 128 else 1023
    )


def gelu_coefficients(radius: torch.Tensor, degree: int) -> torch.Tensor:
    """Per-channel Chebyshev interpolation of GELU(R*x)."""
    n = degree + 1
    angles = (
        math.pi * (torch.arange(n, dtype=torch.float64, device=radius.device) + 0.5) / n
    )
    values = R.gelu(torch.cos(angles)[:, None] * radius[None, :])
    basis = torch.cos(
        torch.outer(torch.arange(n, dtype=torch.float64, device=radius.device), angles)
    ) * (2.0 / n)
    basis[0] /= 2
    return basis @ values


class Layer:
    program: BertBase
    ffn_materials: Materials
    transpose_masks: torch.Tensor
    broadcast_masks: torch.Tensor
    lane0: torch.Tensor
    token_lane0: torch.Tensor
    deltas: list[int]
    abs_polynomial: P.Polynomial
    exp_polynomial: P.Polynomial
    inv_polynomial: P.Polynomial
    isqrt1: P.Polynomial
    isqrt2: P.Polynomial
    d_range: tuple[float, float]
    v1: tuple[float, float]
    v2: tuple[float, float]

    def __init__(
        self,
        ctx: Context,
        index: int,
        w: R.Layer,
        ranges: Ranges,
        gelu_degree: list[int],
    ) -> None:
        self.ctx, self.index, self.ranges = ctx, index, ranges
        self.attention_materials: dict[bool, Materials] = {}

        def n(t: torch.Tensor) -> torch.Tensor:
            return t.to(device=self.ctx.device, dtype=torch.float64)

        tl, hl = (
            token_layout(R.HIDDEN, device=ctx.device),
            head_layout(device=ctx.device),
        )
        name = f"layer{index}"
        # Q is divided by sqrt(64); Q, K, V in true units from X stored as X * UNIT_X.
        qkv_weight = torch.cat([n(w.wq) / 8, n(w.wk), n(w.wv)], dim=1) / UNIT_X
        qkv_bias = torch.cat([n(w.bq) / 8, n(w.bk), n(w.bv)])
        qkv_layout = [
            torch.where(lanes >= 0, lanes + 768 * part, -1)
            for part in range(3)
            for lanes in hl
        ]
        self.qkv_linear = Linear(
            ctx, name + ".qkv", qkv_weight, qkv_bias, tl, qkv_layout, baby=64
        )
        # Attention output O / D (true units) -> residual units; the residual sum is halved for its refresh.
        self.out_scale = UNIT_X / 2
        self.output_linear = Linear(
            ctx,
            name + ".out",
            n(w.wo) * self.out_scale / self.inverse_unit,
            n(w.bo) * self.out_scale,
            hl,
            tl,
            baby=64,
        )
        # FFN: hidden channels sorted by GELU input bound; each channel is normalized by its own bound.
        radius = gelu_bounds(w, device=ctx.device)
        hidden = self.hidden = token_layout(R.FFN, torch.argsort(radius))
        self.gelu_radius = radius
        g1, b1 = n(w.ln1_g), n(w.ln1_b)
        # c1 = (h - mu) in units UNIT_X; sigma^{-1} refreshed in true units.
        # FFN1 reads h directly: centering over the 768 inputs is folded into the weights, (h - mu) A = h (A - mean_rows(A)).
        a1 = (g1[:, None] * n(w.w1)) / radius / UNIT_X
        self.ffn1_linear = Linear(
            ctx,
            name + ".ffn1",
            a1 - a1.mean(0, keepdim=True),
            None,
            tl,
            hidden,
            baby=64,
        )
        self.ffn1_bias = [
            torch.where(lanes >= 0, ((b1 @ n(w.w1) + n(w.b1)) / radius)[lanes], 0.0)
            for lanes in hidden
        ]
        # Degrees per hidden ciphertext are common to all layers (the model-wide maximum tier); inputs of degree >= 511 are refreshed first.
        self.gelu_degree = gelu_degree
        self.gelu_input_bases = [
            ctx.chain[
                2
                + _plan(
                    P.Polynomial("chebyshev", (1.0,) * (degree + 1)), None
                ).consumed_levels
            ]
            for degree in gelu_degree
        ]
        self.gelu_coefficients = [
            gelu_coefficients(radius[lanes], d) for lanes, d in zip(hidden, gelu_degree)
        ]
        # h2 is formed centered over its 768 features: c2 = y1 - mean(y1) + FFN2 with centered columns.
        # Units: c2 carries UNIT_Y with UNIT_Y^2 = kappa2 / (2 * 768), so that the lane sum of c2^2 is half of kappa2 * var.
        lo2, hi2 = ranges.ln2_variance
        self.unit_y = math.sqrt(2 / (hi2 - lo2) / (2 * R.HIDDEN))
        w2, b2 = n(w.w2), n(w.b2)
        self.ffn2_linear = Linear(
            ctx,
            name + ".ffn2",
            (w2 - w2.mean(1, keepdim=True)) * self.unit_y,
            (b2 - b2.mean()) * self.unit_y,
            hidden,
            tl,
            baby=16,
        )
        self.g1 = [lane_vector(g1[lanes]) for lanes in tl]
        self.b1 = [lane_vector((b1 - b1.mean())[lanes] * self.unit_y) for lanes in tl]
        g2 = n(w.ln2_g)
        broadcast = torch.zeros((1, R.HIDDEN), dtype=torch.float64, device=ctx.device)
        broadcast[0] = g2 * UNIT_X / (2 * self.unit_y)
        self.ln2_broadcast = Linear(
            ctx,
            name + ".ln2-gamma",
            broadcast,
            None,
            [torch.tensor([0] + [-1] * (LANES - 1), device=ctx.device)],
            tl,
            baby=16,
        )
        self.b2 = [lane_vector(n(w.ln2_b)[lanes] * UNIT_X / 2) for lanes in tl]
        self.name = name
        self._polynomials(ranges)
        self._masks()

    inverse_unit = 1.0

    def _polynomials(self, ranges: Ranges) -> None:
        # |d|/4 for the tournament (d in units UNIT_S).
        self.abs_polynomial = chebyshev(
            lambda x: np.abs(x) / 4, 128, name="abs/4", even=True
        )
        # exp: E = p(t)^32, p(t) ~ exp(t / (32 UNIT_S)) for t = (s - c) UNIT_S.
        self.exp_polynomial = chebyshev(
            lambda t: np.exp(t / (32 * UNIT_S)),
            7,
            (-(2 * ranges.score) * UNIT_S - 0.05, 0.08),
            name="exp/32",
        )
        lo, hi = ranges.denominator
        self.d_range = (lo, hi)
        self.inv_polynomial = chebyshev(
            lambda x: 1 / (lo + (x + 1) * (hi - lo) / 2), 127, name="1/D"
        )
        lo1, hi1 = ranges.ln1_variance
        lo2, hi2 = ranges.ln2_variance
        self.v1, self.v2 = (lo1, hi1), (lo2, hi2)
        self.isqrt1 = chebyshev(
            lambda x: (lo1 + (x + 1) * (hi1 - lo1) / 2) ** -0.5, 63, name="isqrt1"
        )
        self.isqrt2 = chebyshev(
            lambda x: (lo2 + (x + 1) * (hi2 - lo2) / 2) ** -0.5, 63, name="isqrt2"
        )

    def _masks(self) -> None:
        lane = torch.arange(LANES, device=self.ctx.device)
        u, used = lane % HEAD_LANES, lane < HEADS * HEAD_LANES
        self.deltas = list(range(-(HEAD_LANES - 1), HEAD_LANES))
        d = torch.tensor(self.deltas, device=self.ctx.device)
        i = torch.arange(HEAD_LANES, device=self.ctx.device)
        self.transpose_masks = (
            (u[None, None, :] == i[None, :, None] - d[:, None, None]) & used
        ).to(torch.float64) * (UNIT_S / 2)
        self.broadcast_masks = (
            (u[None, None, :] - d[None, :, None] == i[:, None, None]) & used
        ).to(torch.float64)
        self.lane0 = (u == 0).to(torch.float64)
        self.token_lane0 = (lane == 0).to(torch.float64)

    # attention -----------------------------------------------------------------
    def attention(self, x: list[Ciphertext]) -> list[Ciphertext]:
        """Attention with this layer's prepared plaintext arguments."""
        padded = self.ctx.valid < TOKENS
        if self.ctx.generating:
            self.ctx.materials = {}
            output = self.attention_body(x, padded)
            self.attention_materials[padded] = self.ctx.materials
            return output
        return self.program.attention_program(
            x, self.attention_materials[padded], padded
        )

    def attention_body(self, x: list[Ciphertext], padded: bool) -> list[Ciphertext]:
        q, k, v = self.qkv(x, padded)
        s = self.scores(q, k, padded)
        c = self.maximum(s)
        e = self.exponent(s, c)
        d = self.denominator(e, padded)
        inv = self.inverse(d)
        o = self.av(e, v)
        return self.output(x, o, inv)

    def qkv(
        self, x: list[Ciphertext], padded: bool
    ) -> tuple[list[Ciphertext], list[Ciphertext], list[Ciphertext]]:
        ctx = self.ctx
        if not padded:
            y = self.qkv_linear([ctx.at(xi, ctx.chain[4]) for xi in x])
            return y[0:4], y[4:8], y[8:12]
        # Padded request: V rows of padded tokens are zeroed, one level earlier.
        y = self.qkv_linear([ctx.at(xi, ctx.chain[5]) for xi in x])
        v = [
            ctx.multiply_plaintext(
                ("valid", ctx.valid, "tokens"), vj, lambda: ctx.token_mask
            )
            for vj in y[8:12]
        ]
        return y[0:4], y[4:8], v

    def scores(
        self, q: list[Ciphertext], k: list[Ciphertext], padded: bool
    ) -> list[Ciphertext]:
        ctx, e = self.ctx, self.ctx.engine
        q = [ctx.at(t, ctx.chain[2]) for t in q]
        k = [ctx.at(t, ctx.chain[2]) for t in k]
        kb = [
            [
                ctx.ntt(r)
                for r in ctx.rotations(
                    kc, [-TOKEN_SHIFT * i for i in range(HEAD_LANES)]
                )
            ]
            for kc in k
        ]
        qg = [[ctx.ntt(ctx.rotate(qc, GROUP_SHIFT * a)) for a in range(8)] for qc in q]
        out = []
        for a in range(8):
            products = []
            for i in range(HEAD_LANES):
                total = e.multiply(qg[0][a], kb[0][i])
                for c in range(1, HEAD_CTS):
                    total = e.add(total, e.multiply(qg[c][a], kb[c][i]))
                products.append(e.relinearize(total, rescale=True, output_domain="ntt"))
            basis = products[0].prime_ids
            target = ctx.scale(ctx.chain.next(basis))
            p_scale = target * ctx.rho(basis) / products[0].scale
            masks = ctx.plaintext(
                ("transpose",), lambda: self.transpose_masks, basis, p_scale
            )
            rows = ctx.coef(
                ctx.rescale(ctx.product_groups(products, masks), target)
            ).unbind_batch()
            total = ctx.rotate(rows[0], self.deltas[0] - GROUP_SHIFT * a)
            for d, row in zip(self.deltas[1:], rows[1:]):
                total = e.add(total, ctx.rotate(row, d - GROUP_SHIFT * a))
            out.append(total)
        s = ctx.refresh(out)
        if padded:
            # Padded keys move below every valid score, so the maximum and exp(s - max) ignore them.
            s = [
                ctx.add_plaintext(
                    ("valid", ctx.valid, "score-offset", a),
                    sa,
                    lambda: ctx.score_offset[a],
                )
                for a, sa in enumerate(s)
            ]
        return s

    def maximum(self, s: list[Ciphertext]) -> Ciphertext:
        ctx = self.ctx
        values = s
        while len(values) > 1:
            half = len(values) // 2
            values = ctx.refresh(
                [
                    self._max(a, b, ctx.chain[8])
                    for a, b in zip(values[:half], values[half:])
                ]
            )
        x = values[0]
        for shift in (8, 4, 2, 1):
            start = ctx.chain[8 if shift > 1 else 9]
            xs = ctx.at(x, start)
            m = self._max(xs, ctx.rotate(xs, -shift), start)
            if shift == 1:
                m = ctx.multiply_plaintext(("lane0",), m, lambda: self.lane0)
                m = ctx.lane_sum(m, (1, 2, 4, 8))
            x = ctx.refresh([m])[0]
        return x

    def _max(self, a: Ciphertext, b: Ciphertext, start: tuple[int, ...]) -> Ciphertext:
        """Half of max(a, b): (a + b)/4 + |a - b|/4."""
        ctx, e = self.ctx, self.ctx.engine
        a, b = ctx.at(a, start), ctx.at(b, start)
        p = ctx.polynomial(e.subtract(a, b), self.abs_polynomial, ctx.even)
        mean = ctx.move(e.add(a, b), p.prime_ids, 0.25, p.scale)
        return e.add(ctx.coef(p), ctx.coef(mean))

    def exponent(self, s: list[Ciphertext], c: Ciphertext) -> Ciphertext:
        ctx, e = self.ctx, self.ctx.engine
        t = Ciphertext.stack_batch([e.subtract(sa, c) for sa in s])
        y = ctx.polynomial(t, self.exp_polynomial, ctx.recursive)
        for _ in range(5):
            n = ctx.ntt(y)
            y = e.relinearize(e.multiply(n, n), rescale=True, output_domain="ntt")
        return y

    def denominator(self, exponentials: Ciphertext, padded: bool) -> Ciphertext:
        ctx, e = self.ctx, self.ctx.engine
        lo, hi = self.d_range
        if not padded:
            total = e.sum_ciphertext_batch(exponentials)
        else:
            items = [ctx.ntt(t) for t in exponentials.unbind_batch()]
            basis = items[0].prime_ids
            target = ctx.scale(ctx.chain.next(basis))
            mask = ctx.plaintext(
                ("valid", ctx.valid, "keys"),
                lambda: ctx.key_mask[None, :],
                basis,
                target * ctx.rho(basis) / items[0].scale,
            )
            total = ctx.rescale(ctx.product_groups(items, mask), target).unbind_batch()[
                0
            ]
        total = ctx.lane_sum(total, (-1, -2, -4, -8))
        # Refreshed message x = 2 (D - lo)/(hi - lo) - 1; the refresh doubles.
        total = ctx.multiply_plaintext(
            ("d-mask",), total, lambda: self.lane0 / (hi - lo)
        )
        total = ctx.lane_sum(total, (1, 2, 4, 8))
        total = e.add_scalar(ctx.coef(total), -(lo / (hi - lo) + 0.5))
        return ctx.refresh([total])[0]

    def inverse(self, d: Ciphertext) -> Ciphertext:
        """$1/D$ from the refreshed coordinate $x$ of $D=lo+(x+1)(hi-lo)/2$."""
        ctx, e = self.ctx, self.ctx.engine
        lo, hi = self.d_range
        half = (hi - lo) / 2
        physical = ctx.move(
            e.add_scalar(d, 1 + lo / half), ctx.chain.next(d.prime_ids), half
        )
        y = ctx.polynomial(d, self.inv_polynomial, ctx.recursive)
        for _ in range(1):
            y2 = ctx.multiply(y, y)
            t = ctx.multiply(physical, y2)
            y = e.subtract(ctx.move(y, t.prime_ids, 2.0, t.scale), ctx.coef(t))
        return y

    def av(self, exponentials: Ciphertext, v: list[Ciphertext]) -> list[Ciphertext]:
        ctx, e = self.ctx, self.ctx.engine
        groups = [ctx.coef(x) for x in exponentials.unbind_batch()]
        vb = [
            [
                ctx.ntt(r)
                for r in ctx.rotations(
                    vc, [-TOKEN_SHIFT * i for i in range(HEAD_LANES)]
                )
            ]
            for vc in v
        ]
        out: list[Ciphertext] = []
        for a, ea in enumerate(groups):
            ea = ctx.rotate(ea, GROUP_SHIFT * a)
            rotated = [ctx.ntt(r) for r in ctx.rotations(ea, self.deltas)]
            basis = rotated[0].prime_ids
            target = ctx.scale(ctx.chain.next(basis))
            p_scale = target * ctx.rho(basis) / rotated[0].scale
            masks = ctx.plaintext(
                ("broadcast",), lambda: self.broadcast_masks, basis, p_scale
            )
            broadcast = ctx.rescale(
                ctx.product_groups(rotated, masks), target
            ).unbind_batch()
            for c in range(HEAD_CTS):
                total = e.multiply(
                    broadcast[0], ctx.at(vb[c][0], broadcast[0].prime_ids)
                )
                for i in range(1, HEAD_LANES):
                    term = e.multiply(
                        broadcast[i], ctx.at(vb[c][i], broadcast[i].prime_ids)
                    )
                    total = e.add(total, term)
                z = ctx.rotate(e.relinearize(total, rescale=True), -GROUP_SHIFT * a)
                if a == 0:
                    out.append(z)
                else:
                    out[c] = e.add(out[c], z)
        return out

    def output(
        self, x: list[Ciphertext], o: list[Ciphertext], inv: Ciphertext
    ) -> list[Ciphertext]:
        ctx, e = self.ctx, self.ctx.engine
        o = [ctx.multiply(oc, inv) for oc in o]
        y = self.output_linear(o, scale=ctx.scale(ctx.refresh_source_basis))
        return ctx.refresh(
            [
                e.add(
                    ctx.coef(yj), ctx.coef(ctx.move(xj, ctx.refresh_source_basis, 0.5))
                )
                for yj, xj in zip(y, x)
            ]
        )

    # FFN -----------------------------------------------------------------------
    def ffn(self, h: list[Ciphertext]) -> list[Ciphertext]:
        """FFN block with LayerNorms through the shared program :meth:`BertBase.ffn_program`."""
        if self.ctx.generating:
            self.ctx.materials = {}
            output = self.ffn_body(h)
            self.ffn_materials = self.ctx.materials
            return output
        return self.program.ffn_program(h, self.ffn_materials)

    def ffn_body(self, h: list[Ciphertext]) -> list[Ciphertext]:
        ctx, e = self.ctx, self.ctx.engine
        u = self.ffn1_linear(h)
        wide = {j: u[j] for j, degree in enumerate(self.gelu_degree) if degree >= 511}
        c1, inv1, refreshed = self.ln1(h, wide)
        g = []
        for j, uj in enumerate(u):
            if j in refreshed:
                g.append(refreshed[j])
                continue
            gj = ctx.multiply(uj, inv1)
            g.append(
                ctx.add_plaintext(
                    (self.name, "ffn1-bias", j), gj, lambda: self.ffn1_bias[j]
                )
            )
        a = self.gelu(g)
        y1 = self.ln1_output(c1, inv1)
        label = math.sqrt(ctx.scale(ctx.refresh_source_basis) * ctx.rho(ctx.chain[1]))
        f = self.ffn2_linear(a, scale=label)
        y1 = [ctx.move(yj, f[0].prime_ids, 1.0, label) for yj in y1]
        return self.ln2([e.add(ctx.coef(fj), ctx.coef(yj)) for fj, yj in zip(f, y1)])

    def ln1(
        self, h: list[Ciphertext], wide: dict[int, Ciphertext]
    ) -> tuple[list[Ciphertext], Ciphertext, dict[int, Ciphertext]]:
        """Return centered h at level 12 in units UNIT_X, sigma^{-1}, and wide GELU inputs g_j = u_j sigma^{-1} + b_j; the latter values share a refresh to level 13."""
        ctx, e = self.ctx, self.ctx.engine
        lo, hi = self.v1
        kappa = 2 / (hi - lo)
        c1 = self._center(h, ("ln1-mean",))
        var = ctx.lane_sum(ctx.square_sum(c1), [-(1 << j) for j in range(8)])
        var = ctx.multiply_plaintext(
            ("ln1-var",), var, lambda: self.token_lane0 * kappa / (R.HIDDEN * UNIT_X**2)
        )
        var = ctx.lane_sum(var, [1 << j for j in range(8)])
        x = e.add_scalar(ctx.coef(var), -(kappa * lo + 1))
        inv = self._isqrt(x, self.isqrt1, kappa, lo, 0.5, steps=1)
        # inv holds sigma^{-1}/2; form g_j/2 at the bootstrap input scale.
        refresh_scale = ctx.scale(ctx.refresh_source_basis)
        halves = [
            ctx.add_plaintext(
                (self.name, "ffn1-bias-half", j),
                ctx.multiply(
                    ctx.move(
                        uj,
                        inv.prime_ids,
                        1.0,
                        refresh_scale * ctx.rho(inv.prime_ids) / inv.scale,
                    ),
                    inv,
                    refresh_scale,
                ),
                lambda: self.ffn1_bias[j] / 2,
            )
            for j, uj in wide.items()
        ]
        out = ctx.refresh([inv, *halves])
        return c1, out[0], dict(zip(wide, out[1:]))

    def ln1_output(self, c1: list[Ciphertext], inv1: Ciphertext) -> list[Ciphertext]:
        """Centered LayerNorm output y1 - mean(y1) in units UNIT_Y at level 9."""
        ctx = self.ctx
        scaled = [
            ctx.multiply_plaintext(
                (self.name, "g1", j), cj, lambda: self.g1[j] * self.unit_y / UNIT_X
            )
            for j, cj in enumerate(c1)
        ]
        centered = self._center(scaled, ("ln1-gamma-mean",))
        inv = ctx.at(inv1, centered[0].prime_ids)
        return [
            ctx.add_plaintext(
                (self.name, "b1", j), ctx.multiply(cj, inv), lambda: self.b1[j]
            )
            for j, cj in enumerate(centered)
        ]

    def _center(self, h: list[Ciphertext], key: MaterialName) -> list[Ciphertext]:
        ctx, e = self.ctx, self.ctx.engine
        total = ctx.lane_sum(
            e.sum_ciphertexts([ctx.coef(t) for t in h]), [-(1 << j) for j in range(8)]
        )
        basis = ctx.chain.next(total.prime_ids)
        mean = ctx.lane_sum(
            ctx.multiply_plaintext(key, total, lambda: self.token_lane0 / R.HIDDEN),
            [1 << j for j in range(8)],
        )
        return [e.subtract(ctx.coef(ctx.move(t, basis)), ctx.coef(mean)) for t in h]

    def _isqrt(
        self,
        x: Ciphertext,
        polynomial: P.Polynomial,
        kappa: float,
        lo: float,
        factor: float,
        steps: int = 2,
    ) -> Ciphertext:
        """``factor * v**-0.5`` for v = lo + (x + 1)/kappa: Chebyshev initial value and Newton steps $y\\leftarrow\\tfrac32y-\\tfrac12vy^3$."""
        ctx, e = self.ctx, self.ctx.engine
        shifted = e.add_scalar(x, kappa * lo + 1)  # kappa * v
        y = ctx.polynomial(x, polynomial, ctx.recursive)
        for step in range(steps):
            k = factor if step == steps - 1 else 1.0
            y2 = ctx.multiply(y, y)
            half_v = ctx.move(shifted, y.prime_ids, 0.5 * k / kappa)
            t = ctx.multiply(ctx.multiply(half_v, y), y2)
            y = e.subtract(ctx.move(y, t.prime_ids, 1.5 * k, t.scale), ctx.coef(t))
        return y

    def gelu(self, g: list[Ciphertext]) -> list[Ciphertext]:
        """Evaluate GELU at level 2, starting each polynomial at its required input level."""
        ctx = self.ctx
        out = []
        for j, (gj, c, basis) in enumerate(
            zip(g, self.gelu_coefficients, self.gelu_input_bases)
        ):
            out.append(ctx.lane_chebyshev(ctx.at(gj, basis), (self.name, "gelu", j), c))
        return out

    def ln2(self, c2: list[Ciphertext]) -> list[Ciphertext]:
        """LayerNorm of the centered c2 (units UNIT_Y, level 1), refreshed as the next layer's input X * UNIT_X."""
        ctx, e = self.ctx, self.ctx.engine
        lo, hi = self.v2
        kappa = 2 / (hi - lo)
        # Lane 0 of each token: half of kappa * var (by the choice of UNIT_Y); the product reaches the bootstrap input scale.
        var = ctx.settle(ctx.square_sum(c2), ctx.scale(ctx.refresh_source_basis))
        var = ctx.refresh([ctx.lane_sum(var, [-(1 << j) for j in range(8)])])[0]
        x = e.add_scalar(var, -(kappa * lo + 1))
        inv = self._isqrt(x, self.isqrt2, kappa, lo, 1.0)
        basis = c2[0].prime_ids
        gamma = self.ln2_broadcast(
            [inv],
            scale=ctx.scale(ctx.refresh_source_basis) * ctx.rho(basis) / c2[0].scale,
        )
        out = []
        for j, (cj, gj) in enumerate(zip(c2, gamma)):
            xj = ctx.settle(ctx.multiply(cj, gj), ctx.scale(ctx.refresh_source_basis))
            out.append(ctx.add_plaintext((self.name, "b2", j), xj, lambda: self.b2[j]))
        return ctx.refresh(out)


class BertBase:
    head_materials: Materials

    """Encrypted BERT-base forward pass; :meth:`forward` maps the encrypted embedded input to the encrypted logits."""

    def __init__(
        self,
        *,
        weights: str = "random",
        device: str | torch.device = "cuda:0",
        ranges: Ranges = Ranges(),
        layers: int = R.LAYERS,
        seed: int = 0,
        graph: bool = True,
    ) -> None:
        self.ctx = Context(device)
        self.prepared_branches: set[bool] = set()
        self.engine = self.ctx.engine
        self.weights = R.load_weights(weights, seed)
        self.ranges = ranges
        weights_layers = self.weights.layers[:layers]
        # One GELU degree per hidden ciphertext for all layers: the largest tier among layers (channels sorted by bound in each layer).
        radii = torch.stack(
            [
                gelu_bounds(w, device=self.ctx.device).sort().values
                for w in weights_layers
            ]
        )
        self.gelu_degree = [
            gelu_tier(r)
            for r in radii.reshape(len(weights_layers), R.FFN // LANES, LANES)
            .amax(dim=(0, 2))
            .tolist()
        ]
        self.layers = [
            Layer(self.ctx, i, w, ranges, self.gelu_degree)
            for i, w in enumerate(weights_layers)
        ]
        for layer in self.layers:
            layer.program = self

        def n(t: torch.Tensor) -> torch.Tensor:
            return t.to(device=self.ctx.device, dtype=torch.float64)

        tl = token_layout(R.HIDDEN, device=self.ctx.device)
        w = self.weights
        last = w.layers[-1]
        self.tanh_radius = 8.0 * math.ceil(
            linear_bounds(
                last.ln2_g, last.ln2_b, w.pool_w, w.pool_b, device=self.ctx.device
            )
            .max()
            .item()
            / 8
        )
        self.pooler = Linear(
            self.ctx,
            "pooler",
            n(w.pool_w) / UNIT_X / self.tanh_radius,
            n(w.pool_b) / self.tanh_radius,
            tl,
            tl,
            baby=64,
        )
        self.tanh_polynomial = chebyshev(
            lambda x: np.tanh(self.tanh_radius * x), 511, name="tanh"
        )
        self.classifier = Linear(
            self.ctx,
            "classifier",
            n(w.cls_w),
            n(w.cls_b),
            tl,
            [torch.tensor([0, 1] + [-1] * (LANES - 2), device=self.ctx.device)],
            baby=16,
        )
        self.attention_program = fc.compile(
            self._attention_program, engine=self.engine, graph=graph, on_miss="compile"
        )
        self.ffn_program = fc.compile(
            self._ffn_program, engine=self.engine, graph=graph, on_miss="compile"
        )
        self.head = fc.compile(
            self._head, engine=self.engine, graph=graph, on_miss="compile"
        )

    def create_keys(self) -> None:
        self.ctx.create_keys()
        self.ctx.prepare_bootstrap()

    def encrypt_input(self, ids: torch.Tensor, valid: int = TOKENS) -> list[Ciphertext]:
        """Encrypt the embedded tokens (client side); the first ``valid`` tokens are real, the rest padding."""
        self.ctx.set_valid(valid)
        x = R.embed(self.weights, ids).to(self.ctx.device) * UNIT_X
        e = self.engine
        return [
            e.encrypt_message(
                v,
                self.ctx.public_key,
                basis=self.ctx.refresh_output_basis,
            )
            for v in pack(x, token_layout(R.HIDDEN, device=self.ctx.device))
        ]

    def prepare(self, x: list[Ciphertext]) -> None:
        """Prepare the current full-length or padded circuit once, retaining both structures."""
        padded = self.ctx.valid < TOKENS
        if padded in self.prepared_branches:
            return
        previous = knobs.compile_disable
        knobs.compile_disable, self.ctx.generating = True, True
        try:
            self.forward(x)
        finally:
            knobs.compile_disable, self.ctx.generating = previous, False
        self.prepared_branches.add(padded)

    def forward(self, x: list[Ciphertext]) -> list[Ciphertext]:
        if (
            not self.ctx.generating
            and (self.ctx.valid < TOKENS) not in self.prepared_branches
        ):
            self.prepare(x)
        for layer in self.layers:
            x = layer.ffn(layer.attention(x))
        if self.ctx.generating:
            self.ctx.materials = {}
            output = self.head(x, self.ctx.materials)
            self.head_materials = self.ctx.materials
            return output
        return self.head(x, self.head_materials)

    def _attention_program(
        self, x: list[Ciphertext], materials: Materials, padded: bool
    ) -> list[Ciphertext]:
        """Shared attention program parameterized by prepared layer plaintexts."""
        self.ctx.materials = materials
        return self.layers[0].attention_body(x, padded)

    def _ffn_program(
        self, h: list[Ciphertext], materials: Materials
    ) -> list[Ciphertext]:
        """Shared FFN program parameterized by prepared layer plaintexts."""
        self.ctx.materials = materials
        return self.layers[0].ffn_body(h)

    def _head(self, x: list[Ciphertext], materials: Materials) -> list[Ciphertext]:
        ctx = self.ctx
        ctx.materials = materials
        p = self.pooler(x)
        t = [ctx.polynomial(pj, self.tanh_polynomial, ctx.recursive) for pj in p]
        return self.classifier(t)

    def decrypt_logits(self, y: list[Ciphertext]) -> torch.Tensor:
        v = self.engine.decrypt_message(
            self.ctx.coef(y[0]), self.ctx.secret_key, is_real=True
        ).cpu()
        return v.reshape(TOKENS, LANES)[0, :2]
