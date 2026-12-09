r"""Encrypted Llama decoder layers under CKKS for one 128-token prefill request.

**Parameters.** ``slots32768-scale40-levels29-boot13`` ($N=2^{16}$, int32 residues, 40-bit scale) with the ``3/38`` full-slot bootstrap over an encapsulated sparse intermediate secret. The modulus chain has 29 rescale transitions; a refresh maps its input basis to an output basis with 13 levels remaining. One refresh carries two real vectors as $z=a+ib$ and returns $2a=z+\bar z$, $2b=-i(z-\bar z)$, so producers of refreshed values emit half of the value the consumer expects.

**Packing.** Slot $s=256t+\ell$ holds token $t<128$ and lane $\ell<256$; $\mathrm{Rot}_k$ follows ``torch.roll(..., shifts=k)``.

- Hidden layout: width-$n$ vectors occupy $n/256$ ciphertexts, lane $\ell$ of ciphertext $j$ holding feature $256j+\ell$ (FFN channels ordered by their SiLU input bound).
- Head layout: with $L=256/H$ lanes per head and $C=d/L$ ciphertexts, lane $Lh+u$ of ciphertext $c$ holds dimension $Lc+u$ of head $h$. $K$ and $V$ use the same layout with each KV head repeated for its $H/H_{kv}$ query heads.
- Complex pairing: linear maps emit two real output ciphertexts $y_1+iy_2$ with complex plaintext diagonals $d_1+id_2$, halving plaintext products and plaintext storage. $Q$, $K$, $V$ pair ciphertexts $c$ and $c+C/2$, i.e. dimensions $j$ and $j+d/2$, so RoPE is the slot-wise product $z\,e^{i\theta_{t,j}}$ and $q\cdot k=\Re\sum_c z_c\bar w_c$.
- Score layout: $128/L$ ciphertexts; lane $Lh+i$ of ciphertext $a$ at token $t$ holds the score of query $t$ and key $t-La-i$ (causal; keys with $La+i>t$ are masked).

**Operations.** Linear maps are block-diagonal BSGS sums over within-token offsets $|k|<256$ with baby rotations shared by all outputs and 256-periodic compressed plaintext diagonals. RMSNorm: lane sums give $\overline{x^2}$; $(\overline{x^2}+\epsilon)^{-1/2}$ is a Chebyshev initial value refined by a Newton step and multiplies the input before the next linear map, which carries $\gamma$. Softmax: row maximum by a pairwise tournament $\max(a,b)=\tfrac{a+b}2+\tfrac{|a-b|}2$, $E=p(S-c)^{16}$ with a degree-15 $p\approx e^{x/16}$, denominator by lane sums, $1/D$ by a Chebyshev initial value from the refreshed denominator and a Newton step on the unrefreshed one. $AV$ broadcasts lane $i$ of each head by masked rotations and multiplies $\mathrm{Rot}_{256i}(V)$. SiLU uses a Chebyshev polynomial over each ciphertext's public channel bound; wider intervals use higher degrees and refresh the normalized polynomial result.

**Range assumptions.** :class:`Ranges` supplies the RMSNorm intervals, attention-score radius, denominator interval and stored-message units. The fixed setting uses public Cauchy–Schwarz bounds $|n\cdot w_j|\le\sqrt d\,\|\gamma\odot w_j\|_2$ for SiLU inputs.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, replace
from functools import cache
from typing import Generic, Literal, TypeVar, cast

import fhelium as fh
import numpy as np
import numpy.typing as npt
import torch
from fhelium import bootstrap, knobs
from fhelium import compile as fc
from fhelium.algorithms import polynomial as P
from fhelium.eager import Engine
from fhelium.values import (
    Ciphertext,
    CompressedPlaintext,
    ConjugationKey,
    Plaintext,
    PublicKey,
    RotationKey,
    SecretKey,
)

from . import reference as R
from .head import finish_logits
from .plaintexts import PlaintextStream, WeightStream, storage_bytes

type Basis = tuple[int, ...]
type Plain = Plaintext | CompressedPlaintext
type PolynomialDomain = Literal["coefficient", "ntt"]
type Message = torch.Tensor | Callable[[], torch.Tensor]
type MaterialKey = tuple[Hashable, ...]
type MaterialTable = dict[Hashable, Plain | list[Plain]]
type HeadOutput = tuple[list[Ciphertext], Ciphertext]
type KVLayer = tuple[list[Ciphertext], list[Ciphertext]]
type BosValues = dict[str, float]
type PolynomialPlan = P.BlockedChebyshevPlan | P.EvenChebyshevPlan
GeneratedT = TypeVar("GeneratedT", RotationKey, ConjugationKey)
KeyT = TypeVar("KeyT", bound=Hashable)
RmsInput = TypeVar("RmsInput", list[Ciphertext], Ciphertext)

TOKENS, LANES = 128, 256
BOS = 128000  # <|begin_of_text|>
PRESET = fh.Preset.slots32768_scale40_levels29_boot13


COMPONENTS = (
    "attention",
    "ffn",
    "head",
    "layers.attention_input",
    "layers.attention_core",
    "layers.attention_output",
    "layers.ffn_hidden",
    "layers.ffn_output",
    "layers.scores",
    "layers.maximum",
    "layers.exponent",
    "layers.denominator",
    "layers.inverse",
    "layers.av",
    "layers.silu",
    "ctx.refresh",
    "prefill_stream.transfer",
)


@dataclass
class Materials:
    """Layer plaintexts, including grouped linear diagonals, supplied to a shared program."""

    values: MaterialTable


@dataclass(frozen=True)
class Ranges:
    """Design-time value ranges (true model units)."""

    ms_low: float  # lower private-token mean square before epsilon
    ms_ratio: float  # ratio of upper to lower RMSNorm interval endpoints
    score: float
    scalar_refresh_ratio: float
    denominator: tuple[float, float] = (0.125, 130.0)
    gate_cap: float = 258.0  # raised when needed to cover the public weight bound
    unit: float = 1 / 64  # stored message unit of a private-token hidden row
    bos_peak: float = 0.25  # stored peak of the public BOS row

    def units(
        self, bos_max: float, *, device: torch.device | str = "cpu"
    ) -> torch.Tensor:
        """Private rows use the design unit; the public BOS row uses its known peak."""
        units = torch.full((TOKENS,), self.unit, dtype=torch.float64, device=device)
        units[0] = self.bos_peak / bos_max
        return units

    def intervals(
        self, bos_ms: float, *, device: torch.device | str = "cpu"
    ) -> torch.Tensor:
        """Private RMS intervals share one lower bound; BOS uses its known mean square."""
        low = torch.full((TOKENS,), self.ms_low, dtype=torch.float64, device=device)
        low[0] = bos_ms / math.sqrt(self.ms_ratio)
        return low


def chebyshev(
    function: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]],
    degree: int,
    interval: tuple[float, float] = (-1.0, 1.0),
    name: str = "p",
    even: bool = False,
) -> P.Polynomial:
    lo, hi = interval
    nodes = np.cos(np.pi * (np.arange(degree + 1) + 0.5) / (degree + 1))
    x = lo + (nodes + 1) * (hi - lo) / 2
    coefficients = np.polynomial.chebyshev.Chebyshev.fit(
        x, function(x), degree, domain=[-1, 1]
    ).coef
    if even:
        coefficients[1::2] = 0.0
    return P.Polynomial("chebyshev", tuple(coefficients), name=name)


@cache
def silu_polynomial(radius: float) -> P.Polynomial:
    """SiLU on a public input radius, normalized for refresh when its degree exceeds 255."""
    degree = (
        127
        if radius <= 45
        else max(255, (1 << math.ceil(math.log2(256 * radius / 96))) - 1)
    )
    divisor = 2 * radius if radius > 96 else 1.0
    return chebyshev(
        lambda x: R.silu(torch.from_numpy(radius * x)).numpy() / divisor,
        degree,
        name="silu",
    )


def evaluate_silu(
    ctx: Context,
    inputs: Sequence[Ciphertext],
    polynomials: Sequence[P.Polynomial],
    radii: Sequence[float],
) -> list[Ciphertext]:
    """Evaluate SiLU and refresh the wide-interval results back to level 4 in true units."""
    values = [ctx.polynomial(x, p, ctx.recursive) for x, p in zip(inputs, polynomials)]
    wide = [i for i, radius in enumerate(radii) if radius > 96]
    if wide:
        refreshed = ctx.refresh([values[i] for i in wide])
        for i, value in zip(wide, refreshed):
            values[i] = ctx.move(value, ctx.chain[4], radii[i])
    return values


def hidden_layout(
    width: int, order: torch.Tensor | None = None, *, device: torch.device | str = "cpu"
) -> list[torch.Tensor]:
    features = torch.arange(width, device=device) if order is None else order.to(device)
    return list(features.reshape(-1, LANES).unbind())


def head_layout(
    spec: R.Spec, replicate: int = 1, *, device: torch.device | str = "cpu"
) -> list[torch.Tensor]:
    """Head-wise feature indices, ordered as complex pairs for RoPE."""
    L = LANES // spec.heads
    C = spec.head_dim // L
    lane = torch.arange(LANES, device=device)
    h, u = lane // L, lane % L
    cts = [spec.head_dim * (h // replicate) + L * c + u for c in range(C)]
    return [cts[c + half] for c in range(C // 2) for half in (0, C // 2)]


def pack(matrix: torch.Tensor, layout: list[torch.Tensor]) -> list[torch.Tensor]:
    """Pack token rows using feature indices on the matrix device."""
    out = []
    for lanes in layout:
        block = torch.zeros(
            (matrix.shape[0], LANES), dtype=matrix.dtype, device=matrix.device
        )
        valid = lanes >= 0
        block[:, valid] = matrix[:, lanes[valid]]
        out.append(block.reshape(-1))
    return out


class Context:
    """Engine, keys, cached plaintexts and the arithmetic helpers shared by all components."""

    plaintexts: PlaintextStream | None
    decode_plaintext_bytes: int
    decode_staging_bytes: int
    prepared: Callable[[Ciphertext], Ciphertext]
    secret_key: SecretKey
    public_key: PublicKey | None

    def __init__(
        self,
        device: torch.device | str,
        intermediate_weight: int = 48,
        *,
        graph: bool | Literal["auto"] = "auto",
    ) -> None:
        self.device = torch.device(device)
        self.graph: bool | Literal["auto"] = graph
        self.engine = Engine(
            parameters=fh.CkksParameters.parse(PRESET),
            allow_automatic_key_generation=False,
        )
        e = self.engine
        self.slots, self.ring = e.num_slots, e.ring_dimension
        self.plan = bootstrap.plan(e, "3/38", intermediate_weight=intermediate_weight)
        if self.device.type == "meta":
            from .materials import install

            self.secret_key, self.public_key = cast(SecretKey, install(e)), None
        else:
            self.secret_key = e.create_secret_key(device=self.device)
            self.public_key = e.create_public_key(self.secret_key)
        self.cache: dict[Hashable, object] = {}
        self.polynomials: dict[
            tuple[P.Polynomial, PolynomialPlan, Basis, float, PolynomialDomain, float],
            P.PreparedPolynomial,
        ] = {}
        self.rotation_keys: dict[tuple[int, Basis], RotationKey] = {}
        self.conjugation_keys: dict[Basis, ConjugationKey] = {}
        self.generating = False
        # Per-layer materials of the layer being evaluated: plaintexts whose key starts with "local".
        self.bound: MaterialTable | None = None
        # Streamed linear maps: diagonals encoded from the weights at every call (large models); structures shared by all layers.
        self.chain = e.parameters.chain
        self.refresh_input = self.plan.source_basis
        self.refresh_output = self.plan.output_basis
        self.recursive = P.BlockedChebyshevPlan()
        self.even = P.EvenChebyshevPlan(P.BlockedChebyshevPlan())

    def scale(self, basis: tuple[int, ...]) -> float:
        return self.chain.scale(basis)

    def rho(self, basis: tuple[int, ...]) -> float:
        return float(self.engine.rescale_divisor(basis))

    # keys and bootstrap ------------------------------------------------------
    def create_keys(self) -> None:
        e, sk = self.engine, self.secret_key
        e.keys.update(bootstrap.create_evaluation_keys(e, self.plan, sk))
        for basis in self.chain.bases[
            self.chain.level(self.refresh_input) + 1 : self.chain.level(
                self.refresh_output
            )
            + 1
        ]:
            e.keys.add(
                e.create_relinearization_key(sk, source_basis=basis, device=self.device)
            )
        self.conjugation_keys[self.refresh_output] = e.create_conjugation_key(
            sk, source_basis=self.refresh_output, device=self.device
        )
        e.keys.add(self.conjugation_keys[self.refresh_output])
        if self.device.type == "meta":
            from .materials import BootstrapCall

            self.prepared = BootstrapCall(e, self.plan)
        else:
            like = e.encrypt_message(
                torch.zeros(self.slots, dtype=torch.float64, device=self.device),
                cast(PublicKey, self.public_key),
                basis=self.refresh_input,
            )
            self.prepared = bootstrap.prepare(e, self.plan, like)

    def _generated(
        self,
        table: dict[KeyT, GeneratedT],
        index: KeyT,
        create: Callable[[], GeneratedT],
    ) -> GeneratedT:
        entry = table.get(index)
        if entry is None:
            if not self.generating:
                raise KeyError(f"no key {index}")
            entry = table[index] = create()
            self.engine.keys.add(entry)
        return entry

    def key(self, step: int, basis: tuple[int, ...]) -> RotationKey:
        """Rotation key of ``step`` for the Q rows of ``basis`` (created only while preparing)."""
        return self._generated(
            self.rotation_keys,
            (step, basis),
            lambda: self.engine.create_rotation_key(
                step, self.secret_key, source_basis=basis, device=self.device
            ),
        )

    def conjugation_key(self, basis: tuple[int, ...]) -> ConjugationKey:
        return self._generated(
            self.conjugation_keys,
            basis,
            lambda: self.engine.create_conjugation_key(
                self.secret_key, source_basis=basis, device=self.device
            ),
        )

    # plaintexts ----------------------------------------------------------------
    def plaintext(
        self,
        key: MaterialKey,
        message: Message,
        basis: tuple[int, ...],
        scale: float,
        domain: PolynomialDomain = "ntt",
    ) -> Plain:
        table = cast(MaterialTable, self.bound) if key[0] == "local" else self.cache
        entry = table.get((key, basis, scale, domain))
        if entry is None:
            if not self.generating:
                raise KeyError(f"no plaintext {key}")
            message = message() if callable(message) else message
            dtype = torch.complex128 if message.is_complex() else torch.float64
            tensor = message.to(dtype=dtype, device=self.device)
            entry = self.engine.prepare_compressed_plaintext(
                tensor,
                basis=basis,
                scale=scale,
                polynomial_domain=domain,
                device=self.device,
            )
            table[(key, basis, scale, domain)] = entry
        return cast(Plain, entry)

    def product_groups(
        self, terms: Sequence[Ciphertext], rows: Sequence[Plain | Sequence[Plain]]
    ) -> Ciphertext:
        """Native grouped weighted sum over batched plaintext rows."""
        return self.engine.sum_plaintext_product_groups(terms, rows)

    # domain and basis helpers --------------------------------------------------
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
        factor: complex = 1.0,
        scale: float | None = None,
    ) -> Ciphertext:
        """Multiply by ``factor`` and rescale from the preceding chain basis into ``basis`` at the requested actual scale."""
        x = self.at(x, self.chain[self.chain.level(basis) + 1])
        target = self.scale(basis) if scale is None else scale
        divisor = self.rho(x.prime_ids)
        plaintext_scale = (
            x.scale
            if target == x.scale * x.scale / divisor
            else target * divisor / x.scale
        )
        plaintext = self.plaintext(
            ("move", factor),
            lambda: torch.full(
                (1,), factor, dtype=torch.complex128, device=self.device
            ),
            x.prime_ids,
            plaintext_scale,
        )
        result = self.rescale(
            self.engine.multiply_plaintext(self.ntt(x), plaintext), target
        )
        return self.coef(result) if x.polynomial_domain == "coefficient" else result

    def rescale(self, x: Ciphertext, scale: float | None = None) -> Ciphertext:
        x = self.engine.rescale(x)
        return x if scale is None else self.settle(x, scale)

    def multiply(
        self, a: Ciphertext, b: Ciphertext, scale: float | None = None
    ) -> Ciphertext:
        basis = min((a.prime_ids, b.prime_ids), key=self.chain.level)
        y = self.engine.relinearize(
            self.engine.multiply(
                self.ntt(self.at(a, basis)), self.ntt(self.at(b, basis))
            ),
            rescale=True,
            output_domain="ntt",
        )
        return y if scale is None else self.settle(y, scale)

    def square_sum(self, xs: Sequence[Ciphertext]) -> Ciphertext:
        e = self.engine
        n = self.ntt(xs[0])
        total = e.multiply(n, n)
        for x in xs[1:]:
            n = self.ntt(x)
            total = e.add(total, e.multiply(n, n))
        return e.relinearize(total, rescale=True, output_domain="ntt")

    def multiply_plaintext(
        self,
        key: MaterialKey,
        x: Ciphertext,
        message: Message,
        scale: float | None = None,
    ) -> Ciphertext:
        """``x * message`` (one period or full slots), rescaled to ``scale``."""
        basis = x.prime_ids
        target = self.scale(self.chain.next(basis)) if scale is None else scale
        pt = self.plaintext(key, message, basis, target * self.rho(basis) / x.scale)
        return self.rescale(self.engine.multiply_plaintext(self.ntt(x), pt), target)

    def add_plaintext(
        self, key: MaterialKey, x: Ciphertext, message: Message
    ) -> Ciphertext:
        pt = self.plaintext(key, message, x.prime_ids, x.scale, x.polynomial_domain)
        return self.engine.add_plaintext(x, pt)

    def rotate(self, x: Ciphertext, step: int) -> Ciphertext:
        step %= self.slots
        return (
            x
            if step == 0
            else self.engine.rotate_with_key(self.coef(x), self.key(step, x.prime_ids))
        )

    def rotations(
        self,
        x: Ciphertext,
        steps: Sequence[int],
        output_domain: PolynomialDomain = "coefficient",
    ) -> list[Ciphertext]:
        """``[Rot_s(x) for s in steps]`` with one hoisted key-switch preparation."""
        x = self.coef(x)
        nonzero = [s % self.slots for s in steps if s % self.slots]
        keys = [self.key(s, x.prime_ids) for s in nonzero]
        rotated = (
            iter(
                self.engine.rotate_many_with_keys(x, keys, output_domain=output_domain)
            )
            if nonzero
            else iter(())
        )
        same = self.ntt(x) if output_domain == "ntt" else x
        return [same if s % self.slots == 0 else next(rotated) for s in steps]

    def sum_rotations(self, terms: Sequence[tuple[Ciphertext, int]]) -> Ciphertext:
        """$\\sum_j \\mathrm{Rot}_{s_j}(x_j)$ with one ModDown."""
        e = self.engine
        return e.sum_rotations(
            [
                (
                    self.coef(x),
                    None
                    if s % self.slots == 0
                    else self.key(s % self.slots, x.prime_ids),
                )
                for x, s in terms
            ]
        )

    def lane_sum(self, x: Ciphertext, shifts: Sequence[int]) -> Ciphertext:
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

    # complex packing -------------------------------------------------------------
    def conjugate(self, x: Ciphertext) -> Ciphertext:
        return self.engine.conjugate(self.coef(x), self.conjugation_key(x.prime_ids))

    def i_times(self, x: Ciphertext, power: int = 1) -> Ciphertext:
        return self.engine.multiply_by_monomial(self.coef(x), power * self.ring // 2)

    def split(self, z: Ciphertext) -> tuple[Ciphertext, Ciphertext]:
        """Real and imaginary parts of ``z`` doubled: $(z+\\bar z,\\,-i(z-\\bar z))$."""
        e, z = self.engine, self.coef(z)
        c = self.conjugate(z)
        return e.add(z, c), self.i_times(e.subtract(z, c), 3)

    def real(self, z: Ciphertext) -> Ciphertext:
        """$z+\\bar z=2\\Re z$."""
        z = self.coef(z)
        return self.engine.add(z, self.conjugate(z))

    def pair(self, a: Ciphertext, b: Ciphertext) -> Ciphertext:
        return self.engine.add(self.coef(a), self.i_times(b))

    def refresh_pairs(self, values: Sequence[Ciphertext]) -> list[Ciphertext]:
        """Bootstrap complex values $z=a+ib$ (each reduced to the bootstrap input basis) to the doubled parts $[2a, 2b, ...]$ at the bootstrap output basis."""
        e = self.engine
        out = []
        for v in values:
            r = self.prepared(self.coef(self.to_bootstrap_input(v)))
            c = e.conjugate(r, self.conjugation_keys[self.refresh_output])
            out.extend([e.add(r, c), self.i_times(e.subtract(r, c), 3)])
        return out

    def refresh(self, values: Sequence[Ciphertext]) -> list[Ciphertext]:
        """Refresh real ciphertexts two per bootstrap; returns twice each input message at the bootstrap output basis."""
        values = [self.to_bootstrap_input(v) for v in values]
        pairs = [
            self.pair(*values[i : i + 2])
            if i + 1 < len(values)
            else self.coef(values[i])
            for i in range(0, len(values), 2)
        ]
        return self.refresh_pairs(pairs)[: len(values)]

    def to_bootstrap_input(self, x: Ciphertext) -> Ciphertext:
        if x.prime_ids == self.refresh_input:
            return self.settle(x, self.scale(self.refresh_input))
        return self.move(x, self.refresh_input)


class Linear:
    """Token-major BSGS matrix product with prepared plaintext diagonals."""

    def __init__(
        self,
        ctx: Context,
        name: str,
        weight: R.Int8Weight,
        inputs: Sequence[torch.Tensor],
        outputs: Sequence[torch.Tensor],
        *,
        input_scale: float | torch.Tensor = 1.0,
        output_scale: float | torch.Tensor = 1.0,
    ) -> None:
        self.ctx, self.name = ctx, ("local", "linear", name)
        self.pending_weight: torch.Tensor | None = None
        self.weight: torch.Tensor | None = weight.values.contiguous()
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
        self.count = len(outputs) // 2
        candidates = [1 << j for j in range(9)]
        self.baby = min(
            candidates,
            key=lambda m: len(inputs) * (m - 1) + self.count * (2 * LANES // m - 1),
        )
        self.steps = tuple(range(self.baby))
        self.giants = tuple(
            g for g in range(-LANES, LANES, self.baby) if g + self.baby > -LANES + 1
        )
        self.supports = [
            tuple(
                i * self.baby + b
                for i in range(len(inputs))
                for b in self.steps
                if -LANES < g + b < LANES
            )
            for g in self.giants
        ]
        key = (
            "prefill-gather",
            tuple(tuple(row.tolist()) for row in inputs),
            tuple(tuple(row.tolist()) for row in outputs),
            self.baby,
        )
        if key not in ctx.cache:
            input_indices = torch.stack(list(inputs)).to(
                dtype=torch.int32, device=ctx.device
            )
            output_indices = (
                torch.stack(list(outputs))
                .reshape(-1, 2, LANES)
                .to(dtype=torch.int32, device=ctx.device)
            )
            lane = torch.arange(LANES, dtype=torch.int32, device=ctx.device)
            plan = []
            for giant in self.giants:
                steps = torch.tensor(
                    [b for b in self.steps if -LANES < giant + b < LANES],
                    dtype=torch.int32,
                    device=ctx.device,
                )
                rotated = (lane + giant) % LANES
                source_lane = rotated[None, :] - giant - steps[:, None]
                valid = (source_lane >= 0) & (source_lane < LANES)
                source = input_indices[:, source_lane.clamp(0, LANES - 1)].reshape(
                    -1, LANES
                )[None, :, None, :]
                destination = output_indices[:, :, rotated][:, None, :, :]
                source_mask = valid.repeat(len(inputs), 1)[None, :, None, :] & (
                    source >= 0
                )
                destination_mask = destination >= 0
                plan.append(
                    (
                        source.clamp_min(0),
                        destination.clamp_min(0),
                        source_mask,
                        destination_mask,
                    )
                )
            ctx.cache[key] = tuple(plan)
        self.gather_plan = cast(
            tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], ...],
            ctx.cache[key],
        )
        self.encoding: tuple[Basis, float] | None = None

    def encode(self, weight: torch.Tensor) -> list[Plain]:
        basis, scale = cast(tuple[Basis, float], self.encoding)
        rows = []
        for source, destination, source_mask, destination_mask in self.gather_plan:
            row_scale = self.input_scale[source] * source_mask
            column_scale = self.output_scale[destination] * destination_mask
            values = weight[source, destination].double() * row_scale * column_scale
            values = torch.complex(values[:, :, 0], values[:, :, 1])
            rows.append(
                self.ctx.engine.prepare_compressed_plaintext(
                    values, basis=basis, scale=scale
                )
            )
        return rows

    def __call__(
        self,
        materials: MaterialTable,
        xs: Sequence[Ciphertext],
        scale: float | None = None,
    ) -> list[Ciphertext]:
        ctx, e = self.ctx, self.ctx.engine
        target = ctx.scale(ctx.chain.next(xs[0].prime_ids)) if scale is None else scale
        if self.name not in materials:
            self.encoding = (
                xs[0].prime_ids,
                target * ctx.rho(xs[0].prime_ids) / xs[0].scale,
            )
            weight = self.pending_weight
            if weight is None:
                stored_weight = cast(torch.Tensor, self.weight)
                weight = stored_weight.to(ctx.device)
            materials[self.name] = self.encode(weight)
        babies = [
            value
            for x in xs
            for value in ctx.rotations(x, self.steps, output_domain="ntt")
        ]
        matrices = cast(list[Plain], materials[self.name])
        partials = [
            e.sum_plaintext_product_groups(
                [babies[t] for t in terms], matrix.unbind_batch()
            ).unbind_batch()
            for terms, matrix in zip(self.supports, matrices)
        ]
        return [
            e.reinterpret_at_scale(
                e.sum_rotations(
                    [
                        (
                            ctx.coef(values[o]),
                            None
                            if giant == 0
                            else ctx.key(giant % ctx.slots, values[o].prime_ids),
                        )
                        for giant, values in zip(self.giants, partials)
                    ],
                    rescale=True,
                ),
                target,
            )
            for o in range(self.count)
        ]


class RmsNorm(Generic[RmsInput]):
    r"""Inverse RMS factor for a fixed interval $w=(\overline{x^2}+\epsilon)/\ell\in[1,r]$.

    The initial Chebyshev degree is $2^{\lceil\log_2\sqrt r\rceil}-1$. Narrow intervals jointly refresh a scaled initial value and its correction residual in one complex ciphertext. Wider intervals refresh the initial root before computing the correction with the unrefreshed mean square. Both paths form the residual as $(wR)R$. Prefill returns the corrected scalar factor; wide-interval decode refreshes the normalized vector.
    """

    def __init__(
        self,
        ctx: Context,
        spec: R.Spec,
        intervals: torch.Tensor,
        units: torch.Tensor,
        ratio: float,
        scalar_refresh_ratio: float,
        key: MaterialKey = ("rms",),
    ) -> None:
        self.ctx, self.spec, self.ratio = ctx, spec, ratio
        self.vector_refresh = ratio > scalar_refresh_ratio
        self.low = (
            intervals.to(dtype=torch.float64, device=ctx.device) + spec.eps
        )  # l_t per token
        self.units = units
        self.c = float((units * torch.sqrt(self.low)).min() / 2)
        r, d = ratio, spec.hidden
        a = (r - 1) / 2
        degree = (1 << math.ceil(math.log2(math.sqrt(r)))) - 1
        key_polynomials = ("rms-polynomials", r)
        if key_polynomials not in ctx.cache:
            ctx.cache[key_polynomials] = (
                chebyshev(
                    lambda x: 0.25 * (1 + (x + 1) * a) ** -0.5, degree, name="isqrt/4"
                ),
                chebyshev(lambda z: (1 + z / 3) ** -0.5, 15, name="isqrt-correction"),
            )
        self.polynomial, self.correction = cast(
            tuple[P.Polynomial, P.Polynomial], ctx.cache[key_polynomials]
        )
        lane0 = (torch.arange(LANES, device=ctx.device) == 0).to(torch.float64)

        def per_token(v: torch.Tensor) -> torch.Tensor:
            return v.repeat_interleave(LANES)

        self.alpha = (
            lane0[None, :] * (2 / (self.low * (r - 1) * d * units**2))[:, None]
        ).reshape(-1)
        self.beta = per_token(2 * (spec.eps / self.low - 1) / (r - 1) - 1)
        self.factor = per_token(self.c / (units * torch.sqrt(self.low)))
        self.key = key

    def coordinate(self, x: RmsInput) -> Ciphertext:
        r"""$\xi$ of every token, broadcast to its lanes."""
        ctx = self.ctx
        vectors = cast(list[Ciphertext], x)
        s = ctx.lane_sum(ctx.square_sum(vectors), [-(1 << j) for j in range(8)])
        s = ctx.multiply_plaintext(self.key + ("alpha",), s, self.alpha)
        s = ctx.lane_sum(s, [1 << j for j in range(8)])
        return ctx.add_plaintext(self.key + ("beta",), ctx.coef(s), self.beta)

    def corrected_factor(self, x: RmsInput) -> Ciphertext:
        """Correct the inverse root while keeping the large factor beside one R."""
        ctx, e = self.ctx, self.ctx.engine
        xi = self.coordinate(x)
        a = (self.ratio - 1) / 2
        w = e.add_scalar(
            ctx.coef(ctx.move(xi, ctx.chain.next(xi.prime_ids), 1.5 * a)), 1.5 * (1 + a)
        )
        r = ctx.refresh([ctx.real(ctx.polynomial(xi, self.polynomial, ctx.recursive))])[
            0
        ]
        zeta = ctx.real(
            e.add_scalar(ctx.coef(ctx.multiply(ctx.multiply(w, r), r)), -1.5)
        )
        correction = ctx.polynomial(zeta, self.correction, ctx.recursive)
        return ctx.multiply(r, correction)

    def __call__(self, x: RmsInput) -> Ciphertext:
        ctx, e = self.ctx, self.ctx.engine
        if self.vector_refresh:
            corrected = self.corrected_factor(x)
            scaled = ctx.multiply_plaintext(
                self.key + ("F",), corrected, lambda: self.factor / 2
            )
            return ctx.refresh([scaled])[0]
        xi = self.coordinate(x)
        a = (self.ratio - 1) / 2
        w = e.add_scalar(
            ctx.coef(ctx.move(xi, ctx.chain.next(xi.prime_ids), 3 * a)), 3 * (1 + a)
        )
        r = ctx.real(ctx.polynomial(xi, self.polynomial, ctx.recursive))
        zeta_half = ctx.real(
            e.add_scalar(ctx.coef(ctx.multiply(ctx.multiply(w, r), r)), -0.75)
        )
        scaled = ctx.multiply_plaintext(
            self.key + ("F",),
            ctx.at(r, ctx.chain[ctx.chain.level(zeta_half.prime_ids) + 1]),
            self.factor,
            zeta_half.scale,
        )
        factor, zeta = ctx.refresh_pairs([ctx.pair(scaled, zeta_half)])
        correction = ctx.polynomial(zeta, self.correction, ctx.recursive)
        return ctx.multiply(factor, correction)


def shared_radius(
    spec: R.Spec, layers: list[R.Layer[R.Int8Weight]], cap: float
) -> list[float]:
    """SiLU radius of FFN ciphertext position j: the largest capped bound at sorted position j over all layers."""
    sorted_bounds = torch.stack(
        [silu_bounds(spec, w).clamp_max(cap).sort().values for w in layers]
    )
    return sorted_bounds.amax(0).reshape(-1, LANES).amax(1).tolist()


def silu_bounds(spec: R.Spec, w: R.Layer[R.Int8Weight]) -> torch.Tensor:
    """Per-channel bound of the gate input for any RMSNorm output ($\\|n\\|_2\\le\\sqrt d$)."""
    g, wg = w.ln2.double(), R.dense(w.w_gate)
    return math.sqrt(spec.hidden) * torch.linalg.vector_norm(g[:, None] * wg, dim=0)


class Layer:
    attention_materials: Materials
    ffn_materials: Materials
    attention_linears: tuple[Linear, Linear]
    ffn_linears: tuple[Linear, Linear]
    linears: tuple[Linear, ...]

    def __init__(
        self,
        ctx: Context,
        spec: R.Spec,
        index: int,
        w: R.Layer[R.Int8Weight],
        ranges: Ranges,
        bos: BosValues,
        radius: list[float],
    ) -> None:
        self.ctx, self.spec, self.index, self.ranges = ctx, spec, index, ranges
        self.name = f"layer{index}"

        def n(t: torch.Tensor) -> torch.Tensor:
            return t.to(device=ctx.device, dtype=torch.float64)

        H, d = spec.hidden, spec.head_dim
        self.L = LANES // spec.heads
        self.C = d // self.L
        self.A = TOKENS // self.L
        # Stored units of the layer input, the post-attention stream and the layer output.
        self.units = [
            ranges.units(bos[key], device=ctx.device)
            for key in ("max_in", "max_mid", "max_out")
        ]
        # f_t = u_t / u of the stream each residual update enters, per slot.
        # The linear maps produce updates in the largest unit u of their stream, so that f_t <= 1.
        self.u_mid, self.u_out = float(self.units[1].max()), float(self.units[2].max())
        self.relative_attention = (self.units[1] / self.u_mid).repeat_interleave(LANES)
        self.relative_ffn = (self.units[2] / self.u_out).repeat_interleave(LANES)
        self.us = 1 / (2 * ranges.score)  # scores in message units: |S| <= 1/2
        self.norm1 = RmsNorm[list[Ciphertext]](
            ctx,
            spec,
            ranges.intervals(bos["ms1"], device=ctx.device),
            self.units[0],
            ranges.ms_ratio,
            ranges.scalar_refresh_ratio,
            ("local", "norm1"),
        )
        self.norm2 = RmsNorm[list[Ciphertext]](
            ctx,
            spec,
            ranges.intervals(bos["ms2"], device=ctx.device),
            self.units[1],
            ranges.ms_ratio,
            ranges.scalar_refresh_ratio,
            ("local", "norm2"),
        )
        hl = hidden_layout(H, device=ctx.device)
        q, kv = spec.heads * d, spec.kv_heads * d
        group = spec.heads // spec.kv_heads
        # QKV on x_st * rho = c * RMSNorm(x) / gamma -> true Q, K, V.
        g1 = n(w.ln1)[:, None] / self.norm1.c
        qkv = R.Int8Weight(
            torch.cat([weight.values for weight in (w.wq, w.wk, w.wv)], dim=1),
            torch.cat([weight.scales for weight in (w.wq, w.wk, w.wv)]),
        )
        qkv_out = (
            head_layout(spec, device=ctx.device)
            + [lanes + q for lanes in head_layout(spec, group, device=ctx.device)]
            + [lanes + q + kv for lanes in head_layout(spec, group, device=ctx.device)]
        )
        self.qkv_linear = Linear(ctx, "qkv", qkv, hl, qkv_out, input_scale=g1)
        # Attention output O (true units, after 1/D) -> half of the residual update in units u.
        self.output_linear = Linear(
            ctx,
            "out",
            w.wo,
            head_layout(spec, device=ctx.device),
            hl,
            output_scale=self.u_mid / 2,
        )
        # FFN channels sorted by SiLU input bound (the weights are permuted, so every layer has the same positional layout);
        # ciphertext j uses the radius shared by position j of all layers.
        order = torch.argsort(silu_bounds(spec, w))
        self.hidden = hidden_layout(spec.ffn, device=ctx.device)
        self.radius = radius
        channel_radius = torch.tensor(
            self.radius, dtype=torch.float64, device=ctx.device
        ).repeat_interleave(LANES)
        g2 = n(w.ln2)[:, None] / self.norm2.c
        # gate: half of the coordinate x = gate / radius (refreshed); up: true units.
        gate_up = R.Int8Weight(
            torch.cat([w.w_gate.values[:, order], w.w_up.values[:, order]], dim=1),
            torch.cat([w.w_gate.scales[order], w.w_up.scales[order]]),
        )
        self.gate_up_linear = Linear(
            ctx,
            "gate_up",
            gate_up,
            hl,
            self.hidden + [lanes + spec.ffn for lanes in self.hidden],
            input_scale=g2,
            output_scale=torch.cat(
                [
                    1 / (2 * channel_radius),
                    torch.ones(spec.ffn, dtype=torch.float64, device=ctx.device),
                ]
            ),
        )
        self.silu_polynomials = [silu_polynomial(r) for r in self.radius]
        # down on silu(g) * up, where up arrives doubled from the split: half of the residual update.
        self.down_linear = Linear(
            ctx,
            "down",
            w.w_down.select(rows=order),
            self.hidden,
            hl,
            output_scale=self.u_out / 4,
        )
        self._polynomials()
        self._masks()

    def _polynomials(self) -> None:
        r = self.ranges
        abs_polynomial = chebyshev(
            lambda x: np.abs(x) / 4, 256, name="abs/4", even=True
        )
        xs = np.linspace(-1, 1, 100001)
        below = float(
            (
                np.abs(xs) / 4
                - np.polynomial.chebyshev.chebval(xs, abs_polynomial.coefficients).real
            ).max()
        )
        coefficients = np.array(abs_polynomial.coefficients)
        coefficients[0] += (
            below  # p(x) >= |x|/4 so that the computed maximum never falls below the true one
        )
        self.abs_polynomial = P.Polynomial(
            "chebyshev", tuple(coefficients), name="abs/4"
        )
        self.exp_polynomial = chebyshev(
            lambda t: np.exp(t / (16 * self.us)), 15, (-1.1, 0.05), name="exp/16"
        )
        lo, hi = r.denominator
        self.inv_polynomial = chebyshev(
            lambda x: 1 / (lo + (x + 1) * (hi - lo) / 2), 127, name="1/D"
        )

    def _masks(self) -> None:
        L, spec = self.L, self.spec
        lane = torch.arange(LANES, device=self.ctx.device)
        u = lane % L
        self.deltas = list(range(-(L - 1), L))
        # Transposition (rows delta, terms i): lane u = i - delta of the head partial sums, with 1/sqrt(d) and the realification half.
        factor = self.us / (4 * math.sqrt(spec.head_dim))
        self.transpose_masks = torch.stack(
            [
                torch.stack(
                    [(u == i - dl).to(torch.float64) * factor for i in range(L)]
                )
                for dl in self.deltas
            ]
        )
        # Broadcast (rows i, terms delta): Rot_delta moves lane u - delta to u.
        self.broadcast_masks = torch.stack(
            [
                torch.stack([(u - dl == i).to(torch.float64) for dl in self.deltas])
                for i in range(L)
            ]
        )
        self.lane0 = (u == 0).to(torch.float64)
        t = torch.arange(TOKENS, device=self.ctx.device)[:, None]
        offsets = (
            L * torch.arange(self.A, device=self.ctx.device)[:, None, None]
            + u[None, None, :]
        )
        self.causal = (
            (offsets <= t[None]).to(torch.float64).reshape(self.A, -1)
        )  # [a, slots]
        theta = R.rope_angles(
            spec, torch.arange(TOKENS, device=self.ctx.device)
        )  # [t, d/2]
        half = self.C // 2
        self.rope = [
            torch.exp(1j * theta[:, L * m + u]).reshape(-1) for m in range(half)
        ]

    def ln1(self, x: list[Ciphertext]) -> Ciphertext:
        return self.norm1(x)

    def ln2(self, x: list[Ciphertext]) -> Ciphertext:
        return self.norm2(x)

    # attention -----------------------------------------------------------------
    # Arithmetic stages composed into the shared attention and FFN programs.
    def attention_input(self, x: list[Ciphertext]) -> list[Ciphertext]:
        """RMSNorm-scaled stream at level 4, the input of the QKV map."""
        ctx = self.ctx
        inv = ctx.at(self.ln1(x), ctx.chain[5])
        return [ctx.multiply(ctx.at(xi, ctx.chain[5]), inv) for xi in x]

    def attention_core(self, y: list[Ciphertext]) -> tuple[list[Ciphertext], KVLayer]:
        """Softmax attention from the QKV outputs; returns the doubled real parts of $O/D$ (input of the output map) and the (K, V) cache."""
        ctx = self.ctx
        q, k, v = self.qkv(y)
        s = self.scores(q, k)
        c = self.maximum(s)
        e = self.exponent(s, c)
        d, physical = self.denominator(e)
        r = self.inverse(d, physical)
        o = self.av(e, v)
        # r carries 1/D, f_t and the 1/2 for the split (which doubles).
        o = [ctx.multiply(oc, r) for oc in o]
        return [p for z in o for p in ctx.split(z)], (k, v)

    def attention_output(
        self, x: list[Ciphertext], y: list[Ciphertext]
    ) -> tuple[list[Ciphertext], list[Ciphertext]]:
        """Refreshed post-attention stream $h$ and its RMSNorm-scaled copy at level 3 (input of the gate/up map)."""
        ctx = self.ctx
        h = self._residual(x, y, 0)
        inv = ctx.at(self.ln2(h), ctx.chain[4])
        return h, [ctx.multiply(ctx.at(hi, ctx.chain[4]), inv) for hi in h]

    def ffn_hidden(self, y: list[Ciphertext]) -> list[Ciphertext]:
        r"""$f_t\,\mathrm{SiLU}(g)\cdot 2u$ from the gate/up outputs (input of the down map)."""
        ctx = self.ctx
        half = len(self.hidden) // 2
        g = ctx.refresh_pairs(y[:half])
        u = [p for z in y[half:] for p in ctx.split(z)]
        return [ctx.multiply(aj, uj) for aj, uj in zip(self.silu(g), u)]

    def ffn_output(self, h: list[Ciphertext], y: list[Ciphertext]) -> list[Ciphertext]:
        return self._residual(h, y, 1)

    def qkv(
        self, y: list[Ciphertext]
    ) -> tuple[list[Ciphertext], list[Ciphertext], list[Ciphertext]]:
        """RoPE-rotated complex Q, conjugated K (level 2) and V (level 3) from the QKV outputs."""
        ctx = self.ctx
        half = self.C // 2
        q, k, v = y[:half], y[half : 2 * half], y[2 * half :]
        q = [
            ctx.multiply_plaintext(("rope", m), z, self.rope[m])
            for m, z in enumerate(q)
        ]
        k = [
            ctx.conjugate(ctx.multiply_plaintext(("rope", m), z, self.rope[m]))
            for m, z in enumerate(k)
        ]
        return q, k, v

    def scores(self, q: list[Ciphertext], k: list[Ciphertext]) -> list[Ciphertext]:
        """Real scores S_a (units us, level 13) from Re(sum_c q_c conj(k_c))."""
        ctx, e = self.ctx, self.ctx.engine
        L = self.L
        TS = LANES
        kb = [
            ctx.rotations(kc, [TS * i for i in range(L)], output_domain="ntt")
            for kc in k
        ]
        qg = [
            ctx.rotations(qc, [-TS * L * a for a in range(self.A)], output_domain="ntt")
            for qc in q
        ]
        out = []
        for a in range(self.A):
            products = []
            for i in range(L):
                total = e.multiply(qg[0][a], kb[0][i])
                for c in range(1, len(q)):
                    total = e.add(total, e.multiply(qg[c][a], kb[c][i]))
                products.append(e.relinearize(total, rescale=True, output_domain="ntt"))
            basis = products[0].prime_ids
            target = ctx.scale(ctx.chain.next(basis))
            p_scale = target * ctx.rho(basis) / products[0].scale
            masks = [
                ctx.plaintext(
                    ("transpose", self.spec.name, a, r),
                    lambda a=a, r=r: self.transpose_mask(a, r),
                    basis,
                    p_scale,
                )
                for r in range(len(self.deltas))
            ]
            rows = ctx.coef(
                ctx.rescale(ctx.product_groups(products, masks), target)
            ).unbind_batch()
            out.append(
                ctx.real(
                    ctx.sum_rotations(
                        [(row, dl + TS * L * a) for dl, row in zip(self.deltas, rows)]
                    )
                )
            )
        s = ctx.refresh(out)
        low = -self.ranges.score * self.us
        return [
            ctx.add_plaintext(
                ("causal-low", self.spec.name, a),
                sa,
                lambda: (1 - self.causal[a]) * low,
            )
            for a, sa in enumerate(s)
        ]

    def transpose_mask(self, a: int, r: int) -> torch.Tensor:
        """Transposition mask of row ``r`` times the causal mask of score ciphertext ``a``, pre-rotated by the row's output rotation."""
        shift = self.deltas[r] + LANES * self.L * a
        return self.transpose_masks[r].repeat(1, TOKENS) * torch.roll(
            self.causal[a], -shift
        )

    def maximum(self, s: list[Ciphertext]) -> Ciphertext:
        ctx = self.ctx
        values = s
        while len(values) > 1:
            half = len(values) // 2
            values = ctx.refresh(
                [
                    self._max(a, b, ctx.chain[9])
                    for a, b in zip(values[:half], values[half:])
                ]
            )
        x = values[0]
        shifts = [1 << j for j in reversed(range(int(math.log2(self.L))))]
        for shift in shifts:
            start = ctx.chain[9 if shift > 1 else 10]
            xs = ctx.at(x, start)
            m = self._max(xs, ctx.rotate(xs, -shift), start)
            if shift == 1:
                m = ctx.multiply_plaintext(("lane0", self.L), m, self.lane0)
                m = ctx.lane_sum(m, shifts[::-1])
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
        c = ctx.coef(
            ctx.settle(c, s[0].scale)
            if c.prime_ids == s[0].prime_ids
            else ctx.move(c, s[0].prime_ids, 1.0, s[0].scale)
        )
        t = Ciphertext.stack_batch([e.subtract(ctx.coef(sa), c) for sa in s])
        y = ctx.polynomial(t, self.exp_polynomial, ctx.recursive)
        for _ in range(4):
            n = ctx.ntt(y)
            y = e.relinearize(e.multiply(n, n), rescale=True, output_domain="ntt")
        return y

    def denominator(self, exponentials: Ciphertext) -> tuple[Ciphertext, Ciphertext]:
        r"""Refreshed coordinate $x$ of $D=lo+(x+1)(hi-lo)/2$ and the unrefreshed $f_tD/2$ for the Newton step.

        The refresh adds absolute noise $\eta$ to $x$, i.e. $\eta(hi-lo)/2$ to $D$; the Newton step uses the unrefreshed $D$, so the noise only enters the initial estimate and is squared away.
        """
        ctx, e = self.ctx, self.ctx.engine
        lo, hi = self.ranges.denominator
        shifts = [1 << j for j in range(int(math.log2(self.L)))]
        summed = ctx.lane_sum(
            e.sum_ciphertext_batch(exponentials), [-s for s in shifts]
        )
        total = ctx.multiply_plaintext(
            ("d-mask", self.L, lo, hi), summed, lambda: self.lane0 / (hi - lo)
        )
        total = ctx.lane_sum(total, shifts)
        total = e.add_scalar(ctx.coef(total), -(lo / (hi - lo) + 0.5))
        # Newton y <- f (2y - D y^2) also applies the per-token stream factor f_t = u_t / u (and the 1/2 for the split).
        physical = ctx.multiply_plaintext(
            ("local", "d-physical"),
            summed,
            lambda: self.lane0.repeat(TOKENS) * self.relative_attention / 2,
        )
        return ctx.refresh([total])[0], ctx.lane_sum(physical, shifts)

    def inverse(self, d: Ciphertext, physical: Ciphertext) -> Ciphertext:
        """$1/D$ from the refreshed coordinate $x$ of $D=lo+(x+1)(hi-lo)/2$, one Newton step on the unrefreshed $f_tD/2$."""
        ctx, e = self.ctx, self.ctx.engine
        y = ctx.polynomial(d, self.inv_polynomial, ctx.recursive)
        y2 = ctx.multiply(y, y)
        t = ctx.multiply(physical, y2)
        lead = ctx.multiply_plaintext(
            ("local", "inv-2"),
            ctx.at(y, ctx.chain[ctx.chain.level(t.prime_ids) + 1]),
            self.relative_attention,
            t.scale,
        )
        return e.subtract(ctx.coef(lead), ctx.coef(t))

    def av(self, exponentials: Ciphertext, v: list[Ciphertext]) -> list[Ciphertext]:
        """Complex O pairs at level 2: O[t] = sum_{a,i} E_a[t, Lh+i] V[t - La - i]."""
        ctx, e = self.ctx, self.ctx.engine
        L, TS = self.L, LANES
        groups = [ctx.coef(x) for x in exponentials.unbind_batch()]
        vb = None
        terms = [[] for _ in v]
        for a, ea in enumerate(groups):
            ea = ctx.rotate(ea, -TS * L * a)
            rotated = ctx.rotations(ea, self.deltas, output_domain="ntt")
            basis = rotated[0].prime_ids
            target = ctx.scale(ctx.chain.next(basis))
            p_scale = target * ctx.rho(basis) / rotated[0].scale
            masks = [
                ctx.plaintext(
                    ("broadcast", self.spec.name, i),
                    self.broadcast_masks[i],
                    basis,
                    p_scale,
                )
                for i in range(L)
            ]
            broadcast = ctx.rescale(
                ctx.product_groups(rotated, masks), target
            ).unbind_batch()
            if vb is None:
                vb = [
                    ctx.rotations(
                        ctx.at(vc, broadcast[0].prime_ids),
                        [TS * i for i in range(L)],
                        output_domain="ntt",
                    )
                    for vc in v
                ]
            for c in range(len(v)):
                total = e.multiply(broadcast[0], vb[c][0])
                for i in range(1, L):
                    total = e.add(total, e.multiply(broadcast[i], vb[c][i]))
                terms[c].append((e.relinearize(total, rescale=True), TS * L * a))
        return [ctx.sum_rotations(t) for t in terms]

    def _residual(
        self, x: list[Ciphertext], y: list[Ciphertext], stage: int
    ) -> list[Ciphertext]:
        """Refreshed $u'_t(x+\\Delta)$ from the stored $x$ in units ``units[stage]`` and $y=u'_t\\Delta/2$ in the next units $u'$."""
        ctx, e = self.ctx, self.ctx.engine
        top = y[0].prime_ids

        def factor() -> torch.Tensor:
            return (0.5 * self.units[stage + 1] / self.units[stage]).repeat_interleave(
                LANES
            )

        half = [
            ctx.multiply_plaintext(
                ("local", "residual", stage),
                ctx.at(xj, ctx.chain[ctx.chain.level(top) + 1]),
                factor,
                y[0].scale,
            )
            for xj in x
        ]
        pairs = [
            e.add(ctx.coef(ym), ctx.pair(half[2 * m], half[2 * m + 1]))
            for m, ym in enumerate(y)
        ]
        return ctx.refresh_pairs(pairs)

    # FFN -----------------------------------------------------------------------
    def silu(self, g: list[Ciphertext]) -> list[Ciphertext]:
        """SiLU of the gate times the per-token stream factor f_t."""
        ctx = self.ctx
        return [
            ctx.multiply_plaintext(
                ("local", "relative"),
                value,
                self.relative_ffn,
            )
            for value in evaluate_silu(ctx, g, self.silu_polynomials, self.radius)
        ]


class Head:
    """Encrypted mean squares and vocabulary projection of the last position.

    The true-unit last-token vector is gathered into slots $[0,d)$ and replicated $S/d$ times, $x_\\mathrm{rep}[s]=x[s\\bmod d]$. Output block $j$ of $S$ logits is $y_j[s]=\\sum_{k<d}\\delta^{(j)}_k[s]\\,x_\\mathrm{rep}[s+k]$ with full-slot diagonals $\\delta^{(j)}_k[s]=W_{(s+k)\\bmod d,\\,Sj+s}$, evaluated by BSGS ($k=Bg+b$) with two blocks per complex ciphertext; every plaintext holds $S$ distinct weights.
    """

    def __init__(
        self,
        ctx: Context,
        spec: R.Spec,
        weights: R.Weights[R.Int8Weight],
        ranges: Ranges,
        bos: BosValues,
        *,
        baby: int = 64,
    ) -> None:
        self.ctx, self.spec, self.baby = ctx, spec, baby
        self.units = ranges.units(bos["max_in"], device=ctx.device)
        lane0 = (torch.arange(LANES, device=ctx.device) == 0).to(torch.float64)
        self.ms_alpha = (
            lane0[None, :] / (spec.hidden * self.units[:, None] ** 2)
        ).reshape(-1)
        self.inverse_units = (1 / self.units).repeat_interleave(LANES)
        S, d = ctx.slots, spec.hidden
        self.blocks = math.ceil(spec.vocab / S)
        # W' = diag(gamma) dequantize(W), padded to whole logit blocks.
        padding = self.blocks * S - spec.vocab
        self.pending_weight: torch.Tensor | None = None
        self.weight: torch.Tensor | None = torch.nn.functional.pad(
            weights.head.values, (0, padding)
        )
        self.input_scale = weights.norm.double().to(ctx.device)
        self.output_scale = torch.nn.functional.pad(
            weights.head.scales.double(), (0, padding)
        ).to(ctx.device)
        self.name = ("local", "head")
        self.materials = Materials({})
        self.encoding: tuple[Basis, float] | None = None
        self.giants = d // baby
        column = torch.arange(d, dtype=torch.int32, device=ctx.device)[None, :]
        steps = torch.arange(baby, dtype=torch.int32, device=ctx.device)[:, None]
        self.sources = [
            ((column + baby * giant + steps) % d)[:, None, :]
            for giant in range(self.giants)
        ]
        slots = torch.arange(S, dtype=torch.int32, device=ctx.device).reshape(
            1, S // d, d
        )
        self.destinations = [
            (2 * pair * S + slots, (2 * pair + 1) * S + slots)
            for pair in range(math.ceil(self.blocks / 2))
        ]

    def encode(self, weight: torch.Tensor) -> list[Plain]:
        basis, scale = cast(tuple[Basis, float], self.encoding)
        rows = []
        for real_column, imag_column in self.destinations:
            for giant, source in enumerate(self.sources):
                real = (
                    weight[source, real_column].double()
                    * self.input_scale[source]
                    * self.output_scale[real_column]
                )
                imag = (
                    weight[source, imag_column].double()
                    * self.input_scale[source]
                    * self.output_scale[imag_column]
                )
                values = torch.complex(real, imag).reshape(self.baby, self.ctx.slots)
                values = torch.roll(values, self.baby * giant, dims=-1)
                rows.append(
                    self.ctx.engine.prepare_compressed_plaintext(
                        values, basis=basis, scale=scale
                    )
                )
        return rows

    def __call__(self, x: list[Ciphertext], materials: Materials) -> HeadOutput:
        ctx, e = self.ctx, self.ctx.engine
        S, d = ctx.slots, self.spec.hidden
        mean_square = self.mean_square(x)

        def last() -> torch.Tensor:
            return (torch.arange(S, device=ctx.device) >= (TOKENS - 1) * LANES).to(
                torch.float64
            )

        xn = self.unscale(x)
        xn = [ctx.multiply_plaintext(("last-token",), xj, last) for xj in xn]
        v = ctx.sum_rotations(
            [(xj, LANES * j - (TOKENS - 1) * LANES) for j, xj in enumerate(xn)]
        )
        r = d
        while r < S:
            v = e.add(ctx.coef(v), ctx.rotate(v, r))
            r *= 2
        return self.project(v, materials), mean_square

    def mean_square(self, x: list[Ciphertext]) -> Ciphertext:
        """Return each token's true-unit mean square in its 256-lane row."""
        ctx = self.ctx
        total = ctx.lane_sum(ctx.square_sum(x), [-(1 << j) for j in range(8)])
        total = ctx.multiply_plaintext(("head-mean-square",), total, self.ms_alpha)
        total = ctx.lane_sum(total, [1 << j for j in range(8)])
        return ctx.at(total, ctx.chain[1])

    def unscale(self, x: list[Ciphertext]) -> list[Ciphertext]:
        """Restore true hidden-state units before the vocabulary projection."""
        return [
            self.ctx.multiply_plaintext(("head-units",), value, self.inverse_units)
            for value in x
        ]

    def project(self, v: Ciphertext, materials: Materials) -> list[Ciphertext]:
        """Unnormalized logit blocks of the hidden vector replicated with period $d$."""
        ctx = self.ctx
        B = self.baby
        v = ctx.at(v, ctx.chain[ctx.chain.level(ctx.refresh_input) + 1])
        basis = v.prime_ids
        babies = ctx.rotations(v, [-b for b in range(B)], output_domain="ntt")
        p_scale = ctx.scale(ctx.chain.next(basis)) * ctx.rho(basis) / v.scale
        if self.name not in materials.values:
            self.encoding = (basis, p_scale)
            weight = self.pending_weight
            if weight is None:
                stored_weight = cast(torch.Tensor, self.weight)
                weight = stored_weight.to(ctx.device)
            materials.values[self.name] = self.encode(weight)
        rows = cast(list[Plain], materials.values[self.name])
        index = [
            (pair, g)
            for pair in range(math.ceil(self.blocks / 2))
            for g in range(self.giants)
        ]
        sums = ctx.coef(
            ctx.rescale(
                ctx.product_groups(babies, rows), ctx.scale(ctx.chain.next(basis))
            )
        ).unbind_batch()
        terms: dict[int, list] = {}
        for (pair, g), value in zip(index, sums):
            terms.setdefault(pair, []).append((value, -B * g))
        return [ctx.sum_rotations(terms[p]) for p in sorted(terms)]

    def decrypt_numerators(self, y: list[Ciphertext]) -> torch.Tensor:
        """Decrypt the unnormalized vocabulary projection."""
        e = self.ctx.engine
        parts = []
        for z in y:
            m = e.decrypt_message(self.ctx.coef(z), self.ctx.secret_key)
            parts.extend([m.real, m.imag])
        return torch.cat(parts)[: self.spec.vocab]

    def decrypt_mean_square(self, value: Ciphertext) -> torch.Tensor:
        """Decrypt one mean-square value per token."""
        slots = self.ctx.engine.decrypt_message(
            self.ctx.coef(value), self.ctx.secret_key, is_real=True
        )
        return slots.reshape(TOKENS, LANES)[:, 0]

    def decrypt(self, output: HeadOutput) -> torch.Tensor:
        numerators, mean_square = output
        return finish_logits(
            self.decrypt_numerators(numerators),
            self.decrypt_mean_square(mean_square)[-1],
            self.spec.eps,
        )


class Decoder:
    """Encrypted Llama prefill on 128 tokens; :meth:`forward` maps the encrypted embedded prompt to the encrypted logits of the last position."""

    _preencode_prefill = True

    def __init__(
        self,
        spec: R.Spec,
        *,
        weights: str = "random",
        device: torch.device | str = "cuda:0",
        ranges: Ranges,
        layers: int | None = None,
        seed: int = 0,
        graph: bool | Literal["auto"] = "auto",
        decode_only: bool = False,
    ) -> None:
        self.spec = spec
        self.cache: list[KVLayer] = []
        self.hidden: list[Ciphertext] = []
        self.prefill_stream: PlaintextStream | WeightStream
        self.ctx = Context(device, graph=graph)
        self.engine = self.ctx.engine
        for name in ("attention", "ffn", "head"):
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
        self.weights = R.load_weights(spec, weights, layers=layers, seed=seed)
        bound = max(float(silu_bounds(spec, w).max()) for w in self.weights.layers)
        ranges = replace(
            ranges, gate_cap=max(ranges.gate_cap, 258.0, float(math.ceil(bound)))
        )
        self.ranges = ranges
        bos = self.public_bos()
        radius = shared_radius(spec, self.weights.layers, ranges.gate_cap)
        self.layers = [
            Layer(self.ctx, spec, i, w, ranges, bos[i], radius)
            for i, w in enumerate(self.weights.layers)
        ]
        for layer in self.layers:
            layer.attention_materials, layer.ffn_materials = (
                Materials({}),
                Materials({}),
            )
        self.head_projection = Head(self.ctx, spec, self.weights, ranges, bos[-1])
        for layer in self.layers:
            layer.attention_linears = (layer.qkv_linear, layer.output_linear)
            layer.ffn_linears = (layer.gate_up_linear, layer.down_linear)
            layer.linears = layer.attention_linears + layer.ffn_linears
        prefill_bytes, decode_bytes = storage_bytes(
            self.ctx, spec, len(self.layers), self.layers[0].norm2.vector_refresh
        )
        self.plaintext_h2d_bytes = prefill_bytes if self._preencode_prefill else 0
        self.ctx.decode_plaintext_bytes = decode_bytes
        pairs = math.ceil(spec.vocab / (2 * self.ctx.slots))
        prefill_head = pairs * spec.hidden * len(self.ctx.chain[1]) * self.ctx.ring * 4
        decode_head_map = spec.hidden * len(self.ctx.chain[4]) * self.ctx.ring * 4
        staging = max(
            (prefill_bytes - prefill_head) // len(self.layers),
            (decode_bytes - pairs * decode_head_map) // len(self.layers),
            prefill_head,
            decode_head_map,
        )
        self.ctx.decode_staging_bytes = max(
            (decode_bytes - pairs * decode_head_map) // len(self.layers),
            decode_head_map,
        )
        if self._preencode_prefill:
            capacity = decode_bytes if decode_only else prefill_bytes + decode_bytes
            self.ctx.plaintexts = PlaintextStream(self.ctx, capacity, staging)
            self.prefill_stream = self.ctx.plaintexts
            self.weight_h2d_bytes = 0
            self.host_plaintext_arena_bytes = capacity
            self.linear_diagonals = (
                "encoded once in a pinned host arena with next-layer CUDA prefetch"
            )
        else:
            self.ctx.plaintexts = None
            linears = [linear for layer in self.layers for linear in layer.linears]
            self.prefill_stream = WeightStream(
                self.ctx, [*linears, self.head_projection]
            )
            self.weight_h2d_bytes = self.prefill_stream.weight_bytes
            self.host_plaintext_arena_bytes = 0
            self.linear_diagonals = "int8 weights are prefetched; diagonal gathering and encoding run on the computation stream"

    def public_bos(self) -> list[BosValues]:
        """Mean squares and peaks of the public BOS row at each layer's input, post-attention stream and output (input-independent under causal attention)."""
        found: list[BosValues] = []
        x = self.weights.embed[[BOS]].double()
        for w in self.weights.layers:
            x, _ = R.layer_forward(
                self.spec,
                w,
                x,
                torch.tensor([0]),
                observe=lambda o: found.append(
                    dict(
                        ms1=float(o["ms1"][0]),
                        ms2=float(o["ms2"][0]),
                        max_in=float(o["x"].abs().max()),
                        max_mid=float(o["h"].abs().max()),
                    )
                ),
            )
            found[-1]["max_out"] = float(x.abs().max())
        found.append(dict(ms1=float(x.pow(2).mean()), max_in=float(x.abs().max())))
        return found

    def create_keys(self) -> None:
        self.ctx.create_keys()

    def encrypt_input(self, ids: torch.Tensor) -> list[Ciphertext]:
        assert int(ids[0]) == BOS, "the first token is the public BOS"
        x = (
            self.weights.embed[ids].to(device=self.ctx.device, dtype=torch.float64)
            * self.layers[0].units[0][:, None]
        )
        e = self.engine
        return [
            e.encrypt_message(
                v,
                cast(PublicKey, self.ctx.public_key),
                basis=self.ctx.refresh_output,
            )
            for v in pack(x, hidden_layout(self.spec.hidden, device=self.ctx.device))
        ]

    def prepare(self, x: list[Ciphertext]) -> HeadOutput:
        """Encode plaintexts and generate the rotation keys of this circuit by one Eager pass."""
        previous = knobs.compile_disable
        knobs.compile_disable, self.ctx.generating = True, True
        try:
            return self.forward(x)
        finally:
            knobs.compile_disable, self.ctx.generating = previous, False

    def forward(self, x: list[Ciphertext]) -> HeadOutput:
        """Evaluate shared layer programs with prefetched operation-ready plaintexts."""
        self.cache = []
        stream = self.prefill_stream
        stream.prefetch(self.layers[0].linears)
        for index, layer in enumerate(self.layers):
            following = (
                self.layers[index + 1].linears
                if index + 1 < len(self.layers)
                else (self.head_projection,)
            )
            stream.prefetch(following, (index + 1) % 2)
            with stream.bind(layer.attention_linears, layer.attention_materials):
                if self.ctx.generating:
                    h, xn, kv = self._attention(layer, x, layer.attention_materials)
                else:
                    h, xn, kv = self.attention(x, layer.attention_materials)
            if not self.ctx.generating and not knobs.compile_disable:
                kv = (
                    [value.clone() for value in kv[0]],
                    [value.clone() for value in kv[1]],
                )
            self.cache.append(kv)
            with stream.bind(layer.ffn_linears, layer.ffn_materials):
                if self.ctx.generating:
                    x = self._ffn(layer, h, xn, layer.ffn_materials)
                else:
                    x = self.ffn(h, xn, layer.ffn_materials)
        self.hidden = x
        with stream.bind((self.head_projection,), self.head_projection.materials):
            return self.head(x, self.head_projection.materials)

    def _attention(
        self, layer: Layer, x: list[Ciphertext], materials: Materials
    ) -> tuple[list[Ciphertext], list[Ciphertext], KVLayer]:
        self.ctx.bound = m = materials.values
        xn = layer.attention_input(x)
        parts, kv = layer.attention_core(layer.qkv_linear(m, xn))
        h, xn = layer.attention_output(
            x, layer.output_linear(m, parts, self.ctx.scale(self.ctx.refresh_input))
        )
        return h, xn, kv

    def _ffn(
        self,
        layer: Layer,
        h: list[Ciphertext],
        xn: list[Ciphertext],
        materials: Materials,
    ) -> list[Ciphertext]:
        self.ctx.bound = m = materials.values
        a = layer.ffn_hidden(layer.gate_up_linear(m, xn))
        return layer.ffn_output(
            h, layer.down_linear(m, a, self.ctx.scale(self.ctx.refresh_input))
        )

    def attention(
        self, x: list[Ciphertext], materials: Materials
    ) -> tuple[list[Ciphertext], list[Ciphertext], KVLayer]:
        """Attention and RMSNorm with the current layer's plaintext arguments."""
        return self._attention(self.layers[0], x, materials)

    def ffn(
        self, h: list[Ciphertext], xn: list[Ciphertext], materials: Materials
    ) -> list[Ciphertext]:
        """SwiGLU and residual with the current layer's plaintext arguments."""
        return self._ffn(self.layers[0], h, xn, materials)

    def head(self, x: list[Ciphertext], materials: Materials) -> HeadOutput:
        self.ctx.bound = materials.values
        return self.head_projection(x, materials)

    def decrypt_logits(self, y: HeadOutput) -> torch.Tensor:
        return self.head_projection.decrypt(y)

    def decrypt_hidden(self, x: list[Ciphertext]) -> torch.Tensor:
        e = self.engine
        blocks = [
            e.decrypt_message(
                self.ctx.coef(v), self.ctx.secret_key, is_real=True
            ).reshape(TOKENS, LANES)
            for v in x
        ]
        return torch.cat(blocks, dim=1) / self.layers[-1].units[2][:, None]
