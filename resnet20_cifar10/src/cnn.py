r"""Multiplexed CHW slot layouts, convolutions as generalized-diagonal maps, and the CKKS context shared by the CNN workloads.

**Layouts.** A :class:`Layout` places a tensor of ``channels × height × width`` values in the slots of one or more ciphertexts with $S$ slots. With gap $g$ (the multiplexed packing of Lee et al.), $g^2$ channels share one physical plane of $gH\times gW$ slots: channel $c$ occupies plane $\lfloor c/g^2\rfloor$ and the sub-lattice offset $(a,b)=(\lfloor (c\bmod g^2)/g\rfloor,\,c\bmod g)$, so element $(c,h,w)$ is at plane slot $(gh+a)\,gW+gw+b$. Planes are contiguous, ``planes_per_ciphertext`` per ciphertext. A layout whose planes fit in one ciphertext has period $P$, the smallest power of two holding them, and the message is repeated $S/P$ times.

**Maps.** A linear map from layout $A$ (input ciphertexts $x_i$, period $P_A$) to layout $B$ is
$$y_o=\sum_i\sum_k d^{(io)}_k\odot\mathrm{Rot}_k(x_i),$$
with $\mathrm{Rot}_k$ following ``torch.roll(..., shifts=k)``. Every weight $W_{e'e}$ from input element $e$ at slot $j$ to output element $e'$ at slot $s$ (every repetition of $e'$ in $B$) contributes to $d_k[s]$ with $k=(s-j)\bmod P_A$, which is valid because $x_i$ is $P_A$-periodic. Zero padding and stride are entries that do not exist, so a strided convolution into a gap-$2g$ layout keeps offsets independent of the output position. All diagonals are periodic with $U=\max(P_A,P_B)$ and are encoded as compressed plaintexts of one period. :class:`DiagonalMap` evaluates the map with the shared baby-step/giant-step evaluator :class:`DiagonalBsgs` (baby $b=k\bmod M$, giant $g=k-b$, $M$ chosen over powers of two and plane-width multiples; one rescale, basis $B_\ell\to B_{\ell-1}$).

**Shared programs.** A compiled program depends on the map structure (input basis, period, baby modulus, the (output, giant step, baby terms) rows and the bias pattern), and the plaintexts and rotation keys of a layer are call arguments. :meth:`Context.program` keeps one compiled callable per structure key, so layers of equal shape and layout run one specialization with their own materials.

**Context.** :class:`Context` holds an Engine with a custom 35-bit application chain (int32 residues, approximately 35-bit application scale, refresh from zero to 13 remaining rescale levels), the real-message ``3/38`` bootstrap with an encapsulated sparse intermediate secret, one sparse-slot plan per activation period (16384, 8192, 4096: a refresh evaluates its transforms over one period after $\log_2(S/n)$ SubSum rotations and keeps the period), rotation keys generated while preparing, and arithmetic helpers.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass
from typing import Literal, SupportsFloat, cast

import torch
from fhelium import bootstrap
from fhelium import compile as fc
from fhelium.algorithms import polynomial as P
from fhelium.eager import Engine
from fhelium.values import (
    Ciphertext,
    CompressedPlaintext,
    Plaintext,
    RotationKey,
    SecretKey,
)

from .parameters import build_parameters

type EncodedPlaintext = Plaintext | CompressedPlaintext
type PlaintextRows = list[list[EncodedPlaintext]]
type BiasPlaintexts = list[EncodedPlaintext | None] | None
type MapMaterials = tuple[PlaintextRows, BiasPlaintexts, dict[int, RotationKey]]


class DiagonalBsgs:
    """BSGS evaluation of a linear map given by its rotation diagonals, with baby rotations shared by all outputs.

    ``diagonals[(i, o)][k]`` is one period (length ``period``) of the plaintext diagonal applied to $\\operatorname{Rot}_k(X_i)$ for output $o$, where $\\operatorname{Rot}$ follows ``torch.roll(..., shifts=k)`` on the full slot vector and $k$ is a signed slot offset:

    $$Y_o=\\sum_{(i,k)}d^{(io)}_k\\odot\\operatorname{Rot}_k(X_i)=\\sum_g\\operatorname{Rot}_g\\Big(\\sum_{(i,b)}\\operatorname{Rot}_{-g}\\big(d^{(io)}_{g+b}\\big)\\odot\\operatorname{Rot}_b(X_i)\\Big),$$

    with baby $b=k\\bmod m$ and giant $g=k-b$. The baby modulus $m$ minimizes the rotation count $\\sum_i(|B_i|-1)+\\sum_o|G_o\\setminus\\{0\\}|$ over powers of two and ``baby_candidates``. Each input receives its baby rotations in one hoisted group (NTT output); each nonzero $(o,g)$ inner sum covers only the babies it uses, and rows with the same support share one :meth:`Engine.sum_plaintext_product_groups` call; the giants of one output share one ModDown and the rescale through :meth:`Engine.sum_rotations` (basis $B_\\ell\\to B_{\\ell-1}$); an optional per-output bias (one period) is added after the rescale. Diagonals and bias are period-``period`` compressed plaintexts; complex diagonals give complex outputs. The inner sums use the Engine default grouped plaintext-product implementation.
    """

    plaintexts: PlaintextRows
    bias_plaintexts: BiasPlaintexts
    keys: dict[int, RotationKey]
    bias: list[torch.Tensor | None] | None
    target: float
    in_scale: float

    def __init__(
        self,
        engine: Engine,
        diagonals: dict[tuple[int, int], dict[int, torch.Tensor]],
        *,
        period: int,
        basis: tuple[int, ...],
        outputs: int | None = None,
        bias: Sequence[torch.Tensor | None] | None = None,
        baby: int | None = None,
        baby_candidates: Iterable[int] = (),
        output_chunk: int | None = None,
        device: torch.device | str = "cuda",
    ) -> None:
        self.engine, self.basis, self.device, self.period = (
            engine,
            basis,
            torch.device(device),
            period,
        )
        self.plaintexts = []
        self.bias_plaintexts = None
        self.keys = {}
        self.slots = engine.num_slots
        entries = [
            (i, o, k, v.to(device=self.device))
            for (i, o), ds in diagonals.items()
            for k, v in ds.items()
            if bool(v.any())
        ]
        self.inputs = 1 + max((i for i, _, _, _ in entries))
        self.outputs = (
            outputs if outputs is not None else 1 + max((o for _, o, _, _ in entries))
        )
        span = max((abs(k) for _, _, k, _ in entries)) + 1

        def cost(m: int) -> int:
            babies = {(i, k % m) for i, _, k, _ in entries}
            giants = {(o, k - k % m) for _, o, k, _ in entries}
            return len({x for x in babies if x[1]}) + len(
                {x for x in giants if x[1] % self.slots}
            )

        candidates = {1 << j for j in range(int(math.log2(span)) + 2)} | set(
            baby_candidates
        )
        self.baby = m = baby or min(sorted(candidates), key=cost)
        self.babies = {
            i: sorted({k % m for j, _, k, _ in entries if j == i})
            for i in range(self.inputs)
        }
        offset, self.term_index = (0, {})
        for i in range(self.inputs):
            for b in self.babies[i]:
                self.term_index[i, b] = offset
                offset += 1
        grouped: dict[tuple[int, int], dict[int, torch.Tensor]] = {}
        for i, o, k, v in entries:
            b = k % m
            g = k - b
            row = grouped.setdefault((o, g), {})
            t = self.term_index[i, b]
            row[t] = row.get(t, 0) + torch.roll(v, shifts=-(g % period))
        self.rows: list[tuple[int, int, tuple[int, ...]]] = []
        self._blocks: list[torch.Tensor] = []
        for o, g in sorted(grouped):
            terms = sorted((t for t, v in grouped[o, g].items() if bool(v.any())))
            if terms:
                self.rows.append((o, g, tuple(terms)))
                self._blocks.append(torch.stack([grouped[o, g][t] for t in terms]))
        self.supports = [r[2] for r in self.rows]
        self.plaintext_products = sum((len(t) for t in self.supports))
        self.output_chunk = output_chunk or self.outputs
        self.support_groups: list[dict[tuple[int, ...], list[int]]] = []
        self.output_groups: list[dict[int, list[tuple[int, int]]]] = []
        for start in range(0, self.outputs, self.output_chunk):
            support: dict[tuple[int, ...], list[int]] = {}
            outputs_by_row: dict[int, list[tuple[int, int]]] = {}
            for n, (o, g, terms) in enumerate(self.rows):
                if start <= o < start + self.output_chunk:
                    support.setdefault(terms, []).append(n)
                    outputs_by_row.setdefault(o, []).append((n, g % self.slots))
            self.support_groups.append(support)
            self.output_groups.append(outputs_by_row)
        self.bias = None if bias is None else list(bias)

    def rotation_steps(self) -> list[int]:
        steps = {b for bs in self.babies.values() for b in bs} | {
            g % self.slots for _, g, _ in self.rows
        }
        return sorted(steps - {0})

    def create_keys(self, secret_key: SecretKey) -> dict[int, RotationKey]:
        """Rotation keys for the input basis."""
        self.keys = {
            s: self.engine.create_rotation_key(s, secret_key, source_basis=self.basis)
            for s in self.rotation_steps()
        }
        return self.keys

    def prepare(
        self, input_scale: float | None = None, scale: float | None = None
    ) -> None:
        """Encode diagonals so that the output has actual scale ``scale`` (using the next chain basis scale when omitted); the float diagonals are released."""
        cfg, d = (self.engine.parameters, self.basis)
        self.in_scale = cfg.chain.scale(d) if input_scale is None else input_scale
        self.target = cfg.chain.scale(cfg.chain.next(d)) if scale is None else scale
        p_scale = self.target * float(cfg.rescale_divisor(d)) / self.in_scale

        def encode(
            v: torch.Tensor,
            *,
            basis: tuple[int, ...],
            scale: float,
            polynomial_domain: Literal["ntt", "coefficient"] = "ntt",
        ) -> EncodedPlaintext:
            return self.engine.prepare_compressed_plaintext(
                v.to(device=self.device),
                basis=basis,
                scale=scale,
                polynomial_domain=polynomial_domain,
            )

        self.plaintexts = [
            list(encode(block, basis=d, scale=p_scale).unbind_batch())
            for block in self._blocks
        ]
        self._blocks = []
        self.bias_plaintexts = (
            None
            if self.bias is None
            else [
                None
                if v is None or not bool(v.any())
                else encode(
                    v,
                    basis=cfg.chain.next(d),
                    scale=self.target,
                    polynomial_domain="coefficient",
                )
                for v in self.bias
            ]
        )
        self.bias = None

    def __call__(self, xs: list[Ciphertext]) -> list[Ciphertext]:
        return self.apply(xs, self.plaintexts, self.keys, self.bias_plaintexts)

    def apply(
        self,
        xs: list[Ciphertext],
        plaintexts: PlaintextRows,
        keys: dict[int, RotationKey],
        bias_plaintexts: BiasPlaintexts = None,
    ) -> list[Ciphertext]:
        """Evaluate this map's structure with the given materials: ``plaintexts`` per row, ``keys`` by rotation step and ``bias_plaintexts`` per output (``None`` entries skip)."""
        e = self.engine
        babies = []
        for i, x in enumerate(xs):
            x = (
                x
                if x.polynomial_domain == "coefficient"
                else e.ntt_domain_to_coefficient_domain(x)
            )
            steps = self.babies[i]
            rotated = iter(
                e.rotate_many_with_keys(
                    x, [keys[b] for b in steps if b], output_domain="ntt"
                )
                if any(steps)
                else ()
            )
            babies.extend(
                (
                    e.coefficient_domain_to_ntt_domain(x) if b == 0 else next(rotated)
                    for b in steps
                )
            )
        outputs = []
        for support, output_terms in zip(self.support_groups, self.output_groups):
            sums: dict[int, Ciphertext] = {}
            for terms, rows in support.items():
                values = e.sum_plaintext_product_groups(
                    [babies[t] for t in terms], [plaintexts[n] for n in rows]
                )
                sums.update(zip(rows, values.unbind_batch()))
            terms_by_output = {
                o: [
                    (
                        e.ntt_domain_to_coefficient_domain(sums[n]),
                        keys[step] if step else None,
                    )
                    for n, step in rows
                ]
                for o, rows in output_terms.items()
            }
            for o, rotations in terms_by_output.items():
                y = e.reinterpret_at_scale(
                    e.sum_rotations(rotations, rescale=True), self.target
                )
                bias = None if bias_plaintexts is None else bias_plaintexts[o]
                if bias is not None:
                    y = e.add_plaintext(y, bias)
                outputs.append(y)
        return outputs


SLOTS = 32768
PERIODS = (16384, 8192, 4096)  # activation periods of stages 1-3


def _pow2(n: int) -> int:
    return 1 << max(0, (n - 1).bit_length())


@dataclass(frozen=True)
class Layout:
    channels: int
    height: int
    width: int
    gap: int = 1
    slots: int = SLOTS
    planes_per_ciphertext: int | None = None

    @property
    def plane_width(self) -> int:
        return self.width * self.gap

    @property
    def plane(self) -> int:
        return self.height * self.gap * self.plane_width

    @property
    def planes(self) -> int:
        return -(-self.channels // self.gap**2)

    @property
    def per_ciphertext(self) -> int:
        return self.planes_per_ciphertext or self.planes

    @property
    def ciphertexts(self) -> int:
        return -(-self.planes // self.per_ciphertext)

    @property
    def period(self) -> int:
        period = _pow2(self.per_ciphertext * self.plane)
        assert period <= self.slots, self
        return period

    def positions(
        self, device: torch.device | str | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Ciphertext index and slot of every element, each [C, H, W]."""
        g = self.gap
        c, h, w = torch.meshgrid(
            *(
                torch.arange(n, device=device)
                for n in (self.channels, self.height, self.width)
            ),
            indexing="ij",
        )
        plane, sub = c // g**2, c % g**2
        slot = (
            (plane % self.per_ciphertext) * self.plane
            + (g * h + sub // g) * self.plane_width
            + g * w
            + sub % g
        )
        return plane // self.per_ciphertext, slot

    def pack(self, tensor: torch.Tensor) -> list[torch.Tensor]:
        ct, slot = self.positions(tensor.device)
        out = [
            torch.zeros(self.period, dtype=torch.float64, device=tensor.device)
            for _ in range(self.ciphertexts)
        ]
        for i, vector in enumerate(out):
            mask = ct == i
            vector[slot[mask]] = tensor[mask].to(torch.float64)
        return [v.repeat(self.slots // self.period) for v in out]

    def unpack(self, vectors: list[torch.Tensor]) -> torch.Tensor:
        ct, slot = self.positions(vectors[0].device)
        values = torch.stack([v[: self.period] for v in vectors])
        return values[ct, slot]


@dataclass
class Diagonals:
    """Map diagonals ``d[(i, o)][k]`` (length ``period``) with input period ``input_period``."""

    diagonals: dict[tuple[int, int], dict[int, torch.Tensor]]
    period: int
    input_period: int
    inputs: int
    outputs: int


def triplet_diagonals(
    out_ct: torch.Tensor,
    out_slot: torch.Tensor,
    in_ct: torch.Tensor,
    in_slot: torch.Tensor,
    value: torch.Tensor,
    *,
    period: int,
    input_period: int,
    inputs: int,
    outputs: int,
) -> Diagonals:
    """Accumulate weights ``value`` from input slots to output slots (all within one period ``period``) into diagonals."""
    k = (out_slot - in_slot) % input_period
    key = (in_ct * outputs + out_ct) * input_period + k
    unique, inverse = torch.unique(key, sorted=True, return_inverse=True)
    dense = torch.zeros((len(unique), period), dtype=torch.float64, device=value.device)
    dense.index_put_((inverse, out_slot), value.to(torch.float64), accumulate=True)
    result: dict[tuple[int, int], dict[int, torch.Tensor]] = {}
    for row, u in zip(dense, unique.tolist()):
        if not row.any():
            continue
        k = int(u % input_period)
        pair = divmod(int(u // input_period), outputs)
        k = k - input_period if k > input_period // 2 else k
        result.setdefault(pair, {})[k] = row
    return Diagonals(result, period, input_period, inputs, outputs)


def conv_diagonals(
    weight: torch.Tensor,
    stride: int,
    padding: int,
    source: Layout,
    target: Layout,
    groups: int = 1,
) -> Diagonals:
    """Diagonals of ``conv2d(x, weight, stride, padding, groups)`` from ``source`` to ``target``."""
    out_channels, group_in, kh, kw = weight.shape
    per_group = out_channels // groups
    period = max(source.period, target.period)
    in_ct, in_slot = source.positions(weight.device)
    out_ct, out_slot = target.positions(weight.device)
    o, h, w = torch.meshgrid(
        *(
            torch.arange(n, device=weight.device)
            for n in (out_channels, target.height, target.width)
        ),
        indexing="ij",
    )
    o, h, w, oc, os_ = (a.reshape(-1) for a in (o, h, w, out_ct, out_slot))
    parts = []
    for r in range(period // target.period):
        s = os_ + r * target.period
        for ci in range(group_in):
            c = (o // per_group) * group_in + ci
            for dy in range(kh):
                for dx in range(kw):
                    y, x = h * stride + dy - padding, w * stride + dx - padding
                    valid = (
                        (y >= 0) & (y < source.height) & (x >= 0) & (x < source.width)
                    )
                    value = weight[o[valid], ci, dy, dx]
                    keep = value != 0
                    sel = torch.nonzero(valid, as_tuple=True)[0][keep]
                    parts.append(
                        (
                            oc[sel],
                            s[sel],
                            in_ct[c[sel], y[sel], x[sel]],
                            in_slot[c[sel], y[sel], x[sel]],
                            value[keep],
                        )
                    )
    arrays = [torch.cat(a) for a in zip(*parts)]
    return triplet_diagonals(
        *arrays,
        period=period,
        input_period=source.period,
        inputs=source.ciphertexts,
        outputs=target.ciphertexts,
    )


class Context:
    """Engine, keys, the prepared bootstrap and arithmetic helpers."""

    def __init__(
        self,
        device: torch.device | str,
        intermediate_weight: int = 48,
        periods: tuple[int, ...] = (SLOTS,),
        execution: Literal["eager", "compile", "graph"] = "graph",
    ) -> None:
        self.graph = execution == "graph"
        self.device = torch.device(device)
        self.engine = e = Engine(
            parameters=build_parameters(),
            allow_automatic_key_generation=False,
        )
        self.slots = e.num_slots
        self.intermediate_weight = intermediate_weight
        # One bootstrap plan per activation period; a refresh keeps the layout's period.
        self.plans = {
            period: bootstrap.plan(
                e,
                "3/38",
                intermediate_weight=intermediate_weight,
                message_domain="real",
                slots=period,
            )
            for period in periods
        }
        self.plan = self.plans[periods[0]]
        self.secret_key = e.create_secret_key(device=self.device)
        self.public_key = e.create_public_key(self.secret_key)
        self.chain = e.parameters.chain
        self.source_basis, self.output_basis = (
            self.plan.source_basis,
            self.plan.output_basis,
        )
        self.rotation_keys: dict[tuple[int, tuple[int, ...]], RotationKey] = {}
        self.generating = False
        self.blocked = P.BlockedChebyshevPlan()
        self.programs: dict[Hashable, fc.CompiledCallable[..., list[Ciphertext]]] = {}

    def program(
        self,
        key: Hashable,
        source: Callable[..., list[Ciphertext]],
        *,
        graph: bool | Literal["auto"] = "auto",
    ) -> fc.CompiledCallable[..., list[Ciphertext]]:
        """The compiled callable shared by every caller with structure ``key``; ``source`` and the :func:`fhelium.compile.compile` ``options`` define it on first use."""
        if key not in self.programs:
            self.programs[key] = fc.compile(
                source,
                graph=self.graph if graph == "auto" else graph,
                on_miss="compile",
            )
        return self.programs[key]

    def scale(self, basis: tuple[int, ...]) -> float:
        return self.chain.scale(basis)

    def rho(self, basis: tuple[int, ...]) -> float:
        return float(self.engine.parameters.rescale_divisor(basis))

    def create_keys(self) -> None:
        e, sk = self.engine, self.secret_key
        for plan in self.plans.values():
            bootstrap.create_evaluation_keys(e, plan, sk, into=e.keys)
        for basis in self.chain.bases[1 : self.chain.level(self.output_basis) + 1]:
            e.keys.add(
                e.create_relinearization_key(sk, source_basis=basis, device=self.device)
            )
        like = e.encrypt_message(
            torch.zeros(self.slots, dtype=torch.float64, device=self.device),
            self.public_key,
            basis=self.source_basis,
        )
        self.prepared = {
            period: bootstrap.prepare(e, plan, like)
            for period, plan in self.plans.items()
        }

    def encrypt(
        self, vectors: list[torch.Tensor], basis: tuple[int, ...] | None = None
    ) -> list[Ciphertext]:
        return [
            self.engine.encrypt_message(
                v.to(device=self.device),
                self.public_key,
                basis=self.output_basis if basis is None else basis,
            )
            for v in vectors
        ]

    def decrypt(self, values: list[Ciphertext]) -> list[torch.Tensor]:
        return [
            self.engine.decrypt_message(self.coef(v), self.secret_key, is_real=True)
            for v in values
        ]

    # domain, basis and scale helpers ----------------------------------------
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
        self, x: Ciphertext, basis: tuple[int, ...], factor: float = 1.0
    ) -> Ciphertext:
        """``factor * x`` on ``basis`` with its default scale after a constant product and one rescale."""
        x = self.at(x, self.chain[self.chain.level(basis) + 1])
        target = self.scale(basis)
        return self.settle(
            self.engine.multiply_constant(x, factor, rescale=True, output_scale=target),
            target,
        )

    def multiply(
        self, a: Ciphertext, b: Ciphertext, scale: float | None = None
    ) -> Ciphertext:
        basis = min((a.prime_ids, b.prime_ids), key=self.chain.level)
        y = self.engine.relinearize(
            self.engine.multiply(
                self.ntt(self.at(a, basis)), self.ntt(self.at(b, basis))
            ),
            rescale=True,
        )
        return y if scale is None else self.settle(y, scale)

    def key(self, step: int, basis: tuple[int, ...]) -> RotationKey:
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

    def refresh(self, x: Ciphertext, period: int = SLOTS) -> Ciphertext:
        """Bootstrap a real ``period``-periodic ciphertext from ``source_basis`` to ``output_basis``."""
        if x.prime_ids != self.source_basis:
            x = self.move(x, self.source_basis)
        return self.prepared[period](
            self.coef(self.settle(x, self.scale(self.source_basis)))
        )


def materials(b: DiagonalBsgs) -> MapMaterials:
    """The per-layer arguments of a shared map program: plaintexts, bias plaintexts and rotation keys."""
    return b.plaintexts, b.bias_plaintexts, b.keys


def structure(b: DiagonalBsgs) -> tuple[Hashable, ...]:
    """The structure key of a prepared map: maps with equal keys share one compiled program."""
    bias = (
        None
        if b.bias_plaintexts is None
        else tuple(v is None for v in b.bias_plaintexts)
    )
    return (
        b.basis,
        b.period,
        b.baby,
        b.outputs,
        b.target,
        tuple(tuple(v) for v in b.babies.values()),
        tuple(b.rows),
        bias,
    )


def template(b: DiagonalBsgs) -> DiagonalBsgs:
    """A structure-only copy of ``b`` for :func:`run_with`."""
    t = copy.copy(b)
    t.plaintexts = []
    t.bias_plaintexts = None
    t.keys = {}
    t._blocks = []
    t.bias = None
    return t


def run_with(
    t: DiagonalBsgs, xs: list[Ciphertext], m: MapMaterials
) -> list[Ciphertext]:
    return t.apply(xs, m[0], m[2], m[1])


def prepare_map(
    ctx: Context,
    b: DiagonalBsgs,
    *,
    graph: bool | Literal["auto"] = "auto",
) -> fc.CompiledCallable[..., list[Ciphertext]]:
    """Prepare the callable shared by maps with the same fixed structure."""
    key = ("map", structure(b))
    if key not in ctx.programs:
        t = template(b)

        def diagonal_map(xs: list[Ciphertext], m: MapMaterials) -> list[Ciphertext]:
            return run_with(t, xs, m)

        ctx.program(key, diagonal_map, graph=graph)
    return ctx.programs[key]


class DiagonalMap:
    """A convolution map evaluated by the shared :class:`DiagonalBsgs`; keys come from the :class:`Context` and plaintexts are encoded on the first (Eager) call for the input's actual scale."""

    def __init__(
        self,
        ctx: Context,
        name: str,
        d: Diagonals,
        *,
        widths: tuple[int, ...] = (),
        bias: list[torch.Tensor] | None = None,
    ) -> None:
        self.ctx, self.name, self.period = ctx, name, d.period
        candidates = {
            w << t
            for w in widths
            for t in range(d.input_period.bit_length())
            if w << t <= d.input_period
        }
        self.diagonal_count = sum(len(v) for v in d.diagonals.values())
        self.bsgs = DiagonalBsgs(
            ctx.engine,
            d.diagonals,
            period=d.period,
            basis=ctx.chain[-1],
            outputs=d.outputs,
            baby_candidates=candidates,
            bias=None if bias is None else [b[: d.period] for b in bias],
            device=ctx.device,
        )
        self.key: tuple[Hashable, ...]
        self.call: fc.CompiledCallable[..., list[Ciphertext]]
        self.prepared = False

    @property
    def rotation_count(self) -> int:
        b = self.bsgs
        return sum(sum(1 for s in bs if s) for bs in b.babies.values()) + sum(
            1 for _, g, _ in b.rows if g % b.slots
        )

    def ensure(self, xs: list[Ciphertext]) -> None:
        """Encode the plaintexts for the input basis and actual scale and bind the rotation keys on the first (Eager) call."""
        if not self.prepared:
            bsgs, basis = self.bsgs, xs[0].prime_ids
            bsgs.basis = basis
            bsgs.keys = {s: self.ctx.key(s, basis) for s in bsgs.rotation_steps()}
            bsgs.prepare(input_scale=xs[0].scale)
            self.key = structure(bsgs)
            self.call = prepare_map(self.ctx, bsgs)
            self.prepared = True

    @property
    def materials(self) -> MapMaterials:
        return materials(self.bsgs)

    def template(self) -> DiagonalBsgs:
        return template(self.bsgs)

    def __call__(self, xs: list[Ciphertext]) -> list[Ciphertext]:
        """The map through the program shared by maps of equal structure."""
        self.ensure(xs)
        return self.call(xs, self.materials)

    def plaintext_bytes(self) -> int:
        items = [p for row in self.bsgs.plaintexts for p in row] + [
            p for p in self.bsgs.bias_plaintexts or () if p is not None
        ]
        payloads = [cast(torch.Tensor, p.data) for p in items]
        return sum(data.numel() * data.element_size() for data in payloads)


class Relu:
    r"""$\mathrm{ReLU}_R(z)/R=u\,h(u)$ on the normalized input $u=z/R$ (consuming $L_1+L_2+1$ rescale levels).

    $h=\tfrac12(1+p_2(p_1(u)))$ is evaluated by blocked Chebyshev plans; the last stage requests the output scale at which the final ciphertext product reaches the configured scale of its output basis, and the product keeps the actual scale FHElium returns. The preparation pass encodes each stage for its input basis, input scale and requested output scale; subsequent evaluations reuse those materials.
    """

    def __init__(self, ctx: Context, stages: Iterable[Iterable[SupportsFloat]]) -> None:
        self.ctx = ctx
        self.polynomials = [
            P.Polynomial("chebyshev", tuple(float(c) for c in s), name=f"sign{n}")
            for n, s in enumerate(stages)
        ]
        self.consumed_levels = (
            sum(ctx.blocked.consumed_levels(p) for p in self.polynomials) + 1
        )
        self.prepared: list[
            dict[tuple[tuple[int, ...], float, float | None], P.PreparedPolynomial]
        ] = [{} for _ in self.polynomials]

    def __call__(self, u: Ciphertext) -> Ciphertext:
        ctx, e = self.ctx, self.ctx.engine
        s = u
        for n, p in enumerate(self.polynomials):
            out_basis = ctx.chain[
                ctx.chain.level(s.prime_ids) - ctx.blocked.consumed_levels(p)
            ]
            scale = None
            if n == len(self.polynomials) - 1:
                # A modulus switch between non-nested bases changes the actual scale, so the target uses u at the product basis.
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
        return ctx.multiply(u, s)
