"""Ciphertext/plaintext BSGS linear maps with shared baby rotations."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Literal

import torch
from fhelium.eager import Engine
from fhelium.values import (
    Ciphertext,
    CompressedPlaintext,
    Plaintext,
    RotationKey,
    SecretKey,
)


def contiguous_lanes(
    features: int, lanes: int, device: torch.device | str | None = None
) -> list[torch.Tensor]:
    """Lane maps of consecutive feature blocks: ciphertext ``i`` holds features ``[i*lanes, (i+1)*lanes)``; ``-1`` marks empty lanes."""
    f = torch.arange(math.ceil(features / lanes) * lanes, device=device)
    return [torch.where(c < features, c, -1) for c in f.reshape(-1, lanes)]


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
        self._blocks = [block.cpu() for block in self._blocks]
        self.bias = (
            None if bias is None else [None if v is None else v.cpu() for v in bias]
        )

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


class BsgsLinear(DiagonalBsgs):
    """Token-major matrix product $Y=XW$ as a :class:`DiagonalBsgs`.

    Every ciphertext holds all $T$ tokens in token-major order, slot $tL+f$ with $L=S/T$ lanes. Lane map ``inputs[i][f]`` names the feature of $X$ in lane $f$ of input $i$ and ``outputs[o][f]`` the feature of $Y$ in lane $f$ of output $o$ (``-1`` for an empty lane); the default maps are consecutive feature blocks. The diagonals are $d^{(io)}_k[f]=W_{\\mathrm{in}_i[f-k],\\,\\mathrm{out}_o[f]}$ for $0\\le f-k<L$, $|k|<L$. With ``pairs``, output group $(o_1,o_2)$ uses $d^{(io_1)}+\\mathrm{i}\\,d^{(io_2)}$ and returns $Y_{o_1}+\\mathrm{i}Y_{o_2}$ in one ciphertext; ``groups`` lists the output groups in result order.
    """

    def __init__(
        self,
        engine: Engine,
        weight: torch.Tensor,
        *,
        tokens: int = 128,
        basis: tuple[int, ...],
        inputs: Sequence[torch.Tensor] | None = None,
        outputs: Sequence[torch.Tensor] | None = None,
        pairs: Sequence[Sequence[int]] | None = None,
        bias: torch.Tensor | None = None,
        device: torch.device | str = "cuda",
        baby: int | None = None,
        baby_candidates: Iterable[int] = (),
        output_chunk: int | None = None,
    ) -> None:
        L = engine.num_slots // tokens
        d_in, d_out = weight.shape
        inputs = (
            contiguous_lanes(d_in, L, weight.device)
            if inputs is None
            else [x.to(weight.device) for x in inputs]
        )
        outputs = (
            contiguous_lanes(d_out, L, weight.device)
            if outputs is None
            else [x.to(weight.device) for x in outputs]
        )
        self.groups = (
            [(o,) for o in range(len(outputs))]
            if pairs is None
            else [tuple(p) for p in pairs]
        )
        f = torch.arange(L, device=weight.device)
        k = torch.arange(-(L - 1), L, device=weight.device)[:, None]
        src = f[None, :] - k
        valid = (src >= 0) & (src < L)
        src = torch.clamp(src, 0, L - 1)
        padded = torch.zeros(
            (d_in + 1, d_out + 1), dtype=torch.float64, device=weight.device
        )
        padded[:d_in, :d_out] = weight
        diagonals = {}
        for n, group in enumerate(self.groups):
            for i, fi in enumerate(inputs):
                parts = [
                    torch.where(valid, padded[fi[src], outputs[o][None, :]], 0.0)
                    for o in group
                ]
                full = parts[0] if len(parts) == 1 else parts[0] + 1j * parts[1]
                nonzero = torch.nonzero(full.abs().sum(dim=1), as_tuple=True)[0]
                if len(nonzero):
                    diagonals[i, n] = {
                        int(j) - (L - 1): full[j] for j in nonzero.tolist()
                    }
        lane_bias = None
        if bias is not None:
            lane = [
                torch.where(o >= 0, bias[torch.clamp_min(o, 0)], 0.0) for o in outputs
            ]
            lane_bias = [
                lane[g[0]] if len(g) == 1 else lane[g[0]] + 1j * lane[g[1]]
                for g in self.groups
            ]
        super().__init__(
            engine,
            diagonals,
            period=L,
            basis=basis,
            outputs=len(self.groups),
            bias=lane_bias,
            device=device,
            baby=baby,
            baby_candidates=baby_candidates,
            output_chunk=output_chunk,
        )
