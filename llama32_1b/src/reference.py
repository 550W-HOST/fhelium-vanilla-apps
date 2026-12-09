"""Llama decoder shapes, weights and clear-text float64 reference forwards.

:class:`Spec` holds the architecture of one checkpoint (:data:`LLAMA32_1B`, :data:`LLAMA3_8B`). :func:`load_weights` returns the transformer tensors of the Hugging Face checkpoint (``pretrained``) or random tensors of the same shapes (``random``). :func:`prefill` and :func:`decode` evaluate the dequantized model in float64 with a key/value cache; linear weights are stored as ``[in, out]`` so that $y=xW$.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypedDict, overload

import torch

CACHE_ROOT = Path(os.environ.get("FHELIUM_GALLERY_CACHE", Path.cwd() / ".cache"))
ROOT = CACHE_ROOT


@dataclass(frozen=True)
class Spec:
    name: str
    repository: str
    revision: str
    hidden: int
    ffn: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab: int
    rope_theta: float
    rope_scaling: dict[str, float] | None = field(default=None, hash=False)
    eps: float = 1e-05
    tied: bool = False
    eos_token: int = 128001

    @property
    def cache(self) -> Path:
        return ROOT / self.name


LLAMA32_1B = Spec(
    "llama32_1b",
    "meta-llama/Llama-3.2-1B",
    "4e20de362430cd3b72f300e6b0f18e50e7166e08",
    hidden=2048,
    ffn=8192,
    layers=16,
    heads=32,
    kv_heads=8,
    head_dim=64,
    vocab=128256,
    rope_theta=500000.0,
    rope_scaling={
        "factor": 32.0,
        "low_freq_factor": 1.0,
        "high_freq_factor": 4.0,
        "original_max_position_embeddings": 8192,
    },
    tied=True,
)
LLAMA3_8B = Spec(
    "llama3_8b",
    "meta-llama/Meta-Llama-3-8B",
    "8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920",
    hidden=4096,
    ffn=14336,
    layers=32,
    heads=32,
    kv_heads=8,
    head_dim=128,
    vocab=128256,
    rope_theta=500000.0,
)


@dataclass
class Int8Weight:
    """Signed linear weights and their per-output-channel scales.

    For each output column, ``s = max(abs(W)) / 127`` and ``q = round(W / s)`` in [-127, 127]. Zero columns use scale one. A trailing pair axis represents separate real and imaginary maps.
    """

    values: torch.Tensor
    scales: torch.Tensor

    @classmethod
    def from_float(cls, weight: torch.Tensor) -> Int8Weight:
        peak = weight.abs().amax(dim=0)
        scales = torch.where(peak == 0, torch.ones_like(peak), peak / 127)
        values = (weight / scales).round().clamp_(-127, 127).to(torch.int8)
        return cls(values, scales)

    def dequantize(self) -> torch.Tensor:
        values = self.values.double() * self.scales.double()
        return (
            torch.complex(values[..., 0], values[..., 1])
            if values.ndim == 3
            else values
        )

    def select(
        self,
        rows: slice | torch.Tensor | None = None,
        columns: slice | torch.Tensor | None = None,
    ) -> Int8Weight:
        rows = slice(None) if rows is None else rows
        columns = slice(None) if columns is None else columns
        if isinstance(rows, torch.Tensor):
            rows = rows.to(self.values.device)
        scale_columns = columns
        if isinstance(columns, torch.Tensor):
            scale_columns = columns.to(self.scales.device)
            columns = columns.to(self.values.device)
        return Int8Weight(self.values[rows][:, columns], self.scales[scale_columns])


def dense(weight: Int8Weight | torch.Tensor) -> torch.Tensor:
    """Float64 coefficients of a floating-point or quantized linear weight."""
    return weight.dequantize() if isinstance(weight, Int8Weight) else weight.double()


@dataclass
class Layer[Weight: Int8Weight | torch.Tensor]:
    ln1: torch.Tensor
    wq: Weight
    wk: Weight
    wv: Weight
    wo: Weight
    ln2: torch.Tensor
    w_gate: Weight
    w_up: Weight
    w_down: Weight


@dataclass
class Weights[Weight: Int8Weight | torch.Tensor]:
    spec: Spec
    embed: torch.Tensor
    layers: list[Layer[Weight]]
    norm: torch.Tensor
    head: Weight


def _tensors(spec: Spec) -> Iterator[tuple[str, torch.Tensor]]:
    from safetensors import safe_open

    index = spec.cache / "model.safetensors.index.json"
    files = (
        sorted(set(json.loads(index.read_text())["weight_map"].values()))
        if index.exists()
        else ["model.safetensors"]
    )
    for name in files:
        with safe_open(spec.cache / name, framework="pt") as f:
            for key in f.keys():
                yield (key, f.get_tensor(key))


@overload
def load_weights(
    spec: Spec,
    kind: str = "random",
    *,
    layers: int | None = None,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
    quantized: Literal[True] = True,
) -> Weights[Int8Weight]: ...


@overload
def load_weights(
    spec: Spec,
    kind: str = "random",
    *,
    layers: int | None = None,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
    quantized: Literal[False],
) -> Weights[torch.Tensor]: ...


@overload
def load_weights(
    spec: Spec,
    kind: str = "random",
    *,
    layers: int | None = None,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
    quantized: bool,
) -> Weights[Int8Weight] | Weights[torch.Tensor]: ...


def load_weights(
    spec: Spec,
    kind: str = "random",
    *,
    layers: int | None = None,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
    quantized: bool = True,
) -> Weights[Int8Weight] | Weights[torch.Tensor]:
    """Load per-channel int8 linear weights, floating-point embeddings and norm gains.

    ``quantized=False`` supplies the original floating-point weights for the separate quantization comparison. Random linear weights use N(0, 0.02).
    """
    count = spec.layers if layers is None else layers
    h, q, kv = (spec.hidden, spec.heads * spec.head_dim, spec.kv_heads * spec.head_dim)

    def build[Weight: Int8Weight | torch.Tensor](
        linear: Callable[[torch.Tensor], Weight],
    ) -> Weights[Weight]:
        if kind == "pretrained":
            sd = {
                k: v
                for k, v in _tensors(spec)
                if not k.startswith("model.layers.") or int(k.split(".")[2]) < count
            }

            def t(k: str) -> torch.Tensor:
                return sd[k].to(dtype)

            def lin(k: str) -> Weight:
                return linear(sd[k].to(dtype).T.contiguous())

            layers_ = [
                Layer(
                    t(f"model.layers.{i}.input_layernorm.weight"),
                    lin(f"model.layers.{i}.self_attn.q_proj.weight"),
                    lin(f"model.layers.{i}.self_attn.k_proj.weight"),
                    lin(f"model.layers.{i}.self_attn.v_proj.weight"),
                    lin(f"model.layers.{i}.self_attn.o_proj.weight"),
                    t(f"model.layers.{i}.post_attention_layernorm.weight"),
                    lin(f"model.layers.{i}.mlp.gate_proj.weight"),
                    lin(f"model.layers.{i}.mlp.up_proj.weight"),
                    lin(f"model.layers.{i}.mlp.down_proj.weight"),
                )
                for i in range(count)
            ]
            embed = t("model.embed_tokens.weight")
            head = linear(embed.T.contiguous()) if spec.tied else lin("lm_head.weight")
            return Weights(spec, embed, layers_, t("model.norm.weight"), head)
        g = torch.Generator().manual_seed(seed)

        def r(*shape: int) -> Weight:
            return linear((torch.randn(shape, generator=g) * 0.02).to(dtype))

        def ones(n: int) -> torch.Tensor:
            return torch.ones(n, dtype=dtype)

        layers_ = [
            Layer(
                ones(h),
                r(h, q),
                r(h, kv),
                r(h, kv),
                r(q, h),
                ones(h),
                r(h, spec.ffn),
                r(h, spec.ffn),
                r(spec.ffn, h),
            )
            for _ in range(count)
        ]
        embed = (torch.randn(spec.vocab, h, generator=g) * 0.02).to(dtype)
        return Weights(
            spec,
            embed,
            layers_,
            ones(h),
            linear(embed.T.contiguous()) if spec.tied else r(h, spec.vocab),
        )

    def floating(weight: torch.Tensor) -> torch.Tensor:
        return weight

    return build(Int8Weight.from_float) if quantized else build(floating)


def inverse_frequencies(
    spec: Spec, device: torch.device | str | None = None
) -> torch.Tensor:
    d = spec.head_dim
    inv = 1.0 / spec.rope_theta ** (
        torch.arange(0, d, 2, dtype=torch.float64, device=device) / d
    )
    s = spec.rope_scaling
    if s is None:
        return inv
    low = s["original_max_position_embeddings"] / s["low_freq_factor"]
    high = s["original_max_position_embeddings"] / s["high_freq_factor"]
    wavelength = 2 * math.pi / inv
    smooth = (
        s["original_max_position_embeddings"] / wavelength - s["low_freq_factor"]
    ) / (s["high_freq_factor"] - s["low_freq_factor"])
    scaled = torch.where(wavelength > low, inv / s["factor"], inv)
    middle = (wavelength <= low) & (wavelength >= high)
    return torch.where(middle, (1 - smooth) * inv / s["factor"] + smooth * inv, scaled)


def rope_angles(spec: Spec, positions: torch.Tensor) -> torch.Tensor:
    """$\\theta_{t,j}=t\\,\\omega_j$ for positions $t$ and frequency index $j<d/2$."""
    return (
        positions.to(torch.float64)[:, None]
        * inverse_frequencies(spec, positions.device)[None, :]
    )


def rms_norm(x: torch.Tensor, g: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * g


def silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


def _rope(x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """HF ``rotate_half`` convention: dimension $j$ pairs with $j+d/2$."""
    half = x.shape[-1] // 2
    cos, sin = (torch.cos(theta), torch.sin(theta))
    a, b = (x[..., :half], x[..., half:])
    return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)


type KVPair = tuple[torch.Tensor, torch.Tensor]
type Observer = Callable[[dict[str, torch.Tensor]], None]


def layer_forward[Weight: Int8Weight | torch.Tensor](
    spec: Spec,
    w: Layer[Weight],
    x: torch.Tensor,
    positions: torch.Tensor,
    cache: KVPair | None = None,
    observe: Observer | None = None,
) -> tuple[torch.Tensor, KVPair]:
    """One decoder layer on rows ``x`` at ``positions``; ``cache`` holds the earlier (K, V) and is returned extended."""
    tensors = {k: dense(getattr(w, k)) for k in w.__dataclass_fields__}
    T, H, D, KV = (x.shape[0], spec.heads, spec.head_dim, spec.kv_heads)
    n = rms_norm(x, tensors["ln1"], spec.eps)
    theta = rope_angles(spec, positions)
    q = _rope((n @ tensors["wq"]).view(T, H, D).transpose(0, 1), theta)
    k = _rope((n @ tensors["wk"]).view(T, KV, D).transpose(0, 1), theta)
    v = (n @ tensors["wv"]).view(T, KV, D).transpose(0, 1)
    if cache is not None:
        k, v = (torch.cat([cache[0], k], 1), torch.cat([cache[1], v], 1))
    group = H // KV
    kk, vv = (k.repeat_interleave(group, 0), v.repeat_interleave(group, 0))
    scores = q @ kk.transpose(1, 2) / math.sqrt(D)
    keys = torch.arange(k.shape[1], device=x.device)
    scores = scores.masked_fill(
        keys[None, None, :] > positions[None, :, None], float("-inf")
    )
    p = torch.softmax(scores, -1)
    o = (p @ vv).transpose(0, 1).reshape(T, H * D)
    h = x + o @ tensors["wo"]
    n2 = rms_norm(h, tensors["ln2"], spec.eps)
    gate = n2 @ tensors["w_gate"]
    if observe is not None:
        observe(
            dict(
                x=x,
                ms1=x.pow(2).mean(-1),
                scores=scores,
                h=h,
                ms2=h.pow(2).mean(-1),
                gate=gate,
            )
        )
    return (h + silu(gate) * (n2 @ tensors["w_up"]) @ tensors["w_down"], (k, v))


def prefill[Weight: Int8Weight | torch.Tensor](
    weights: Weights[Weight], ids: torch.Tensor, observe: Observer | None = None
) -> tuple[torch.Tensor, list[KVPair]]:
    """Logits of the last position and the per-layer (K, V) cache of a prompt."""
    spec = weights.spec
    x = weights.embed[ids].double()
    positions = torch.arange(len(ids), device=x.device)
    caches = []
    for w in weights.layers:
        x, kv = layer_forward(spec, w, x, positions, observe=observe)
        caches.append(kv)
    return (
        rms_norm(x[-1], weights.norm.double(), spec.eps) @ dense(weights.head),
        caches,
    )


def decode[Weight: Int8Weight | torch.Tensor](
    weights: Weights[Weight],
    token: int,
    caches: Sequence[KVPair],
    observe: Observer | None = None,
) -> tuple[torch.Tensor, list[KVPair]]:
    spec = weights.spec
    x = weights.embed[torch.tensor([token])].double()
    positions = torch.tensor([caches[0][0].shape[1]], device=x.device)
    out = []
    for w, kv in zip(weights.layers, caches):
        x, kv = layer_forward(spec, w, x, positions, kv, observe=observe)
        out.append(kv)
    return (
        rms_norm(x[-1], weights.norm.double(), spec.eps) @ dense(weights.head),
        out,
    )


class QuantizationErrors(TypedDict):
    scope: str
    max_abs_logit_error: float
    relative_l2_logit_error: float
    int8_argmax: int
    fp_argmax: int
    top1_match: bool


def quantization_errors[Weight: Int8Weight | torch.Tensor](
    weights: Weights[Weight],
    ids: torch.Tensor,
    quantized_logits: torch.Tensor,
    kind: str,
) -> QuantizationErrors:
    """Compare quantized-model prefix logits with the original FP model in float64."""
    original = load_weights(
        weights.spec, kind, layers=len(weights.layers), quantized=False
    )
    original_logits, _ = prefill(original, ids)
    original_logits = original_logits.to(quantized_logits.device)
    quantized_logits = quantized_logits.to(dtype=torch.float64)
    difference = quantized_logits - original_logits
    return {
        "scope": f"{len(ids)}-token prefix; dequantized int8 versus original floating-point model, both evaluated in float64",
        "max_abs_logit_error": float(difference.abs().max()),
        "relative_l2_logit_error": float(
            torch.linalg.vector_norm(difference)
            / torch.linalg.vector_norm(original_logits)
        ),
        "int8_argmax": int(quantized_logits.argmax()),
        "fp_argmax": int(original_logits.argmax()),
        "top1_match": bool(quantized_logits.argmax() == original_logits.argmax()),
    }


def synthetic_ids(spec: Spec, length: int = 128, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(1000, spec.vocab - 1000, (length,), generator=g)
    ids[0] = 128000
    return ids
