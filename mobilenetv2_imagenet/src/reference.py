"""ImageNet MobileNetV2 (torchvision ``IMAGENET1K_V1`` weights, 71.88% top-1) with folded BatchNorm, and its plaintext reference models.

The network is a stride-2 3×3 stem (32 channels, 112×112), 17 inverted residual blocks with expansion $t$, output channels $c$, repeats $n$ and first stride $s$ given by ``SETTINGS``, a 1×1 convolution to 1280 channels at 7×7, global average pooling and a 1280→1000 classifier. An inverted residual block is a 1×1 expansion (omitted for $t=1$), a 3×3 depthwise convolution with stride $s$, each followed by ReLU6, then a linear 1×1 projection, with an identity residual when $s=1$ and the channel counts agree. BatchNorm is folded into each convolution, $W'=aW$, $b'=\\beta-a\\mu$ with $a=\\gamma/\\sqrt{\\sigma^2+\\epsilon}$.

:func:`polynomial_forward` is the reference of the encrypted circuit. With $\\mathrm{relu}_R$ the ResNet-20 ReLU approximation of :mod:`mobilenetv2_imagenet.reference` at bound $R$, ReLU6 is
$$\\mathrm{ReLU6}(z)=\\mathrm{ReLU}(z)-\\mathrm{ReLU}(z-6)\\approx\\mathrm{relu}_R(z)-\\mathrm{relu}_R(z-6),$$
two sign evaluations consuming the same number of levels, so $R$ bounds $\\max(|z|,|z-6|)$.
"""

from __future__ import annotations

import io
import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import BinaryIO, cast

import numpy as np
import torch
from numpy.polynomial import chebyshev as C
from numpy.typing import NDArray

CACHE_ROOT = Path(os.environ.get("FHELIUM_GALLERY_CACHE", Path.cwd() / ".cache"))
SIGN_DEGREES = (15, 31)
SIGN_EPS = 1 / 64


def _odd_minimax(
    lo: float, hi: float, degree: int, iterations: int = 60, grid: int = 4000
) -> NDArray[np.float64]:
    """Chebyshev coefficients in $t=x/hi$ of a near-minimax odd approximation of 1 on $[lo, hi]$ (Lawson iteration)."""
    x = np.unique(
        np.concatenate(
            [
                np.linspace(lo, hi, grid),
                lo + (hi - lo) * np.cos(np.linspace(0, np.pi / 2, grid)),
            ]
        )
    )
    odd = np.arange(1, degree + 1, 2)
    basis = np.stack([C.chebval(x / hi, np.eye(degree + 1)[j]) for j in odd], 1)
    weight = np.ones_like(x)
    root = np.sqrt(weight)
    c, *_ = np.linalg.lstsq(basis * root[:, None], root, rcond=None)
    for _ in range(1, iterations):
        weight = weight * (np.abs(basis @ c - 1) + 1e-300)
        weight /= weight.sum()
        root = np.sqrt(weight)
        c, *_ = np.linalg.lstsq(basis * root[:, None], root, rcond=None)
    coefficients = np.zeros(degree + 1)
    coefficients[odd] = c
    return coefficients


@cache
def sign_stages(
    degrees: tuple[int, ...] = SIGN_DEGREES, eps: float = SIGN_EPS
) -> tuple[NDArray[np.float64], ...]:
    """Chebyshev coefficients of the stages of $h(u)=\\tfrac12(1+p_k(\\cdots p_1(u)))$, each in the normalized coordinate of its input.

    Stage $i$ is fitted on the image $[a_i,b_i]$ of $[\\epsilon,1]$ under the previous stages and is divided by $b_{i+1}$, so every stage reads a value in $[-1,1]$; the last stage includes the affine map $\\tfrac12(1+\\cdot)$.
    """
    stages, lo, hi = ([], eps, 1.0)
    for degree in degrees:
        coefficients = _odd_minimax(lo, hi, degree)
        image = C.chebval(np.linspace(lo, hi, 20001) / hi, coefficients)
        if stages:
            stages[-1] = stages[-1] / hi
        stages.append(coefficients)
        lo, hi = (float(image.min()), float(image.max()))
    last = stages[-1] / 2
    last[0] += 0.5
    stages[-1] = last
    return tuple(stages)


def _chebval_torch(x: torch.Tensor, coefficients: NDArray[np.float64]) -> torch.Tensor:
    b1 = torch.zeros_like(x)
    b2 = torch.zeros_like(x)
    for c in coefficients[:0:-1]:
        b1, b2 = (2 * x * b1 - b2 + float(c), b1)
    return x * b1 - b2 + float(coefficients[0])


Sign = tuple[tuple[int, ...], float]

SIGN_A = ((15, 31), 0.015625)
SIGN_B = ((15, 15), 0.026)


def sign_kind(name: str) -> Sign:
    return SIGN_B if name == "last" else SIGN_A


@cache
def _stages(sign: Sign) -> tuple[NDArray[np.float64], ...]:
    return sign_stages(*sign)


def relu_unit(u: torch.Tensor, sign: Sign) -> torch.Tensor:
    s = u
    for coefficients in _stages(sign):
        s = _chebval_torch(s, coefficients)
    return u * s


CACHE = CACHE_ROOT / "mobilenetv2_imagenet"
CHECKPOINT = CACHE / "mobilenet_v2-b0353104.pth"
CHECKPOINT_URL = "https://download.pytorch.org/models/mobilenet_v2-b0353104.pth"
DATA = Path(os.environ.get("FHELIUM_GALLERY_IMAGENET", CACHE / "imagenet" / "data"))
TRAIN_SHARDS = ("train-00000-of-00294", "train-00100-of-00294", "train-00200-of-00294")
VALIDATION_SHARDS = ("validation-00000-of-00014",)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
SETTINGS = (
    (1, 16, 1, 1),
    (6, 24, 2, 2),
    (6, 32, 3, 2),
    (6, 64, 4, 2),
    (6, 96, 3, 1),
    (6, 160, 3, 2),
    (6, 320, 1, 1),
)


@dataclass(frozen=True)
class Conv:
    """Convolution with folded BatchNorm: ``weight`` [out, in/groups, k, k], ``bias`` [out]."""

    weight: torch.Tensor
    bias: torch.Tensor
    stride: int
    groups: int

    @property
    def padding(self) -> int:
        return self.weight.shape[-1] // 2


@dataclass(frozen=True)
class Block:
    expand: Conv | None
    depthwise: Conv
    project: Conv
    residual: bool


@dataclass(frozen=True)
class Weights:
    stem: Conv
    blocks: tuple[Block, ...]
    last: Conv
    fc_weight: torch.Tensor
    fc_bias: torch.Tensor


def _fold(
    state: dict[str, torch.Tensor], conv: str, bn: str, stride: int = 1, groups: int = 1
) -> Conv:
    a = state[bn + ".weight"].double() / torch.sqrt(
        state[bn + ".running_var"].double() + 1e-05
    )
    weight = state[conv + ".weight"].double() * a[:, None, None, None]
    bias = state[bn + ".bias"].double() - a * state[bn + ".running_mean"].double()
    return Conv(weight, bias, stride, groups)


def _random_state(seed: int) -> dict[str, torch.Tensor]:
    """Kaiming-initialized weights and random BatchNorm statistics with the pretrained shapes."""
    generator = torch.Generator().manual_seed(seed)
    state = {}
    for name, value in load_state().items():
        if value.ndim == 4:
            state[name] = torch.randn(value.shape, generator=generator) * math.sqrt(
                2 / value[0].numel()
            )
        elif name.endswith("running_var"):
            state[name] = 0.5 + torch.rand(value.shape, generator=generator)
        elif name.endswith((".weight",)) and value.ndim == 1:
            state[name] = 0.5 + torch.rand(value.shape, generator=generator)
        elif value.ndim == 2:
            state[name] = torch.randn(value.shape, generator=generator) / math.sqrt(
                value.shape[1]
            )
        else:
            state[name] = (
                0.1 * torch.randn(value.shape, generator=generator)
                if value.ndim == 1
                else value
            )
    return state


def load_state() -> dict[str, torch.Tensor]:
    if not CHECKPOINT.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(CHECKPOINT_URL, str(CHECKPOINT))
    return torch.load(CHECKPOINT, map_location="cpu", weights_only=True)


def load_weights(weights: str = "pretrained", seed: int = 0) -> Weights:
    state = load_state() if weights == "pretrained" else _random_state(seed)
    stem = _fold(state, "features.0.0", "features.0.1", 2)
    blocks, index, channels = ([], 1, 32)
    for t, c, n, s in SETTINGS:
        for r in range(n):
            stride, p = (s if r == 0 else 1, f"features.{index}.conv")
            hidden = channels * t
            if t == 1:
                expand, dw, proj, bn = (
                    None,
                    _fold(state, p + ".0.0", p + ".0.1", stride, hidden),
                    p + ".1",
                    p + ".2",
                )
            else:
                expand = _fold(state, p + ".0.0", p + ".0.1")
                dw, proj, bn = (
                    _fold(state, p + ".1.0", p + ".1.1", stride, hidden),
                    p + ".2",
                    p + ".3",
                )
            blocks.append(
                Block(expand, dw, _fold(state, proj, bn), stride == 1 and channels == c)
            )
            channels, index = (c, index + 1)
    last = _fold(state, "features.18.0", "features.18.1")
    return Weights(
        stem,
        tuple(blocks),
        last,
        state["classifier.1.weight"].double(),
        state["classifier.1.bias"].double(),
    )


def _crop_image(encoded: bytes) -> NDArray[np.uint8]:
    """Decode original image bytes and produce the 224×224 RGB center crop."""
    from PIL import Image

    image = Image.open(io.BytesIO(encoded)).convert("RGB")
    width, height = image.size
    scale = 256 / min(width, height)
    image = image.resize(
        (max(256, round(width * scale)), max(256, round(height * scale))),
        Image.Resampling.BILINEAR,
    )
    width, height = image.size
    left, top = (width - 224) // 2, (height - 224) // 2
    return np.asarray(image.crop((left, top, left + 224, top + 224)))


def _open_shard(name: str) -> BinaryIO:
    """Open an original Parquet shard locally or through authenticated byte-range reads."""
    local = DATA / f"{name}.parquet"
    if local.exists():
        return local.open("rb")
    from huggingface_hub import HfFileSystem

    handle = HfFileSystem().open(
        f"datasets/ILSVRC/imagenet-1k/data/{name}.parquet",
        "rb",
        block_size=65536,
        cache_type="readahead",
    )
    return cast(BinaryIO, handle)


@cache
def _shard(name: str) -> tuple[NDArray[np.uint8], NDArray[np.int64]]:
    """Uint8 224×224 RGB center crops (shorter side resized to 256, bilinear) [n, 224, 224, 3] and labels of one shard, cached as .npz."""
    path = CACHE / f"{name}.npz"
    if not path.exists():
        import pyarrow.parquet as pq

        with _open_shard(name) as handle:
            table = pq.read_table(handle).to_pydict()
        crops = [_crop_image(item["bytes"]) for item in table["image"]]
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(path, images=np.stack(crops), labels=np.asarray(table["label"]))
    data = np.load(path)
    return (data["images"], data["labels"])


def imagenet(
    split: str = "validation", limit: int | None = None
) -> tuple[NDArray[np.uint8], NDArray[np.int64]]:
    """Uint8 crops and labels of the first ``limit`` images of the split's shards; :func:`normalize` converts a batch."""
    shards = [
        _shard(n) for n in (TRAIN_SHARDS if split == "train" else VALIDATION_SHARDS)
    ]
    images, labels = (
        np.concatenate([s[0] for s in shards]),
        np.concatenate([s[1] for s in shards]),
    )
    return (images[:limit], labels[:limit])


def validation_sample(
    count: int, seed: int
) -> tuple[NDArray[np.int64], NDArray[np.uint8], NDArray[np.int64]]:
    """Sample the full 50,000-image validation split from original Parquet image bytes.

    Local shards in ``DATA`` are used when present. Missing shards are read by byte range from ``ILSVRC/imagenet-1k`` using Hugging Face authentication.
    """
    import pyarrow.parquet as pq

    indices = np.sort(np.random.default_rng(seed).choice(50000, count, replace=False))
    crops: list[NDArray[np.uint8]] = []
    labels: list[int] = []
    offset = 0
    for shard in range(14):
        with _open_shard(f"validation-{shard:05d}-of-00014") as handle:
            parquet = pq.ParquetFile(handle)
            group_offset = 0
            for group in range(parquet.metadata.num_row_groups):
                rows = parquet.metadata.row_group(group).num_rows
                selected = indices[
                    (indices >= offset + group_offset)
                    & (indices < offset + group_offset + rows)
                ]
                if len(selected):
                    table = parquet.read_row_group(group, columns=["image", "label"])
                    for row in table.take(
                        (selected - offset - group_offset).tolist()
                    ).to_pylist():
                        crops.append(_crop_image(row["image"]["bytes"]))
                        labels.append(row["label"])
                group_offset += rows
            offset += parquet.metadata.num_rows
    return indices, np.stack(crops), np.asarray(labels)


def normalize(images: torch.Tensor) -> torch.Tensor:
    """Float64 [n, 3, 224, 224] normalized images from uint8 [n, 224, 224, 3]."""
    x = images.double().permute(0, 3, 1, 2) / 255.0
    return (
        x - torch.tensor(MEAN, dtype=torch.float64, device=images.device)[:, None, None]
    ) / torch.tensor(STD, dtype=torch.float64, device=images.device)[:, None, None]


def activation_maxima(
    weights: Weights, limit: int | None = None, batch: int = 64
) -> dict[str, float]:
    """max(|z|, |z-6|) of every ReLU6 input over the training shards."""
    images_np, _ = imagenet("train", limit)
    images = torch.from_numpy(images_np)
    trace: dict[str, float] = {}
    for start in range(0, len(images), batch):
        forward(weights, normalize(images[start : start + batch]), trace=trace)
    return trace


MARGIN = 1.25
MAXIMA_PRETRAINED: dict[str, float] = {
    "stem": 10.998,
    "block0.depthwise": 21.785,
    "block1.expand": 15.036,
    "block1.depthwise": 16.372,
    "block2.expand": 12.995,
    "block2.depthwise": 13.967,
    "block3.expand": 11.743,
    "block3.depthwise": 13.824,
    "block4.expand": 8.562,
    "block4.depthwise": 11.717,
    "block5.expand": 7.819,
    "block5.depthwise": 9.747,
    "block6.expand": 9.183,
    "block6.depthwise": 9.286,
    "block7.expand": 7.778,
    "block7.depthwise": 9.57,
    "block8.expand": 7.293,
    "block8.depthwise": 9.884,
    "block9.expand": 7.59,
    "block9.depthwise": 8.445,
    "block10.expand": 7.562,
    "block10.depthwise": 9.177,
    "block11.expand": 7.832,
    "block11.depthwise": 16.549,
    "block12.expand": 8.375,
    "block12.depthwise": 14.152,
    "block13.expand": 8.642,
    "block13.depthwise": 9.369,
    "block14.expand": 9.777,
    "block14.depthwise": 12.925,
    "block15.expand": 10.022,
    "block15.depthwise": 15.5,
    "block16.expand": 16.179,
    "block16.depthwise": 15.64,
    "last": 23.395,
}


def bounds(weights: Weights, kind: str) -> dict[str, float]:
    """Design-time ReLU6 bounds $R$: 1.25 × :func:`activation_maxima` over the training shards (recorded for ``pretrained``, the first 64 images for random weights)."""
    maxima = (
        MAXIMA_PRETRAINED
        if kind == "pretrained" and MAXIMA_PRETRAINED
        else activation_maxima(weights, None if kind == "pretrained" else 64)
    )
    return {name: MARGIN * value for name, value in maxima.items()}


def _conv(x: torch.Tensor, c: Conv) -> torch.Tensor:
    return torch.nn.functional.conv2d(
        x,
        c.weight,
        c.bias,
        c.stride,
        c.padding,
        groups=c.groups,
    )


def forward(
    weights: Weights,
    x: torch.Tensor,
    relu6: Callable[[str, torch.Tensor], torch.Tensor] | None = None,
    trace: dict[str, float] | None = None,
) -> torch.Tensor:
    """Folded network on float64 images ``x`` [n, 3, 224, 224]; ``relu6(name, z)`` replaces ReLU6; ``trace`` collects each activation's max(|z|, |z-6|)."""

    def act(name: str, z: torch.Tensor) -> torch.Tensor:
        if trace is not None:
            trace[name] = max(
                trace.get(name, 0.0), float(torch.maximum(z.abs(), (z - 6).abs()).max())
            )
        return torch.clamp(z, 0, 6) if relu6 is None else relu6(name, z)

    x = act("stem", _conv(x, weights.stem))
    for index, block in enumerate(weights.blocks):
        h = (
            x
            if block.expand is None
            else act(f"block{index}.expand", _conv(x, block.expand))
        )
        h = act(f"block{index}.depthwise", _conv(h, block.depthwise))
        h = _conv(h, block.project)
        x = x + h if block.residual else h
    x = act("last", _conv(x, weights.last))
    return x.mean((2, 3)) @ weights.fc_weight.T + weights.fc_bias


def relu6_polynomial(z: torch.Tensor, bound: float, sign: Sign) -> torch.Tensor:
    return bound * (relu_unit(z / bound, sign) - relu_unit((z - 6) / bound, sign))


def polynomial_forward(
    weights: Weights, x: torch.Tensor, ranges: dict[str, float]
) -> torch.Tensor:
    return forward(
        weights, x, lambda name, z: relu6_polynomial(z, ranges[name], sign_kind(name))
    )
