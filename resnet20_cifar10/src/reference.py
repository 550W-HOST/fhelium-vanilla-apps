"""CIFAR-10 ResNet-20 weights, data and the plaintext reference models.

The network is the CIFAR ResNet-20 of ``chenyaofo/pytorch-cifar-models`` (3×3 stem, three stages of three basic blocks with 16/32/64 channels, 1×1 projection shortcuts at the two stride-2 transitions, global average pooling and a 64→10 classifier). ``pretrained`` loads its published checkpoint ``cifar10_resnet20-4118986f.pt``; ``random`` draws Kaiming-initialized convolutions with random BatchNorm statistics of the same shapes. BatchNorm is folded into each convolution, $W'=aW$, $b'=\\beta-a\\mu$ with $a=\\gamma/\\sqrt{\\sigma^2+\\epsilon}$.

:func:`polynomial_forward` is the reference of the encrypted circuit: every ReLU is replaced by $\\mathrm{ReLU}_R(z)=R\\,u\\,h(u)$ with $u=z/R$ and $h=\\tfrac12(1+p_2(p_1(u)))$, the composite sign approximation of :func:`sign_stages`.
"""

from __future__ import annotations

import math
import os
import pickle
import tarfile
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import BinaryIO, cast

import numpy as np
import torch
from numpy.polynomial import chebyshev as C
from numpy.typing import NDArray
from torch import nn

CACHE_ROOT = Path(os.environ.get("FHELIUM_GALLERY_CACHE", Path.cwd() / ".cache"))
CACHE = CACHE_ROOT / "resnet20_cifar10"
CHECKPOINT = CACHE / "cifar10_resnet20-4118986f.pt"
CHECKPOINT_URL = "https://github.com/chenyaofo/pytorch-cifar-models/releases/download/resnet/cifar10_resnet20-4118986f.pt"
CIFAR = CACHE / "cifar-10-python.tar.gz"
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2023, 0.1994, 0.201)
SIGN_DEGREES = (15, 31)
SIGN_EPS = 0.015625
RELU_NAMES = ("stem",) + tuple(
    (f"layer{s}.{b}.relu{r}" for s in (1, 2, 3) for b in range(3) for r in (1, 2))
)
RANGE_MARGIN = 1.25
TRAINING_MAXIMA_PRETRAINED = {
    "stem": 4.1525,
    "layer1.0.relu1": 4.3554,
    "layer1.0.relu2": 5.7256,
    "layer1.1.relu1": 3.8015,
    "layer1.1.relu2": 5.8923,
    "layer1.2.relu1": 3.0877,
    "layer1.2.relu2": 5.8811,
    "layer2.0.relu1": 3.9365,
    "layer2.0.relu2": 6.0851,
    "layer2.1.relu1": 2.2325,
    "layer2.1.relu2": 6.4582,
    "layer2.2.relu1": 2.6134,
    "layer2.2.relu2": 8.401,
    "layer3.0.relu1": 2.9264,
    "layer3.0.relu2": 4.2577,
    "layer3.1.relu1": 2.7379,
    "layer3.1.relu2": 5.8626,
    "layer3.2.relu1": 3.5587,
    "layer3.2.relu2": 21.5771,
}


class BasicBlock(nn.Module):
    def __init__(self, inplanes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample: nn.Sequential | None = None
        if stride != 1 or inplanes != planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes, 1, stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x if self.downsample is None else self.downsample(x)
        x = torch.relu(self.bn1(self.conv1(x)))
        return torch.relu(self.bn2(self.conv2(x)) + residual)


class ResNet20(nn.Module):
    layer1: nn.Sequential
    layer2: nn.Sequential
    layer3: nn.Sequential

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        widths, inplanes = ((16, 32, 64), 16)
        for stage, planes in enumerate(widths, 1):
            blocks = []
            for index in range(3):
                blocks.append(
                    BasicBlock(inplanes, planes, 2 if stage > 1 and index == 0 else 1)
                )
                inplanes = planes
            setattr(self, f"layer{stage}", nn.Sequential(*blocks))
        self.fc = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.bn1(self.conv1(x)))
        x = self.layer3(self.layer2(self.layer1(x)))
        return self.fc(torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).flatten(1))


@dataclass(frozen=True)
class Conv:
    """A convolution with folded BatchNorm: ``weight`` [out, in, k, k], ``bias`` [out]."""

    weight: torch.Tensor
    bias: torch.Tensor
    stride: int
    padding: int


@dataclass(frozen=True)
class Block:
    conv1: Conv
    conv2: Conv
    shortcut: Conv | None


@dataclass(frozen=True)
class Weights:
    stem: Conv
    blocks: tuple[Block, ...]
    fc_weight: torch.Tensor
    fc_bias: torch.Tensor


def _fold(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> Conv:
    state = bn.state_dict()
    scale = state["weight"].double() / torch.sqrt(
        state["running_var"].double() + bn.eps
    )
    weight = conv.weight.double() * scale[:, None, None, None]
    bias = state["bias"].double() - scale * state["running_mean"].double()
    padding = cast(tuple[int, int], conv.padding)
    return Conv(weight, bias, conv.stride[0], padding[0])


def load_model(weights: str = "pretrained", seed: int = 0) -> ResNet20:
    model = ResNet20()
    if weights == "pretrained":
        if not CHECKPOINT.exists():
            CACHE.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(CHECKPOINT_URL, str(CHECKPOINT))
        model.load_state_dict(
            torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        )
    else:
        generator = torch.Generator().manual_seed(seed)
        for module in model.modules():
            if isinstance(module, nn.Conv2d):
                fan = module.weight[0].numel()
                module.weight.data = torch.randn(
                    module.weight.shape, generator=generator
                ) * math.sqrt(2 / fan)
            elif isinstance(module, nn.BatchNorm2d):
                n = module.num_features
                module.weight.data = 0.5 + torch.rand(n, generator=generator)
                module.bias.data = 0.1 * torch.randn(n, generator=generator)
                module.running_mean = 0.1 * torch.randn(n, generator=generator)
                module.running_var = 0.5 + torch.rand(n, generator=generator)
    return model.eval().requires_grad_(False)


def fold(model: ResNet20) -> Weights:
    blocks = []
    for stage in (model.layer1, model.layer2, model.layer3):
        for module in stage:
            b = cast(BasicBlock, module)
            shortcut = None
            if b.downsample is not None:
                conv, bn = cast(tuple[nn.Conv2d, nn.BatchNorm2d], tuple(b.downsample))
                shortcut = _fold(conv, bn)
            blocks.append(Block(_fold(b.conv1, b.bn1), _fold(b.conv2, b.bn2), shortcut))
    fc = model.fc.state_dict()
    return Weights(
        _fold(model.conv1, model.bn1),
        tuple(blocks),
        fc["weight"].double(),
        fc["bias"].double(),
    )


@cache
def cifar10(split: str = "test") -> tuple[torch.Tensor, torch.Tensor]:
    """Normalized images [n, 3, 32, 32] (float64) and labels [n]."""
    if not CIFAR.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(CIFAR_URL, str(CIFAR))
    names = (
        [f"data_batch_{i}" for i in range(1, 6)] if split == "train" else ["test_batch"]
    )
    images, labels = ([], [])
    with tarfile.open(CIFAR) as archive:
        for name in names:
            handle = cast(BinaryIO, archive.extractfile(f"cifar-10-batches-py/{name}"))
            batch = pickle.load(handle, encoding="bytes")
            images.append(batch[b"data"].reshape(-1, 3, 32, 32))
            labels.append(np.asarray(batch[b"labels"]))
    x = torch.from_numpy(np.concatenate(images)).double() / 255.0
    mean = torch.tensor(MEAN, dtype=torch.float64, device=x.device)[:, None, None]
    std = torch.tensor(STD, dtype=torch.float64, device=x.device)[:, None, None]
    return (x - mean) / std, torch.from_numpy(np.concatenate(labels))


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


def relu_unit(u: torch.Tensor) -> torch.Tensor:
    """$u\\,h(u)$ for the normalized input $u=z/R$."""
    s = u
    for coefficients in sign_stages():
        s = _chebval_torch(s, coefficients)
    return u * s


def _chebval_torch(x: torch.Tensor, coefficients: NDArray[np.float64]) -> torch.Tensor:
    b1 = torch.zeros_like(x)
    b2 = torch.zeros_like(x)
    for c in coefficients[:0:-1]:
        b1, b2 = (2 * x * b1 - b2 + float(c), b1)
    return x * b1 - b2 + float(coefficients[0])


def _conv(x: torch.Tensor, c: Conv) -> torch.Tensor:
    return torch.nn.functional.conv2d(x, c.weight, c.bias, c.stride, c.padding)


def forward(
    weights: Weights,
    x: torch.Tensor,
    relu: Callable[[str, torch.Tensor], torch.Tensor] | None = None,
    trace: dict[str, float] | None = None,
) -> torch.Tensor:
    """Folded network on float64 images ``x`` [n, 3, 32, 32]; ``relu(name, z)`` replaces ReLU; ``trace`` collects each ReLU's max |z|."""

    def act(name: str, z: torch.Tensor) -> torch.Tensor:
        if trace is not None:
            trace[name] = max(trace.get(name, 0.0), float(z.abs().max()))
        return torch.relu(z) if relu is None else relu(name, z)

    x = act("stem", _conv(x, weights.stem))
    for index, block in enumerate(weights.blocks):
        prefix = f"layer{index // 3 + 1}.{index % 3}"
        h = act(prefix + ".relu1", _conv(x, block.conv1))
        y = _conv(h, block.conv2) + (
            x if block.shortcut is None else _conv(x, block.shortcut)
        )
        x = act(prefix + ".relu2", y)
    return x.mean((2, 3)) @ weights.fc_weight.T + weights.fc_bias


def polynomial_forward(
    weights: Weights, x: torch.Tensor, ranges: dict[str, float]
) -> torch.Tensor:
    return forward(
        weights, x, lambda name, z: ranges[name] * relu_unit(z / ranges[name])
    )


def training_maxima(
    weights: Weights, limit: int | None = None, batch: int = 1000
) -> dict[str, float]:
    """Maximum |z| of every ReLU input over the CIFAR-10 training set (its first ``limit`` images)."""
    images = cifar10("train")[0][:limit]
    trace: dict[str, float] = {}
    for start in range(0, len(images), batch):
        forward(weights, images[start : start + batch], trace=trace)
    return trace


def ranges(weights: Weights, kind: str) -> dict[str, float]:
    """Design-time ReLU input bounds: the recorded constants for ``pretrained``, the same rule evaluated on the training set otherwise."""
    maxima = (
        TRAINING_MAXIMA_PRETRAINED
        if kind == "pretrained"
        else training_maxima(weights, 2000)
    )
    return {name: RANGE_MARGIN * value for name, value in maxima.items()}
