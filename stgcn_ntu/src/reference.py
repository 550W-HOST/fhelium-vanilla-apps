"""Original ST-GCN (Yan et al., AAAI 2018), official NTU RGB+D cross-view weights.

The ten spatial-temporal blocks preserve the authors' adjacency partitions, learned edge importance, temporal convolutions, batch normalization and residuals. Polynomial inference uses degree-15/31/31 composite sign stages, fitted with separation 1/256 by the near-minimax construction used in the CNN gallery. Per-channel bounds in ranges.json are twice the maximum pre-ReLU magnitude over 1024 official cross-view training samples selected with NumPy default_rng(1). Replacing that file changes calibration without modifying the pretrained parameters.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import torch

CACHE_ROOT = Path(os.environ.get("FHELIUM_GALLERY_CACHE", Path.cwd() / ".cache"))
CACHE = CACHE_ROOT / "stgcn_ntu"
CHECKPOINT = CACHE / "st_gcn.ntu-xview.pt"
CHECKPOINT_URL = (
    "https://drive.google.com/uc?export=download&id=1lGzQB1ugiwo0aoGo6L5bqv942FHpJ7Ow"
)
MODEL_URL = "https://github.com/yysijie/st-gcn"
FRAMES, JOINTS, PERSONS, CLASSES, KERNEL = 300, 25, 2, 60, 9
BN_EPS = 1e-5
STRIDES = (1, 1, 1, 1, 2, 1, 1, 2, 1, 1)


def sign_stages() -> tuple[tuple[float, ...], ...]:
    """Chebyshev coefficients for degrees 15/31/31 and fitting separation 1/256."""
    return tuple(
        tuple(v) for v in json.loads(Path(__file__).with_name("sign.json").read_text())
    )


def activation_ranges(path: Path | None = None) -> dict[str, list[float]]:
    return json.loads(
        Path(path or Path(__file__).with_name("ranges.json")).read_text()
    )["ranges"]


@dataclass
class Block:
    adjacency: torch.Tensor
    gcn_w: torch.Tensor
    gcn_b: torch.Tensor
    bn0: tuple[torch.Tensor, torch.Tensor]
    tcn_w: torch.Tensor
    tcn_b: torch.Tensor
    bn1: tuple[torch.Tensor, torch.Tensor]
    residual: str
    res_w: torch.Tensor | None
    res_b: torch.Tensor | None
    res_bn: tuple[torch.Tensor, torch.Tensor] | None
    stride: int

    @property
    def channels(self) -> tuple[int, int]:
        return (self.gcn_w.shape[2], self.gcn_w.shape[1])


@dataclass
class Weights:
    data_bn: tuple[torch.Tensor, torch.Tensor]
    blocks: list[Block]
    fc_w: torch.Tensor
    fc_b: torch.Tensor
    name: str

    @property
    def nonlinear_layers(self) -> int:
        return 2 * len(self.blocks)


def _bn(
    sd: Mapping[str, torch.Tensor], prefix: str
) -> tuple[torch.Tensor, torch.Tensor]:
    g, b, m, v = (
        sd[f"{prefix}.{n}"].double()
        for n in ("weight", "bias", "running_mean", "running_var")
    )
    s = g / torch.sqrt(v + BN_EPS)
    return (s, b - m * s)


def load(device: torch.device | str = "cpu") -> Weights:
    if not CHECKPOINT.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(CHECKPOINT_URL, str(CHECKPOINT))
    sd = {
        k: v
        for k, v in torch.load(
            CHECKPOINT, map_location=device, weights_only=True
        ).items()
    }
    base = sd["A"].double()
    s, b = _bn(sd, "data_bn")
    blocks = []
    for i, stride in enumerate(STRIDES):
        p = f"st_gcn_networks.{i}"
        w = sd[f"{p}.gcn.conv.weight"].double()[:, :, 0, 0]
        cout = w.shape[0] // 3
        has_conv = f"{p}.residual.0.weight" in sd
        residual = "none" if i == 0 else "conv" if has_conv else "identity"
        blocks.append(
            Block(
                adjacency=base * sd[f"edge_importance.{i}"].double(),
                gcn_w=w.reshape(3, cout, -1),
                gcn_b=sd[f"{p}.gcn.conv.bias"].double().reshape(3, cout),
                bn0=_bn(sd, f"{p}.tcn.0"),
                tcn_w=sd[f"{p}.tcn.2.weight"].double()[:, :, :, 0],
                tcn_b=sd[f"{p}.tcn.2.bias"].double(),
                bn1=_bn(sd, f"{p}.tcn.3"),
                residual=residual,
                res_w=sd[f"{p}.residual.0.weight"].double()[:, :, 0, 0]
                if has_conv
                else None,
                res_b=sd[f"{p}.residual.0.bias"].double() if has_conv else None,
                res_bn=_bn(sd, f"{p}.residual.1") if has_conv else None,
                stride=stride,
            )
        )
    return Weights(
        (s.reshape(JOINTS, 3), b.reshape(JOINTS, 3)),
        blocks,
        sd["fcn.weight"].double()[:, :, 0, 0],
        sd["fcn.bias"].double(),
        "st_gcn.ntu-xview.pt",
    )


def synthetic_input(
    seed: int = 0, amplitude: float = 0.3, *, device: torch.device | str = "cpu"
) -> torch.Tensor:
    """Camera-space sinusoidal motion of shape ``[3, T, V, M]`` around input-BN statistics."""
    rng = torch.Generator(device=device).manual_seed(seed)
    sd = torch.load(CHECKPOINT, map_location=device, weights_only=True)
    mean = sd["data_bn.running_mean"].double().reshape(JOINTS, 3).T[:, None, :, None]
    std = (
        sd["data_bn.running_var"].double().reshape(JOINTS, 3).sqrt().T[:, None, :, None]
    )
    t = torch.linspace(0, 1, FRAMES, dtype=torch.float64, device=device)[:, None, None]
    shape = (3, 1, JOINTS, PERSONS)
    frequency = 0.5 + 1.5 * torch.rand(
        shape, generator=rng, dtype=torch.float64, device=device
    )
    phase = torch.rand(shape, generator=rng, dtype=torch.float64, device=device)
    return mean + amplitude * std * torch.sin(2 * torch.pi * (frequency * t + phase))


def relu_unit(u: torch.Tensor) -> torch.Tensor:
    r"""$u\,h(u)$ for the normalized input $u=z/R$."""
    s = u
    for coefficients in sign_stages():
        s = _chebval_torch(s, coefficients)
    return u * s


def _chebval_torch(x: torch.Tensor, coefficients: tuple[float, ...]) -> torch.Tensor:
    b1 = torch.zeros_like(x)
    b2 = torch.zeros_like(x)
    for c in reversed(coefficients[1:]):
        b1, b2 = (2 * x * b1 - b2 + c, b1)
    return x * b1 - b2 + coefficients[0]


def _affine(
    x: torch.Tensor, sb: tuple[torch.Tensor, torch.Tensor], axis: int
) -> torch.Tensor:
    shape = [1] * x.dim()
    shape[axis] = -1
    return x * sb[0].view(shape) + sb[1].view(shape)


def block_forward(
    block: Block,
    x: torch.Tensor,
    act: Callable[[str, torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """One ST-GCN block on ``x [M, C, T, V]`` in float64."""
    act = act or (lambda name, value: torch.relu(value))
    w, b = (block.gcn_w, block.gcn_b)
    a = block.adjacency
    z = torch.einsum("koc,mctv->mkotv", w, x) + b[None, :, :, None, None]
    z = torch.einsum("mkotv,kvw->motw", z, a)
    z = act("relu1", _affine(z, block.bn0, 1))
    y = torch.nn.functional.conv2d(
        z,
        block.tcn_w[..., None],
        block.tcn_b,
        stride=(block.stride, 1),
        padding=(KERNEL // 2, 0),
    )
    y = _affine(y, block.bn1, 1)
    if block.residual == "identity":
        y = y + x
    elif block.residual == "conv":
        r = torch.nn.functional.conv2d(
            x,
            cast(torch.Tensor, block.res_w)[..., None, None],
            cast(torch.Tensor, block.res_b),
            stride=(block.stride, 1),
        )
        y = y + _affine(r, cast(tuple[torch.Tensor, torch.Tensor], block.res_bn), 1)
    return act("relu2", y)


def forward(
    weights: Weights,
    x: torch.Tensor,
    *,
    blocks: int | None = None,
    ranges: dict[str, list[float]] | None = None,
    trace: dict[str, float] | None = None,
) -> torch.Tensor:
    """Logits of ``x [3, T, V, M]`` in float64 (or the ``[M, C, T, V]`` output of the first ``blocks`` blocks)."""
    h = x.permute(3, 0, 1, 2)
    s, b = weights.data_bn
    h = h * s.T[None, :, None, :] + b.T[None, :, None, :]
    for index, block in enumerate(weights.blocks[:blocks]):

        def act(name: str, z: torch.Tensor) -> torch.Tensor:
            name = f"block{index}.{name}"
            if trace is not None:
                trace[name] = max(trace.get(name, 0.0), float(z.abs().max()))
            if ranges is None:
                return torch.relu(z)
            bound = torch.tensor(ranges[name], dtype=z.dtype, device=z.device).reshape(
                1, -1, 1, 1
            )
            return bound * relu_unit(z / bound)

        h = block_forward(block, h, act)
    if blocks is not None:
        return h
    pooled = h.mean(dim=(0, 2, 3))
    return weights.fc_w @ pooled + weights.fc_b
