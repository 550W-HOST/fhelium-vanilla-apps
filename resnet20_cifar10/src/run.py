"""Prepare and run encrypted ResNet20 inference."""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import statistics
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Protocol, TypeVar, cast

import numpy as np
import torch
from fhelium import knobs
from fhelium.eager import Engine
from fhelium.values import Ciphertext
from torch._C._autograd import DeviceType
from torch.autograd.profiler_util import EventList

from . import reference as R
from .model import COMPONENTS, ResNet20

_STARTED = time.perf_counter()
_T = TypeVar("_T")


class Prepare(Protocol):
    def __call__(
        self,
        function: Callable[[], _T],
        name: str = "prepare",
        *,
        stage: str = "materials",
    ) -> _T: ...


class Check(Protocol):
    def __call__(
        self, output: list[Ciphertext], *, full: bool = True
    ) -> dict[str, object]: ...


def prepare_call(
    function: Callable[[], _T], name: str = "prepare", *, stage: str = "materials"
) -> _T:
    """Prepare one resource; a caller can replace this callback to observe stages."""
    return function()


@dataclass
class Application:
    """One prepared encrypted request and its plaintext comparison.

    ``forward()`` runs the request. ``check(output)`` decrypts the returned value
    and compares it with the app's reference. ``components`` names methods that
    observers can instrument on ``model``. ``inputs`` remains available for capture.
    """

    name: str
    model: ResNet20
    inputs: list[Ciphertext]
    components: tuple[str, ...]
    check: Check
    configuration: dict[str, object] = field(default_factory=dict)
    secret: dict[str, object] = field(default_factory=dict)
    freeze_gc: bool = True

    @property
    def engine(self) -> Engine:
        return self.model.engine

    def forward(self) -> list[Ciphertext]:
        return self.model.forward(self.inputs)


@contextmanager
def execution(mode: str) -> Iterator[None]:
    """Set the compile-disable knob for the requested execution mode."""
    saved_disable = knobs.compile_disable
    knobs.compile_disable = mode == "eager"
    try:
        yield
    finally:
        knobs.compile_disable = saved_disable


def numerical_errors(check: dict[str, object]) -> dict[str, object]:
    """Numerical comparison metrics for one encrypted request."""
    names = (
        "max_abs_error_vs_polynomial",
        "ckks_error",
        "max_abs_logit_error",
        "relative_l2_logit_error",
        "approximation_error",
    )
    return {name: check[name] for name in names if check.get(name) is not None}


def process_elapsed() -> float:
    """Seconds since process creation on Linux, or CLI setup on other hosts."""
    if platform.system() == "Linux":
        ticks = int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19])
        return time.clock_gettime(time.CLOCK_BOOTTIME) - ticks / os.sysconf(
            "SC_CLK_TCK"
        )
    return time.perf_counter() - _STARTED


def run_cli(
    name: str,
    add_arguments: Callable[[argparse.ArgumentParser], None],
    build: Callable[[argparse.Namespace], Application],
) -> None:
    """Build one request, measure inference, compare outputs, and write JSON."""
    parser = argparse.ArgumentParser(description=f"Encrypted {name} inference")
    parser.add_argument(
        "--execution", choices=("eager", "compile", "graph"), default="graph"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--weights", choices=("random", "pretrained"), default="random")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--count-kernels",
        action="store_true",
        help="count CUDA activities of one extra forward",
    )
    add_arguments(parser)
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 0:
        parser.error("repeats must be positive and warmup must be nonnegative")
    torch.cuda.set_device(args.device)
    with execution("eager"):
        app = build(args)
    if app.freeze_gc:
        gc.collect()
        gc.freeze()
    with execution(args.execution):
        torch.cuda.synchronize(args.device)
        start = time.perf_counter()
        app.forward()
        torch.cuda.synchronize(args.device)
        first_call_s = time.perf_counter() - start
        for _ in range(args.warmup):
            app.forward()
        torch.cuda.synchronize(args.device)
        startup_s = process_elapsed()
        samples, repeat_accuracy = ([], [])
        allocated, reserved = (0, 0)
        output: list[Ciphertext] = []
        for _ in range(args.repeats):
            torch.cuda.reset_peak_memory_stats(args.device)
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            output = app.forward()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end))
            allocated = max(allocated, torch.cuda.max_memory_allocated(args.device))
            reserved = max(reserved, torch.cuda.max_memory_reserved(args.device))
            repeat_accuracy.append(numerical_errors(app.check(output, full=False)))
        memory = {"peak_allocated_bytes": allocated, "peak_reserved_bytes": reserved}
        accuracy = app.check(output)
        kernel_count = None
        if args.count_kernels:
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as profiler:
                app.forward()
                torch.cuda.synchronize(args.device)
            events = cast(EventList, profiler.events())
            kernel_count = sum(
                (event.device_type == DeviceType.CUDA for event in events)
            )
    if app.freeze_gc:
        gc.unfreeze()
    record = {
        "app": name,
        "gc_frozen": app.freeze_gc,
        "execution": args.execution,
        "gpu": torch.cuda.get_device_name(args.device),
        "configuration": app.configuration,
        "latency_ms": {"median": statistics.median(samples), "samples": samples},
        "memory": memory,
        "startup_s": startup_s,
        "first_call_s": first_call_s,
        "accuracy": accuracy,
        "repeat_accuracy": repeat_accuracy,
        "kernel_count": kernel_count,
    }
    path = args.output or Path("results") / name / f"{args.execution}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--image", type=int, default=0, help="CIFAR-10 test index of the measured image"
    )
    parser.add_argument(
        "--accuracy",
        type=int,
        default=0,
        help="classify this many randomly sampled CIFAR-10 test images",
    )

    parser.add_argument(
        "--seed", type=int, default=0, help="random accuracy sample seed"
    )


def build(args: argparse.Namespace, prepare: Prepare = prepare_call) -> Application:
    model = prepare(
        lambda: ResNet20(
            weights=args.weights, device=args.device, execution=args.execution
        ),
        "model and ranges",
    )
    prepare(model.create_keys, "relinearization and bootstrap keys", stage="keys")
    images, labels = R.cifar10("test")
    x = prepare(lambda: model.encrypt_image(images[args.image]), "input encryption")
    prepare(lambda: model.prepare(x), "plaintext diagonals and rotation keys")
    maps = model.maps()

    @cache
    def references(index: int) -> tuple[torch.Tensor, torch.Tensor]:
        batch = images[index : index + 1]
        return (
            R.forward(model.weights, batch)[0],
            R.polynomial_forward(model.weights, batch, model.ranges)[0],
        )

    def check(output: list[Ciphertext], *, full: bool = True) -> dict[str, object]:
        logits = model.decrypt_logits(output).cpu()
        exact, poly = references(args.image)
        accuracy: dict[str, object] = {
            "logits": logits.tolist(),
            "polynomial_logits": poly.tolist(),
            "exact_logits": exact.tolist(),
            "max_abs_error_vs_polynomial": float(torch.abs(logits - poly).max()),
            "label": int(labels[args.image]),
        }
        if args.accuracy and full:
            indices = np.sort(
                np.random.default_rng(args.seed).choice(
                    len(labels), args.accuracy, replace=False
                )
            )
            sample = images[torch.from_numpy(indices)].float()
            plaintext_model = model.plaintext_model
            plaintext = torch.cat(
                [
                    plaintext_model(sample[i : i + 100])
                    for i in range(0, len(sample), 100)
                ]
            )
            encrypted_predictions = []
            for image in sample:
                encrypted = model.decrypt_logits(
                    model.forward(model.encrypt_image(image))
                )
                encrypted_predictions.append(int(encrypted.argmax()))
            sample_labels = labels[torch.from_numpy(indices)]
            plaintext_predictions = plaintext.argmax(1)
            population = len(labels)
            encrypted_correct = int(
                (torch.tensor(encrypted_predictions) == sample_labels).sum()
            )
            plaintext_correct = int((plaintext_predictions == sample_labels).sum())
            accuracy["images"] = {
                "count": len(indices),
                "seed": args.seed,
                "population": population,
                "sampling": "uniform without replacement",
                "indices": indices.tolist(),
                "encrypted_correct": encrypted_correct,
                "plaintext_correct": plaintext_correct,
                "encrypted_top1": encrypted_correct / len(indices),
                "plaintext_top1": plaintext_correct / len(indices),
            }
        return accuracy

    return Application(
        "resnet20_cifar10",
        model,
        x,
        COMPONENTS,
        check,
        configuration={
            "parameters": model.engine.parameters.dumps(),
            "bootstrap": "3/38 real-message, sparse-slot plans for periods 16384/8192/4096, 0 -> 13 remaining rescale levels, one refresh per ReLU (19)",
            "weights": args.weights,
            "packing": "multiplexed CHW on a 32x32 plane, one ciphertext per activation (gaps 1/2/4, periods 16384/8192/4096); convolutions as generalized-diagonal BSGS maps",
            "relu": {
                "sign_degrees": list(R.SIGN_DEGREES),
                "eps": R.SIGN_EPS,
                "consumed_levels": model.relu_levels,
                "ranges": model.ranges,
            },
            "maps": [
                {
                    "name": m.name,
                    "diagonals": m.diagonal_count,
                    "products": m.bsgs.plaintext_products,
                    "baby_modulus": m.bsgs.baby,
                    "rotations": m.rotation_count,
                    "period": m.period,
                }
                for m in maps
            ],
            "rotations_per_inference": sum((m.rotation_count for m in maps))
            + len(model.head.shifts),
            "plaintext_bytes": sum((m.plaintext_bytes() for m in maps)),
            "image": args.image,
            "threads": {
                "intra_op": torch.get_num_threads(),
                "inter_op": torch.get_num_interop_threads(),
            },
        },
        secret={
            "distribution": "uniform ternary",
            "intermediate_secret_weight": model.ctx.intermediate_weight,
            "modulus_raise": "encapsulated",
        },
    )


def main() -> None:
    run_cli("resnet20_cifar10", add_arguments, build)


if __name__ == "__main__":
    main()
