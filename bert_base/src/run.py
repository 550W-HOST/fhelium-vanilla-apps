"""Prepare and run encrypted BERT-base inference."""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import statistics
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol, TypedDict, TypeVar, cast

import torch
from fhelium import knobs
from fhelium.eager import Engine
from fhelium.values import Ciphertext
from torch.autograd.profiler_util import EventList

from . import reference as R
from .model import COMPONENTS, BertBase, Ranges
from .polynomial_reference import polynomial_forward

T = TypeVar("T")


class CheckResult(TypedDict):
    valid_tokens: int
    label: int | None
    logits: list[float]
    polynomial_logits: list[float]
    exact_logits: list[float] | None
    ckks_error: float
    approximation_error: float | None


class OutputCheck(Protocol):
    def __call__(
        self, output: list[Ciphertext], *, full: bool = True
    ) -> CheckResult: ...


class PrepareCallback(Protocol):
    def __call__(
        self,
        function: Callable[[], T],
        name: str = "prepare",
        *,
        stage: str = "materials",
    ) -> T: ...


_STARTED = time.perf_counter()


def prepare_call(
    function: Callable[[], T], name: str = "prepare", *, stage: str = "materials"
) -> T:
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
    model: BertBase
    inputs: list[Ciphertext]
    components: tuple[str, ...]
    check: OutputCheck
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
    """Set the Eager override and restore its previous value on exit."""
    saved_disable = knobs.compile_disable
    knobs.compile_disable = mode == "eager"
    try:
        yield
    finally:
        knobs.compile_disable = saved_disable


def numerical_errors(check: CheckResult) -> dict[str, float]:
    """Numerical comparison metrics for one encrypted request."""
    return {
        name: value
        for name, value in (
            ("ckks_error", check["ckks_error"]),
            ("approximation_error", check["approximation_error"]),
        )
        if value is not None
    }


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
    parser.add_argument("--weights", choices=("random", "pretrained"))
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
    if args.weights is None:
        args.weights = "pretrained" if args.accuracy is not None else "random"
    if args.accuracy is not None:
        if args.accuracy < 1 or args.layers != R.LAYERS:
            parser.error("accuracy requires a positive sample count and all 12 layers")
        from .accuracy import evaluate

        torch.cuda.set_device(args.device)
        with execution(args.execution):
            record = evaluate(
                count=args.accuracy,
                seed=args.seed,
                weights=args.weights,
                device=args.device,
                execution=args.execution,
                output=args.output or Path("results") / name / "accuracy.json",
            )
        print(
            json.dumps(
                {
                    key: value
                    for key, value in record.items()
                    if key not in ("samples", "selected_indices")
                },
                indent=2,
            )
        )
        return
    if args.repeats < 1 or args.warmup < 0:
        parser.error("repeats must be positive and warmup must be nonnegative")
    torch.cuda.set_device(args.device)
    app = build(args)
    if app.freeze_gc:
        gc.collect()
        gc.freeze()
    with execution(args.execution):
        torch.cuda.synchronize(args.device)
        start = time.perf_counter()
        output = app.forward()
        torch.cuda.synchronize(args.device)
        first_call_s = time.perf_counter() - start
        for _ in range(args.warmup):
            app.forward()
        torch.cuda.synchronize(args.device)
        startup_s = process_elapsed()
        samples, repeat_accuracy = ([], [])
        allocated, reserved = (0, 0)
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
            kernel_count = sum(event.device_type.name == "CUDA" for event in events)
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
        "--accuracy",
        type=int,
        metavar="N",
        help="evaluate N random SST-2 validation sentences; defaults to pretrained weights",
    )
    parser.add_argument("--seed", type=int, default=0, help="accuracy sampling seed")
    parser.add_argument("--layers", type=int, default=R.LAYERS)
    parser.add_argument(
        "--sentence",
        type=int,
        default=None,
        help="SST-2 validation index; default uses synthetic token ids",
    )


def build(
    args: argparse.Namespace, prepare: PrepareCallback = prepare_call
) -> Application:
    model = prepare(
        lambda: BertBase(
            weights=args.weights,
            device=args.device,
            layers=args.layers,
            graph=args.execution == "graph",
        ),
        "model",
    )
    prepare(model.create_keys, "evaluation keys", stage="keys")
    if args.sentence is None:
        ids, valid, label = (R.synthetic_ids(), 128, None)
    else:
        item = R.sst2_validation()[args.sentence]
        ids, valid = R.tokenize(item["text"])
        label = item["label"]
    x = prepare(lambda: model.encrypt_input(ids, valid), "input encryption")
    prepare(lambda: model.prepare(x), "plaintext materials and rotation keys")
    ranges = Ranges()
    embedded = R.embed(model.weights, ids)
    exact = (
        R.exact_forward(model.weights, embedded, valid)
        if args.layers == R.LAYERS
        else None
    )
    approximate = polynomial_forward(model, embedded, valid)

    def check(output: list[Ciphertext], *, full: bool = True) -> CheckResult:
        logits = model.decrypt_logits(output)
        return {
            "valid_tokens": valid,
            "label": label,
            "logits": logits.tolist(),
            "polynomial_logits": approximate.tolist(),
            "exact_logits": None if exact is None else exact.tolist(),
            "ckks_error": float((logits - approximate).abs().max().item()),
            "approximation_error": None
            if exact is None
            else float((approximate - exact).abs().max().item()),
        }

    return Application(
        "bert_base",
        model,
        x,
        COMPONENTS,
        check,
        configuration={
            "gc_frozen": True,
            "preset": "slots32768-scale40-levels29-boot13",
            "bootstrap": {
                "profile": "3/38",
                "source_basis": model.ctx.plan.source_basis,
                "output_basis": model.ctx.plan.output_basis,
                "levels_remaining_before": model.engine.levels_remaining(
                    model.ctx.plan.source_basis
                ),
                "levels_remaining_after": model.engine.levels_remaining(
                    model.ctx.plan.output_basis
                ),
                "input_scale": model.ctx.plan.input_scale,
            },
            "tokens": 128,
            "layers": args.layers,
            "weights": args.weights,
            "input": "synthetic token ids"
            if args.sentence is None
            else f"SST-2 validation {args.sentence}",
            "packing": "token-major residual/FFN (256 lanes per token), HALO head-wise Q/K/V (16 lanes per head, 4 ciphertexts), scores 8 ciphertexts",
            "ranges": {
                "score": ranges.score,
                "ln1_variance": ranges.ln1_variance,
                "ln2_variance": ranges.ln2_variance,
                "denominator": ranges.denominator,
                "tanh": model.tanh_radius,
            },
            "threads": {
                "intra_op": torch.get_num_threads(),
                "inter_op": torch.get_num_interop_threads(),
            },
        },
        secret={
            "distribution": "uniform ternary",
            "intermediate_secret_weight": 48,
            "modulus_raise": "encapsulated",
        },
        freeze_gc=True,
    )


def main() -> None:
    run_cli("bert_base", add_arguments, build)


if __name__ == "__main__":
    main()
