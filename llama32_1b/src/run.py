"""Prepare and run encrypted Llama prefill inference."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import statistics
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Protocol, TypedDict, cast

import numpy as np
import torch
from fhelium import knobs
from fhelium.bootstrap import PreparedBootstrap
from fhelium.eager import Engine
from fhelium.values import Ciphertext
from torch._C._autograd import DeviceType, _ProfilerResult

from . import reference as R
from .cache import KVCache
from .decoder import PRESET, TOKENS, HeadOutput
from .model import COMPONENTS, SPEC, Model, Ranges

_STARTED = time.perf_counter()

type JsonValue = (
    None | bool | int | float | str | Sequence[JsonValue] | Mapping[str, JsonValue]
)
type JsonRecord = dict[str, JsonValue]
type DecodeRequest = tuple[Ciphertext, KVCache]


class Arguments(argparse.Namespace):
    execution: str
    device: str
    weights: str
    warmup: int
    repeats: int
    output: Path | None
    count_kernels: bool
    accuracy: int | None
    seed: int
    accuracy_data: Path | None
    phase: str
    tokens: int
    decode_steps: int
    prompt_file: Path | None
    teacher_forcing: bool
    layers: int
    reference_logits: Path | None


class Prepare(Protocol):
    def __call__[T](
        self,
        function: Callable[[], T],
        name: str = "prepare",
        *,
        stage: str = "materials",
    ) -> T: ...


class Runnable[Request](Protocol):
    @property
    def engine(self) -> Engine: ...

    def forward(self, request: Request, /) -> HeadOutput: ...


class Check(Protocol):
    def __call__(self, output: HeadOutput, *, full: bool = True) -> JsonRecord: ...


class BootstrapStats(TypedDict):
    count: int
    slot_periods: list[int]
    input_basis: tuple[int, ...] | None
    output_basis: tuple[int, ...] | None
    input_level: int | None
    output_level: int | None
    input_scale: float | None
    output_scale: float | None


def prepare_call[T](
    function: Callable[[], T], name: str = "prepare", *, stage: str = "materials"
) -> T:
    """Prepare one resource; a caller can replace this callback to observe stages."""
    return function()


@dataclass
class Application[Request]:
    """One prepared encrypted request and its plaintext comparison.

    ``forward()`` runs the request. ``check(output)`` decrypts the returned value
    and compares it with the app's reference. ``components`` names methods that
    observers can instrument on ``model``. ``inputs`` remains available for capture.
    """

    name: str
    model: Runnable[Request]
    inputs: Request
    components: tuple[str, ...]
    check: Check
    configuration: JsonRecord = field(default_factory=dict)
    secret: JsonRecord = field(default_factory=dict)
    freeze_gc: bool = True

    @property
    def engine(self) -> Engine:
        return self.model.engine

    def forward(self) -> HeadOutput:
        return self.model.forward(self.inputs)


@contextmanager
def execution(mode: str) -> Iterator[None]:
    """Temporarily enable or disable compiled execution for an inference call."""
    saved_disable = knobs.compile_disable
    knobs.compile_disable = mode == "eager"
    try:
        yield
    finally:
        knobs.compile_disable = saved_disable


def numerical_errors(check: JsonRecord) -> JsonRecord:
    """Numerical comparison metrics for one encrypted request."""
    names = (
        "max_abs_error_vs_polynomial",
        "ckks_error",
        "max_abs_logit_error",
        "relative_l2_logit_error",
        "approximation_error",
    )
    return {name: check[name] for name in names if check.get(name) is not None}


@contextmanager
def count_bootstraps() -> Iterator[BootstrapStats]:
    """Count refreshed ciphertexts during the app's Eager preparation pass."""
    original = PreparedBootstrap.__call__
    slot_periods: set[int] = set()
    stats: BootstrapStats = {
        "count": 0,
        "slot_periods": [],
        "input_basis": None,
        "output_basis": None,
        "input_level": None,
        "output_level": None,
        "input_scale": None,
        "output_scale": None,
    }

    def invoke(self: PreparedBootstrap, value: Ciphertext) -> Ciphertext:
        stats["count"] += math.prod(value.batch_shape)
        slot_periods.add(self.plan.slots)
        stats["input_basis"] = self.plan.source_basis
        stats["output_basis"] = self.plan.output_basis
        stats["input_level"] = self.plan.chain.level(self.plan.source_basis)
        stats["output_level"] = self.plan.chain.level(self.plan.output_basis)
        stats["input_scale"] = value.scale
        output = original(self, value)
        stats["output_scale"] = output.scale
        return output

    PreparedBootstrap.__call__ = invoke
    try:
        yield stats
    finally:
        PreparedBootstrap.__call__ = original
        stats["slot_periods"] = sorted(slot_periods)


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
    build: Callable[
        [Arguments], Application[list[Ciphertext]] | Application[DecodeRequest]
    ],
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
    args = parser.parse_args(namespace=Arguments())
    if args.repeats < 1 or args.warmup < 0:
        parser.error("repeats must be positive and warmup must be nonnegative")
    torch.cuda.set_device(args.device)
    if args.accuracy is not None:
        if args.accuracy < 1:
            parser.error("--accuracy must be a positive number of passages")
        if args.phase != "prefill" or args.tokens != TOKENS:
            parser.error("--accuracy evaluates 128-token prefill passages")
        from .accuracy import evaluate

        with execution(args.execution):
            evaluate(args)
        return
    print("preparation started", flush=True)
    app = build(args)
    print("preparation completed", flush=True)
    if app.freeze_gc:
        gc.collect()
        gc.freeze()
    path = args.output or Path("results") / name / f"{args.execution}.json"
    path.parent.mkdir(parents=True, exist_ok=True)

    def save_record(record: JsonRecord) -> None:
        path.write_text(json.dumps(record, indent=2) + "\n")

    with execution(args.execution):
        torch.cuda.synchronize(args.device)
        print("first call started", flush=True)
        start = time.perf_counter()
        app.forward()
        torch.cuda.synchronize(args.device)
        first_call_s = time.perf_counter() - start
        print(
            f"first call completed: synchronized wall {first_call_s:.6f} s", flush=True
        )
        for _ in range(args.warmup):
            app.forward()
        torch.cuda.synchronize(args.device)
        print(f"warmup completed: {args.warmup} calls", flush=True)
        startup_s = process_elapsed()
        samples: list[float] = []
        wall_samples: list[float] = []
        repeat_accuracy: list[JsonRecord] = []
        allocated, reserved = (0, 0)
        output: HeadOutput | None = None
        for index in range(args.repeats):
            torch.cuda.reset_peak_memory_stats(args.device)
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            wall_start = time.perf_counter()
            start.record()
            output = app.forward()
            end.record()
            end.synchronize()
            wall_samples.append((time.perf_counter() - wall_start) * 1000)
            samples.append(start.elapsed_time(end))
            allocated = max(allocated, torch.cuda.max_memory_allocated(args.device))
            reserved = max(reserved, torch.cuda.max_memory_reserved(args.device))
            print(
                f"sample {index + 1}: CUDA {samples[-1]:.3f} ms, synchronized wall {wall_samples[-1]:.3f} ms",
                flush=True,
            )
            repeat_accuracy.append(numerical_errors(app.check(output, full=False)))
        memory = {"peak_allocated_bytes": allocated, "peak_reserved_bytes": reserved}
        accuracy = app.check(cast(HeadOutput, output))
        record: JsonRecord = {
            "app": name,
            "gc_frozen": app.freeze_gc,
            "execution": args.execution,
            "gpu": torch.cuda.get_device_name(args.device),
            "configuration": app.configuration,
            "latency_ms": {
                "median": statistics.median(samples),
                "samples": samples,
                "wall_samples": wall_samples,
            },
            "memory": memory,
            "startup_s": startup_s,
            "first_call_s": first_call_s,
            "accuracy": accuracy,
            "repeat_accuracy": repeat_accuracy,
            "kernel_count": None,
        }
        save_record(record)
        print("timing and numerical results written", flush=True)
        if args.count_kernels:
            print("CUDA activity profiling started", flush=True)
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA]
            ) as profiler:
                app.forward()
                torch.cuda.synchronize(args.device)
            autograd_profile = cast(torch.autograd.profiler.profile, profiler.profiler)
            kineto = cast(_ProfilerResult, autograd_profile.kineto_results)
            record["kernel_count"] = sum(
                event.device_type() == DeviceType.CUDA and not event.is_hidden_event()
                for event in kineto.events()
            )
            save_record(record)
            print(
                f"CUDA activity profiling completed: {record['kernel_count']} activities",
                flush=True,
            )
    if app.freeze_gc:
        gc.unfreeze()
    print(json.dumps(record, indent=2))


def add_arguments(parser: argparse.ArgumentParser, spec: R.Spec = SPEC) -> None:
    parser.add_argument(
        "--accuracy",
        type=int,
        metavar="N",
        help="evaluate N WikiText-2 test passages, with 127 next-token predictions per passage",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="sampling seed for --accuracy"
    )
    parser.add_argument(
        "--accuracy-data",
        type=Path,
        help="local WikiText-2-raw-v1 test Parquet file; downloaded from Hugging Face when omitted",
    )
    parser.add_argument("--phase", choices=("prefill", "decode"), default="prefill")
    parser.add_argument("--tokens", type=int, default=TOKENS, choices=(128, 512))
    parser.add_argument(
        "--decode-steps",
        type=int,
        default=3,
        help="maximum continuation steps; interactive decoding stops at EOS",
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        help="natural-text prefix and optional teacher-forced continuation",
    )
    parser.add_argument(
        "--teacher-forcing",
        action="store_true",
        help="use the next tokens from --prompt-file as the continuation inputs",
    )
    parser.add_argument("--layers", type=int, default=spec.layers)
    parser.add_argument(
        "--reference-logits",
        type=Path,
        help="float64 .npy dequantized-int8 reference logits for this input",
    )


def build(
    args: Arguments,
    prepare: Prepare = prepare_call,
    *,
    model_class: type[Model] = Model,
    spec: R.Spec = SPEC,
) -> Application[list[Ciphertext]] | Application[DecodeRequest]:
    if args.phase == "decode":
        from .decode_run import build as build_decode

        return build_decode(args, prepare, model_class=model_class, spec=spec)
    if args.tokens != TOKENS:
        raise ValueError(
            "prefill requires 128 tokens; use decode with --prompt-file for a 512-token context"
        )
    model = prepare(
        lambda: model_class(
            weights=args.weights,
            device=args.device,
            layers=args.layers,
            graph=args.execution == "graph",
        ),
        "model",
    )
    prepare(model.create_keys, "evaluation keys", stage="keys")
    ids = R.synthetic_ids(spec, args.tokens)
    x = prepare(lambda: model.encrypt_input(ids), "input encryption")
    prepare(lambda: model.prepare(x), "plaintext materials and rotation keys")
    ranges = model.ranges

    @cache
    def reference_logits() -> torch.Tensor:
        if args.reference_logits:
            return torch.from_numpy(np.load(args.reference_logits))
        reference, _ = R.prefill(model.weights, ids)
        return reference

    @cache
    def quantization_error() -> R.QuantizationErrors:
        return R.quantization_errors(
            model.weights, ids, reference_logits(), args.weights
        )

    def check(output: HeadOutput, *, full: bool = True) -> JsonRecord:
        logits = model.decrypt_logits(output)
        reference = reference_logits().to(logits.device)
        difference = logits - reference
        result: JsonRecord = {
            "argmax": int(logits.argmax()),
            "exact_argmax": int(reference.argmax()),
            "max_abs_logit_error": float(difference.abs().max()),
            "relative_l2_logit_error": float(
                torch.linalg.vector_norm(difference)
                / torch.linalg.vector_norm(reference)
            ),
        }
        if full:
            result["quantization"] = cast(JsonRecord, quantization_error())
        return result

    return Application(
        spec.name,
        model,
        x,
        COMPONENTS,
        check,
        configuration={
            "preset": PRESET.value,
            "bootstrap": {
                "function": "3/38",
                "input_basis": model.ctx.plan.source_basis,
                "output_basis": model.ctx.plan.output_basis,
                "input_level": model.engine.levels_remaining(
                    model.ctx.plan.source_basis
                ),
                "output_level": model.engine.levels_remaining(
                    model.ctx.plan.output_basis
                ),
                "levels_recovered": model.ctx.plan.refresh_window,
            },
            "phase": args.phase,
            "tokens": args.tokens,
            "layers": args.layers,
            "linear_diagonals": model.linear_diagonals,
            "weights": args.weights,
            "linear_weight_dtype": "int8",
            "numerical_reference": "float64 forward of the dequantized int8 model",
            "plaintext_h2d_bytes_per_prefill": model.plaintext_h2d_bytes,
            "host_plaintext_arena_bytes": model.host_plaintext_arena_bytes,
            "weight_h2d_bytes_per_prefill": model.weight_h2d_bytes,
            "input": "synthetic token ids (BOS + 127 random)",
            "packing": "token-major hidden/FFN (256 lanes per token), head-wise Q/K/V (8 lanes per head, K/V repeated per query head), complex-paired linear outputs, causal scores 16 ciphertexts",
            "ranges": {k: getattr(ranges, k) for k in Ranges.__dataclass_fields__},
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
    run_cli(SPEC.name, add_arguments, build)


if __name__ == "__main__":
    main()
