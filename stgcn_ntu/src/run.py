"""Prepare and run encrypted ST-GCN inference."""

from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import platform
import statistics
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal, Protocol, TypedDict, cast

import numpy as np
import torch
from fhelium import knobs
from fhelium.eager import Engine
from fhelium.values import Ciphertext
from torch.autograd.profiler_util import EventList

from . import reference as R
from .model import COMPONENTS, Stgcn

_STARTED = time.perf_counter()


class CheckResult(TypedDict):
    logits: list[float]
    polynomial_logits: list[float]
    relu_logits: list[float]
    ckks_error: float
    approximation_error: float
    max_abs_logit: float
    argmax: list[int]
    top1_accuracy: float | None


class Check(Protocol):
    def __call__(self, output: Ciphertext, *, full: bool = True) -> CheckResult: ...


class Prepare(Protocol):
    def __call__[T](
        self,
        function: Callable[[], T],
        name: str = "prepare",
        *,
        stage: str = "materials",
    ) -> T: ...


class Arguments(argparse.Namespace):
    execution: Literal["eager", "compile", "graph"]
    device: str
    warmup: int
    repeats: int
    output: Path | None
    count_kernels: bool
    accuracy: int | None
    seed: int
    labels: Path | None
    data: Path | None
    sample: int
    amplitude: float
    ranges: Path | None
    reference_record: Path | None


class AccuracySample(TypedDict):
    dataset_index: int
    name: str
    label: int
    plaintext_argmax: int
    encrypted_argmax: int
    plaintext_correct: bool
    encrypted_correct: bool
    encrypted_finite: bool
    max_abs_error_vs_polynomial: float | None
    encrypted_logits: list[float]


def prepare_call[T](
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
    model: Stgcn
    inputs: Ciphertext
    components: tuple[str, ...]
    check: Check
    configuration: dict[str, object] = field(default_factory=dict)
    secret: dict[str, str] = field(default_factory=dict)
    freeze_gc: bool = True

    @property
    def engine(self) -> Engine:
        return self.model.engine

    def forward(self) -> Ciphertext:
        return self.model.forward(self.inputs)


@contextmanager
def execution(mode: str) -> Iterator[None]:
    """Enable or disable compiled execution; each model owns its graph setting."""
    saved_disable = knobs.compile_disable
    knobs.compile_disable = mode == "eager"
    try:
        yield
    finally:
        knobs.compile_disable = saved_disable


def numerical_errors(check: CheckResult) -> dict[str, float]:
    """Numerical comparison metrics for one encrypted request."""
    return {
        "ckks_error": check["ckks_error"],
        "approximation_error": check["approximation_error"],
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
    build: Callable[[Arguments], Application],
) -> None:
    """Build one request, measure inference, compare outputs, and write JSON."""
    parser = argparse.ArgumentParser(description=f"Encrypted {name} inference")
    parser.add_argument(
        "--execution", choices=("eager", "compile", "graph"), default="graph"
    )
    parser.add_argument("--device", default="cuda:0")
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
    if args.accuracy is not None:
        if args.accuracy < 1 or args.data is None or args.labels is None:
            parser.error("--accuracy requires a positive count, --data and --labels")
        torch.cuda.set_device(args.device)
        run_accuracy(args, args.data, args.labels, args.accuracy)
        return
    torch.cuda.set_device(args.device)
    with execution("eager"):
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
            kernel_count = sum(
                (
                    event.device_type.name == "CUDA"
                    for event in cast(EventList, profiler.events())
                )
            )
    if app.freeze_gc:
        gc.unfreeze()
    record = {
        "app": name,
        "load_average": list(os.getloadavg()),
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


def run_accuracy(
    args: Arguments, data_path: Path, labels_path: Path, count: int
) -> None:
    """Compare encrypted and ordinary-ReLU predictions on sampled sequences."""
    data = np.load(data_path, mmap_mode="r")
    with labels_path.open("rb") as stream:
        labels_data: tuple[list[str], list[int]] = pickle.load(stream)
    names, labels = labels_data
    indices = np.random.default_rng(args.seed).choice(len(data), count, replace=False)
    with execution("eager"):
        model = Stgcn(device=args.device, ranges=args.ranges, execution=args.execution)
        model.create_keys()
        first = model.encrypt_input(
            torch.tensor(data[indices[0]], dtype=torch.float64, device=args.device)
        )
        model.prepare(first)
        del first
    samples: list[AccuracySample] = []
    record: dict[str, object] = {
        "app": "stgcn_ntu",
        "execution": args.execution,
        "population": len(data),
        "seed": args.seed,
        "sampling": "uniform without replacement",
        "selected_indices": indices.tolist(),
        "plaintext": "official checkpoint, ordinary ReLU",
        "plaintext_dtype": "float64",
        "gpu": torch.cuda.get_device_name(args.device),
        "parameters": model.engine.parameters.dumps(),
        "threads": {
            "intra_op": torch.get_num_threads(),
            "inter_op": torch.get_num_interop_threads(),
        },
        "samples": samples,
    }
    path = args.output or Path("results/stgcn_ntu") / f"accuracy-{args.execution}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    gc.collect()
    gc.freeze()
    try:
        with execution(args.execution):
            for index in indices:
                x = torch.tensor(data[index], dtype=torch.float64, device=args.device)
                original = R.forward(model.weights, x)
                polynomial = R.forward(model.weights, x, ranges=model.ranges)
                encrypted = model.encrypt_input(x)
                result = model.forward(encrypted)
                logits = model.decrypt_logits(result)
                finite = bool(torch.isfinite(logits).all())
                plaintext_finite = bool(torch.isfinite(original).all())
                prediction = int(logits.argmax())
                plaintext_prediction = int(original.argmax())
                label = int(labels[index])
                samples.append(
                    {
                        "dataset_index": int(index),
                        "name": names[index],
                        "label": label,
                        "plaintext_argmax": plaintext_prediction,
                        "encrypted_argmax": prediction,
                        "plaintext_correct": plaintext_finite
                        and plaintext_prediction == label,
                        "encrypted_correct": finite and prediction == label,
                        "encrypted_finite": finite,
                        "max_abs_error_vs_polynomial": (
                            float(torch.abs(logits - polynomial).max())
                            if finite and torch.isfinite(polynomial).all()
                            else None
                        ),
                        "encrypted_logits": logits.tolist(),
                    }
                )
                completed = len(samples)
                record["count"] = completed
                plaintext_correct = sum(item["plaintext_correct"] for item in samples)
                encrypted_correct = sum(item["encrypted_correct"] for item in samples)
                record.update(
                    plaintext_correct=plaintext_correct,
                    encrypted_correct=encrypted_correct,
                    plaintext_accuracy_pct=100 * plaintext_correct / completed,
                    encrypted_accuracy_pct=100 * encrypted_correct / completed,
                )
                path.write_text(json.dumps(record, indent=2) + "\n")
                print(
                    f"{completed}/{len(indices)}: plaintext {plaintext_correct}/{completed}, "
                    f"encrypted {encrypted_correct}/{completed}",
                    flush=True,
                )
                del encrypted, result
    finally:
        gc.unfreeze()
    print(
        json.dumps(
            {
                key: value
                for key, value in record.items()
                if key.endswith("accuracy_pct")
            },
            indent=2,
        )
    )


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--accuracy", type=int, help="evaluate N sampled validation sequences"
    )
    parser.add_argument(
        "--seed", type=int, default=20261208, help="accuracy sampling seed"
    )
    parser.add_argument(
        "--labels", type=Path, help="official val_label.pkl for accuracy"
    )
    parser.add_argument(
        "--data", type=Path, help="official preprocessed [N,3,300,25,2] NumPy dataset"
    )
    parser.add_argument("--sample", type=int, default=0, help="sample index in --data")
    parser.add_argument(
        "--amplitude",
        type=float,
        default=0.3,
        help="synthetic motion amplitude in data-BN standard deviations",
    )
    parser.add_argument(
        "--ranges",
        type=Path,
        help="JSON containing replacement calibrated activation ranges",
    )
    parser.add_argument(
        "--reference-record", type=Path, help="plaintext logits for the selected input"
    )


def build(args: Arguments, prepare: Prepare = prepare_call) -> Application:
    model = prepare(
        lambda: Stgcn(device=args.device, ranges=args.ranges, execution=args.execution),
        "model",
    )
    prepare(model.create_keys, "evaluation keys and bootstrap", stage="keys")
    x = (
        torch.tensor(
            np.load(args.data, mmap_mode="r")[args.sample],
            dtype=torch.float64,
            device=args.device,
        )
        if args.data
        else R.synthetic_input(amplitude=args.amplitude, device=args.device)
    )
    ct = prepare(lambda: model.encrypt_input(x), "input encryption")
    prepare(lambda: model.prepare(ct), "plaintexts and integer matrices")
    if args.reference_record:
        record = json.loads(args.reference_record.read_text())
        reference = torch.tensor(
            record["polynomial_logits"], dtype=torch.float64, device=args.device
        )
        original = torch.tensor(
            record["relu_logits"], dtype=torch.float64, device=args.device
        )
    else:
        with torch.device(args.device):
            reference = R.forward(model.weights, x, ranges=model.ranges)
            original = R.forward(model.weights, x)

    def check(output: Ciphertext, *, full: bool = True) -> CheckResult:
        logits = model.decrypt_logits(output)
        return {
            "logits": logits.tolist(),
            "polynomial_logits": reference.tolist(),
            "relu_logits": original.tolist(),
            "ckks_error": float(torch.abs(logits - reference).max()),
            "approximation_error": float(torch.abs(reference - original).max()),
            "max_abs_logit": float(torch.abs(reference).max()),
            "argmax": [
                int(logits.argmax()),
                int(reference.argmax()),
                int(original.argmax()),
            ],
            "top1_accuracy": None,
        }

    return Application(
        "stgcn_ntu",
        model,
        ct,
        COMPONENTS,
        check,
        configuration={
            "bootstrap": {
                "profile": "3/38",
                "source_basis": model.ctx.plan.source_basis,
                "output_basis": model.ctx.plan.output_basis,
                "input_scale": model.ctx.plan.input_scale,
                "source_level": model.ctx.chain.level(model.ctx.plan.source_basis),
                "output_level": model.ctx.chain.level(model.ctx.plan.output_basis),
                "recovered_levels": model.ctx.plan.refresh_window,
                "activation_sites": 20,
                "ciphertext_refreshes": (1 + model.ctx.relu.intermediate_refreshes)
                * sum(
                    block.hidden.groups + block.target.groups for block in model.blocks
                ),
                "slots": 32768,
                "intermediate_weight": 48,
            },
            "basis_schedule": {
                "linear_input": model.ctx.linear_basis,
                "linear_output": model.ctx.refresh_basis,
                "bootstrap_output": model.ctx.plan.output_basis,
                "polynomial_levels": model.ctx.relu.polynomial_levels,
            },
            "parameters": model.engine.parameters.dumps(),
            "request_batch_size": 1,
            "input_ciphertexts": model.input_layout.groups,
            "output_ciphertexts": 1,
            "output_scale": model.head_scale,
            "feature_ciphertexts": [block.target.groups for block in model.blocks],
            "channels_per_ciphertext": [block.target.lanes for block in model.blocks],
            "activation_ciphertexts": sum(
                block.hidden.groups + block.target.groups for block in model.blocks
            ),
            "relu_polynomial_degrees": [len(c) - 1 for c in R.sign_stages()],
            "input_scale": ct.scale,
            "activation_scale": model.ctx.activation_scale,
            "weights": model.weights.name,
            "input": (
                f"NTU RGB+D sample {args.sample}, T={R.FRAMES}, V={R.JOINTS}, M={R.PERSONS}"
                if args.data
                else f"synthetic skeleton motion, amplitude {args.amplitude} sigma, T={R.FRAMES}, V={R.JOINTS}, M={R.PERSONS}"
            ),
            "packing": "2/4/8 channels per ciphertext; slot lane*plane + 50*pi_b(frame) + 25*person + joint position; stride compaction and channel reassignment share the temporal map",
            "channel_mixing": "Engine.sum_integer_scalar_products",
            "range_source": json.loads(
                (args.ranges or Path(R.__file__).with_name("ranges.json")).read_text()
            )["source"],
            "threads": {
                "intra_op": torch.get_num_threads(),
                "inter_op": torch.get_num_interop_threads(),
            },
        },
        secret={"distribution": "uniform ternary"},
        freeze_gc=True,
    )


def main() -> None:
    run_cli("stgcn_ntu", add_arguments, build)


if __name__ == "__main__":
    main()
