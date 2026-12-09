"""Prepare retained-cache decoding and check a client-driven continuation."""

from __future__ import annotations

import gc
import time
from collections.abc import Sequence
from functools import cache as memoize
from functools import partial
from typing import TYPE_CHECKING, cast

from fhelium.values import Ciphertext

from .cache import KVCache
from .decoder import HeadOutput
from .model import Model
from .plaintexts import PlaintextStream

if TYPE_CHECKING:
    from .run import Application, Arguments, DecodeRequest, JsonRecord, Prepare

import torch
from fhelium import knobs

from . import reference as R
from .decode import Decode
from .decoder import PRESET, TOKENS

COMPONENTS = (
    "project",
    "attention",
    "ffn",
    "head",
    "layers.scores",
    "layers.maximum",
    "layers.exponent",
    "layers.inverse",
    "layers.av",
    "ctx.refresh",
    "ctx.plaintexts.transfer",
    "layers.norm1",
    "layers.ffn_normalization",
    "head_projection.mean_square",
    "layers.q_linear",
    "layers.kv_linear",
    "layers.out_linear",
    "layers.gate_up_linear",
    "layers.down_linear",
)


type CiphertextPayload = Ciphertext | Sequence[CiphertextPayload]


def payload_bytes(values: CiphertextPayload) -> int:
    if isinstance(values, Ciphertext):
        return values.data.numel() * values.data.element_size()
    return sum(payload_bytes(value) for value in values)


def errors(logits: torch.Tensor, reference: torch.Tensor) -> JsonRecord:
    reference = reference.to(logits.device)
    difference = logits - reference
    return {
        "argmax": int(logits.argmax()),
        "exact_argmax": int(reference.argmax()),
        "max_abs_logit_error": float(difference.abs().max()),
        "relative_l2_logit_error": float(
            torch.linalg.vector_norm(difference) / torch.linalg.vector_norm(reference)
        ),
    }


def build(
    args: Arguments, prepare: Prepare, *, model_class: type[Model], spec: R.Spec
) -> Application[DecodeRequest]:
    from .run import Application, JsonRecord, count_bootstraps

    if (args.tokens != TOKENS or args.teacher_forcing) and args.prompt_file is None:
        raise ValueError("512-token decode and teacher forcing require --prompt-file")
    forced_tokens: list[int] | None = None
    if args.prompt_file is not None:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(spec.cache / "tokenizer.json"))
        text_tokens = tokenizer.encode(args.prompt_file.read_text()).ids
        required = args.tokens + (args.decode_steps if args.teacher_forcing else 0)
        if len(text_tokens) < required:
            raise ValueError(
                f"prompt has {len(text_tokens)} tokens; this run needs {required}"
            )
        ids = torch.tensor(text_tokens[: args.tokens])
        if args.teacher_forcing:
            forced_tokens = text_tokens[args.tokens : required]
    else:
        ids = R.synthetic_ids(spec, TOKENS)

    prefill = prepare(
        lambda: model_class(
            weights=args.weights,
            device=args.device,
            layers=args.layers,
            graph=args.execution == "graph",
            decode_only=args.tokens == 512,
        ),
        "model",
    )
    prepare(prefill.create_keys, "evaluation keys", stage="keys")
    reference_prefill, clear_cache = prepare(
        partial(R.prefill, prefill.weights, ids), "plaintext reference"
    )
    prefill_accuracy = None
    if args.tokens == TOKENS:
        embedded = prepare(partial(prefill.encrypt_input, ids), "input encryption")
        prefill_output = prepare(
            partial(prefill.prepare, embedded), "prefill and materials"
        )
        logits = prefill.decrypt_logits(prefill_output)
        prefill_accuracy = errors(logits, reference_prefill)
        token = int(logits.argmax())
    else:
        token = int(reference_prefill.argmax())
    if forced_tokens is not None:
        token = forced_tokens[0]

    for layer in prefill.layers:
        for linear in layer.linears:
            linear.weight = None
        layer.attention_materials.values.clear()
        layer.ffn_materials.values.clear()
    prefill.head_projection.weight = None
    prefill.head_projection.materials.values.clear()
    gc.collect()
    model = prepare(partial(Decode, prefill), "decode model")

    prefill_cache = prefill.cache

    def prepare_cache() -> KVCache:
        saved = knobs.compile_disable
        knobs.compile_disable, model.ctx.generating = True, True
        try:
            return (
                model.packing.from_prefill(prefill_cache)
                if args.tokens == TOKENS
                else model.packing.encrypt(clear_cache)
            )
        finally:
            knobs.compile_disable, model.ctx.generating = saved, False

    cache = prepare(prepare_cache, "KV cache")
    # Clear temporary activations and bindings; the host arena retains prefill maps.
    for layer in prefill.layers:
        layer.attention_materials.values.clear()
        layer.ffn_materials.values.clear()
    prefill.cache.clear()
    prefill.hidden.clear()
    model.ctx.bound = None
    model.ctx.cache.clear()
    del prefill
    gc.collect()
    torch.cuda.empty_cache()
    x = prepare(lambda: model.encrypt_token(token), "decode input encryption")
    with count_bootstraps() as stats:
        prepare(lambda: model.prepare((x, cache)), "decode materials and rotation keys")
    reference, reference_cache = prepare(
        lambda: R.decode(model.weights, token, clear_cache), "decode reference"
    )

    @memoize
    def quantization_error() -> R.QuantizationErrors:
        return R.quantization_errors(
            model.weights, ids, reference_prefill, args.weights
        )

    def check(output: HeadOutput, *, full: bool = True) -> JsonRecord:
        logits = model.decrypt_logits(output)
        result = errors(logits, reference)
        result["prefill"] = prefill_accuracy
        result["input_token"] = token
        result["communication"] = {
            "client_to_server_ciphertext_bytes": payload_bytes(x),
            "server_to_client_ciphertext_bytes": payload_bytes(output),
            "scope": "Ciphertext Tensor payloads; metadata and transport framing excluded.",
        }
        continuation: list[JsonRecord] = []
        if full:
            encrypted_cache, plain_cache = model.cache, reference_cache
            continuation = [
                dict(
                    context_tokens=args.tokens,
                    input_token=token,
                    **errors(logits, reference),
                )
            ]
            for step in range(1, args.decode_steps):
                selected = (
                    forced_tokens[step]
                    if forced_tokens is not None
                    else int(logits.argmax())
                )
                if forced_tokens is None and selected == spec.eos_token:
                    break
                embedded = model.encrypt_token(selected)
                torch.cuda.synchronize(args.device)
                start = time.perf_counter()
                next_output = model.forward((embedded, encrypted_cache))
                torch.cuda.synchronize(args.device)
                latency = time.perf_counter() - start
                logits = model.decrypt_logits(next_output)
                exact, plain_cache = R.decode(model.weights, selected, plain_cache)
                encrypted_cache = model.cache
                continuation.append(
                    dict(
                        context_tokens=args.tokens + step,
                        input_token=selected,
                        server_seconds=latency,
                        **errors(logits, exact),
                    )
                )
            print("decode_continuation", continuation, flush=True)
        if full:
            result["quantization"] = cast(JsonRecord, quantization_error())
            result["continuation"] = continuation
            result["steps_completed"] = len(continuation)
            result["stop_reason"] = (
                "teacher-forcing"
                if forced_tokens is not None
                else "eos"
                if int(logits.argmax()) == spec.eos_token
                else "max_steps"
            )
            result["all_tokens_match"] = (
                prefill_accuracy is None
                or prefill_accuracy["argmax"] == prefill_accuracy["exact_argmax"]
            ) and all(row["argmax"] == row["exact_argmax"] for row in continuation)
        return result

    return Application(
        spec.name,
        model,
        (x, cache),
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
            "bootstrap_per_token": cast(JsonRecord, stats),
            "phase": "decode",
            "tokens": args.tokens,
            "layers": args.layers,
            "decode_steps": args.decode_steps,
            "continuation_mode": "teacher-forcing"
            if forced_tokens is not None
            else "interactive",
            "linear_diagonals": "once-encoded interleaved replicated plaintexts with next-layer CUDA prefetch",
            "plaintext_h2d_bytes_per_token": model.plaintext_h2d_bytes,
            "host_plaintext_arena_bytes": cast(
                PlaintextStream, model.ctx.plaintexts
            ).capacity,
            "plaintext_transfer_scope": "Operation-ready NTT plaintexts; next-layer H2D overlaps current-layer computation.",
            "weights": args.weights,
            "linear_weight_dtype": "int8",
            "numerical_reference": "float64 forward of the dequantized int8 model",
            "input": "Client-selected token after encrypted 128-token prefill"
            if args.tokens == TOKENS
            else "Client-encrypted KV from a 512-token plaintext natural-text prefix",
            "packing": "One interleaved hidden ciphertext; K/V head-interleaved token pages; one packed attention-map ciphertext; IRP BSGS linear maps",
            "kv_cache_payload_bytes": cache.payload_bytes,
            "cache_tokens_per_page": model.packing.tokens,
            "maximum_context_tokens": model.ctx.slots // spec.heads,
            "ranges": {
                k: getattr(model.ranges, k) for k in model.ranges.__dataclass_fields__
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
    )
