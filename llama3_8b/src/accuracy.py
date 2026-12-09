"""WikiText-2 next-token accuracy for the int8 plaintext and encrypted models."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import cast

import numpy as np
import torch
from fhelium import compile as fc
from fhelium import knobs
from fhelium.values import Ciphertext, CompressedPlaintext, Plaintext

from . import reference as R
from .decoder import LANES, TOKENS, Materials
from .head import finish_logits
from .model import SPEC, Model
from .run import Arguments, JsonRecord

DATASET_REVISION = "b08601e"


def sample_inputs(
    count: int, seed: int, dataset: str | Path | None = None
) -> tuple[torch.Tensor, list[int], int]:
    """Sample BOS-prefixed passages uniformly from the WikiText-2 test token stream."""
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    if dataset is None:
        from huggingface_hub import hf_hub_download

        dataset = hf_hub_download(
            repo_id="Salesforce/wikitext",
            repo_type="dataset",
            revision=DATASET_REVISION,
            filename="wikitext-2-raw-v1/test-00000-of-00001.parquet",
        )
    text = "\n\n".join(
        pq.read_table(dataset, columns=["text"], use_threads=False)["text"].to_pylist()
    )
    tokenizer = Tokenizer.from_file(str(SPEC.cache / "tokenizer.json"))
    tokens = tokenizer.encode(text, add_special_tokens=False).ids
    starts = np.random.default_rng(seed).choice(
        len(tokens) - (TOKENS - 1) + 1, count, replace=False
    )
    ids = torch.tensor(
        [[128000, *tokens[int(start) : int(start) + TOKENS - 1]] for start in starts]
    )
    return ids, starts.tolist(), len(tokens)


def plaintext_logits(model: Model, ids: torch.Tensor) -> torch.Tensor:
    """Evaluate the maintained ordinary-activation reference in CUDA float64."""
    device, spec = model.ctx.device, model.spec

    def dense(value: R.Int8Weight | torch.Tensor) -> torch.Tensor:
        if isinstance(value, R.Int8Weight):
            return value.values.to(
                device=device, dtype=torch.float64
            ) * value.scales.to(device=device, dtype=torch.float64)
        return value.to(device=device, dtype=torch.float64)

    x = model.weights.embed[ids].to(device=device, dtype=torch.float64)
    with torch.device(device):
        positions = torch.arange(len(ids))
        for layer in model.weights.layers:
            weights = R.Layer(
                **{
                    name: dense(getattr(layer, name))
                    for name in layer.__dataclass_fields__
                }
            )
            x, _ = R.layer_forward(spec, weights, x, positions)
            del weights
    restored = R.rms_norm(x[:-1], dense(model.weights.norm), spec.eps)
    return restored @ dense(model.weights.head)


class TokenLogits:
    """Select each hidden vector and apply the unnormalized vocabulary projection."""

    def __init__(self, model: Model) -> None:
        self.ctx, self.engine = model.ctx, model.engine
        for name in ("unscale", "project"):
            setattr(
                self,
                name,
                fc.compile(
                    getattr(self, name),
                    engine=self.engine,
                    graph=self.ctx.graph,
                    on_miss="compile",
                ),
            )
        self.head, self.spec = model.head_projection, model.spec
        self.materials = Materials(dict(self.head.materials.values))
        basis, plaintext_scale = cast(tuple[tuple[int, ...], float], self.head.encoding)
        self.projection_scale = (
            self.ctx.scale(self.ctx.chain.next(basis))
            * self.ctx.rho(basis)
            / plaintext_scale
        )
        blocks = torch.arange(self.spec.hidden, device=self.ctx.device) // LANES
        self.block_masks = [
            (blocks == index).to(torch.float64)
            for index in range(self.spec.hidden // LANES)
        ]

    def unscale(
        self, hidden: list[Ciphertext], materials: Materials
    ) -> list[Ciphertext]:
        """Restore true hidden units and retain level 3 for token selection."""
        ctx = self.ctx
        ctx.bound = materials.values
        return [ctx.at(value, ctx.chain[3]) for value in self.head.unscale(hidden)]

    def selector(
        self, restored: list[Ciphertext], position: int
    ) -> CompressedPlaintext | Plaintext:
        """Encode the mask of token position p in slots [256p, 256(p+1))."""
        ctx = self.ctx
        mask = torch.zeros(ctx.slots, dtype=torch.float64, device=ctx.device)
        mask[position * LANES : (position + 1) * LANES] = 1
        basis = restored[0].prime_ids
        scale = ctx.scale(ctx.chain.next(basis)) * ctx.rho(basis) / restored[0].scale
        return self.engine.prepare_compressed_plaintext(mask, basis=basis, scale=scale)

    def project(
        self,
        restored: list[Ciphertext],
        selector: CompressedPlaintext | Plaintext,
        materials: Materials,
    ) -> list[Ciphertext]:
        """Mask at level 3, broadcast the selected row, assemble a period-H vector at level 1, and project to logits at level 0."""
        ctx = self.ctx
        ctx.bound = materials.values
        parts = []
        for index, value in enumerate(restored):
            selected = ctx.rescale(
                self.engine.multiply_plaintext(ctx.ntt(value), selector),
                ctx.scale(ctx.chain[2]),
            )
            broadcast = ctx.lane_sum(
                selected, [LANES * (1 << j) for j in range(int(math.log2(TOKENS)))]
            )
            parts.append(
                ctx.multiply_plaintext(
                    ("local", "accuracy-block", index),
                    broadcast,
                    self.block_masks[index],
                    self.projection_scale,
                )
            )
        vector = ctx.coef(parts[0])
        for part in parts[1:]:
            vector = self.engine.add(vector, ctx.coef(part))
        return self.head.project(vector, materials)

    def prepare(self, hidden: list[Ciphertext]) -> None:
        """Provision the additional selection keys and plaintext masks with an Eager pass."""
        previous = knobs.compile_disable
        knobs.compile_disable, self.ctx.generating = True, True
        try:
            restored = self.unscale(hidden, self.materials)
            self.project(restored, self.selector(restored, 0), self.materials)
        finally:
            knobs.compile_disable, self.ctx.generating = previous, False


def evaluate(args: Arguments) -> JsonRecord:
    """Score the same test positions against their true next tokens in both models."""
    ids, starts, corpus_tokens = sample_inputs(
        cast(int, args.accuracy), args.seed, args.accuracy_data
    )
    path = args.output or Path("results") / SPEC.name / "accuracy.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    segments: list[JsonRecord] = []
    plaintext_correct = encrypted_correct = nonfinite_count = 0
    record: JsonRecord = {
        "app": SPEC.name,
        "execution": args.execution,
        "timed": False,
        "weights": args.weights,
        "layers": args.layers,
        "dataset": "Salesforce/wikitext",
        "configuration": "wikitext-2-raw-v1",
        "split": "test",
        "dataset_revision": DATASET_REVISION,
        "seed": args.seed,
        "requested_segments": args.accuracy,
        "sampling": "Uniform distinct starting offsets in the tokenizer's full test-token stream; each input is public BOS plus 127 consecutive test tokens.",
        "text_join": "Two newline characters between dataset text rows.",
        "positions_per_segment": TOKENS - 1,
        "corpus_tokens": corpus_tokens,
        "start_offsets": starts,
        "plaintext": "Per-output-column int8 weight-only model, dequantized to float64, with ordinary RMSNorm, softmax and SiLU.",
        "encrypted": "Encrypted prefill, unnormalized vocabulary projections and mean squares; the client completes the final RMSNorm scaling after decryption.",
        "segments": segments,
    }
    model = Model(
        weights=args.weights,
        device=args.device,
        layers=args.layers,
        graph=args.execution == "graph",
    )
    model.create_keys()
    first = model.encrypt_input(ids[0])
    model.prepare(first)
    evaluator = TokenLogits(model)
    with model.prefill_stream.bind((model.head_projection,), evaluator.materials):
        evaluator.prepare(model.hidden)
    for index, passage in enumerate(ids):
        expected = plaintext_logits(model, passage)
        _, encrypted_mean_square = model.forward(
            first if index == 0 else model.encrypt_input(passage)
        )
        mean_square = evaluator.head.decrypt_mean_square(encrypted_mean_square)
        with model.prefill_stream.bind((model.head_projection,), evaluator.materials):
            restored = evaluator.unscale(model.hidden, evaluator.materials)
            targets = passage[1:].to(expected.device)
            plain = expected.argmax(dim=-1)
            predictions: list[int | None] = []
            max_errors: list[float] = []
            relative_errors: list[float] = []
            nonfinite: list[int] = []
            for position in range(TOKENS - 1):
                selector = evaluator.selector(restored, position)
                output = evaluator.project(restored, selector, evaluator.materials)
                logits = finish_logits(
                    evaluator.head.decrypt_numerators(output),
                    mean_square[position],
                    model.spec.eps,
                )
                finite = bool(torch.isfinite(logits).all())
                predictions.append(int(logits.argmax()) if finite else None)
                if finite:
                    reference = expected[position].to(logits.device)
                    difference = logits - reference
                    max_errors.append(float(difference.abs().max()))
                    relative_errors.append(
                        float(
                            torch.linalg.vector_norm(difference)
                            / torch.linalg.vector_norm(reference)
                        )
                    )
                else:
                    nonfinite.append(position)
        plain_correct = int((plain == targets).sum())
        cipher_correct = sum(
            prediction == int(target)
            for prediction, target in zip(predictions, targets)
        )
        segment: JsonRecord = {
            "index": index,
            "start_offset": starts[index],
            "input_ids": passage.tolist(),
            "targets": targets.tolist(),
            "plaintext_predictions": plain.tolist(),
            "encrypted_predictions": predictions,
            "plaintext_correct": plain_correct,
            "encrypted_correct": cipher_correct,
            "max_abs_error": max(max_errors) if max_errors else None,
            "max_relative_l2_error": max(relative_errors) if relative_errors else None,
            "nonfinite_positions": nonfinite,
        }
        segments.append(segment)
        count = len(segments) * (TOKENS - 1)
        plaintext_correct += plain_correct
        encrypted_correct += cipher_correct
        nonfinite_count += len(nonfinite)
        plaintext_accuracy = plaintext_correct / count
        encrypted_accuracy = encrypted_correct / count
        record.update(
            positions_evaluated=count,
            plaintext_correct=plaintext_correct,
            encrypted_correct=encrypted_correct,
            plaintext_accuracy=plaintext_accuracy,
            encrypted_accuracy=encrypted_accuracy,
            nonfinite_position_count=nonfinite_count,
        )
        path.write_text(json.dumps(record, indent=2) + "\n")
        print(
            f"{count} next-token positions: encrypted {100 * encrypted_accuracy:.2f}%, "
            f"plaintext {100 * plaintext_accuracy:.2f}%",
            flush=True,
        )
    return record
