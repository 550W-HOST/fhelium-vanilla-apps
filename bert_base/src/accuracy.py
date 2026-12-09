"""Evaluate encrypted and ordinary plaintext BERT on a random SST-2 sample."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import TypedDict

import numpy as np

from . import reference as R
from .model import BertBase
from .polynomial_reference import polynomial_forward


class SampleResult(TypedDict):
    index: int
    valid_tokens: int
    label: int
    encrypted_logits: list[float]
    plaintext_logits: list[float]
    polynomial_logits: list[float]
    ckks_error: float
    approximation_error: float


def evaluate(
    *, count: int, seed: int, weights: str, device: str, execution: str, output: Path
) -> dict[str, object]:
    """Compare the same sampled sentences with the encrypted and ordinary models."""
    items = R.sst2_validation()
    indices = (
        np.random.default_rng(seed).choice(len(items), count, replace=False).tolist()
    )
    model = BertBase(weights=weights, device=device, graph=execution == "graph")
    model.create_keys()
    rows: list[SampleResult] = []
    encrypted_correct = plaintext_correct = agreement = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, object] = {
        "dataset": "SST-2 validation",
        "population": len(items),
        "seed": seed,
        "sampling": "numpy.default_rng(seed).choice(population, count, replace=False)",
        "selected_indices": indices,
        "count": 0,
        "execution": execution,
        "weights": weights,
        "plaintext_model": "Ordinary GELU, softmax, LayerNorm and tanh, evaluated in float64",
        "samples": rows,
    }
    for position, index in enumerate(indices):
        item = items[index]
        ids, valid = R.tokenize(item["text"])
        embedded = R.embed(model.weights, ids)
        exact = R.exact_forward(model.weights, embedded, valid)
        polynomial = polynomial_forward(model, embedded, valid)
        x = model.encrypt_input(ids, valid)
        if position == 0:
            model.prepare(x)
            gc.collect()
            gc.freeze()
        logits = model.decrypt_logits(model.forward(x))
        rows.append(
            {
                "index": index,
                "valid_tokens": valid,
                "label": item["label"],
                "encrypted_logits": logits.tolist(),
                "plaintext_logits": exact.tolist(),
                "polynomial_logits": polynomial.tolist(),
                "ckks_error": float((logits - polynomial).abs().max().item()),
                "approximation_error": float((polynomial - exact).abs().max().item()),
            }
        )
        encrypted_prediction = int(logits.argmax().item())
        plaintext_prediction = int(exact.argmax().item())
        encrypted_correct += int(encrypted_prediction == item["label"])
        plaintext_correct += int(plaintext_prediction == item["label"])
        agreement += int(encrypted_prediction == plaintext_prediction)
        record.update(
            {
                "count": len(rows),
                "encrypted_accuracy": encrypted_correct / len(rows),
                "plaintext_accuracy": plaintext_correct / len(rows),
                "encrypted_plaintext_agreement": agreement / len(rows),
                "max_ckks_error": max(r["ckks_error"] for r in rows),
                "max_approximation_error": max(r["approximation_error"] for r in rows),
            }
        )
        output.write_text(json.dumps(record, indent=2) + "\n")
        print(
            f"{len(rows)}/{count}: encrypted={record['encrypted_accuracy']:.1%}, "
            f"plaintext={record['plaintext_accuracy']:.1%}",
            flush=True,
        )
    gc.unfreeze()
    return record
