"""BERT-base weights, tokenization and clear-text reference forwards.

:func:`load_weights` returns the encoder, pooler and classifier tensors of a Hugging Face ``BertForSequenceClassification`` checkpoint (``pretrained``) or random tensors of the same shapes (``random``). :func:`exact_forward` evaluates the original model in float64; :func:`polynomial_forward` evaluates the circuit of :mod:`bert_base.model` in clear text, with the same polynomial approximations and ranges, so that encrypted outputs can be compared against both.
"""

from __future__ import annotations

import json
import math
import os
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict, cast

import torch

CACHE_ROOT = Path(os.environ.get("FHELIUM_GALLERY_CACHE", Path.cwd() / ".cache"))
CACHE = CACHE_ROOT / "bert_base"
CHECKPOINT = CACHE / "textattack-bert-base-uncased-SST-2"
SST2_VALIDATION = CACHE / "sst2-validation.jsonl"
LAYERS, HIDDEN, HEADS, HEAD_DIM, FFN = (12, 768, 12, 64, 3072)
LN_EPS = 1e-12


@dataclass
class Layer:
    wq: torch.Tensor
    bq: torch.Tensor
    wk: torch.Tensor
    bk: torch.Tensor
    wv: torch.Tensor
    bv: torch.Tensor
    wo: torch.Tensor
    bo: torch.Tensor
    ln1_g: torch.Tensor
    ln1_b: torch.Tensor
    w1: torch.Tensor
    b1: torch.Tensor
    w2: torch.Tensor
    b2: torch.Tensor
    ln2_g: torch.Tensor
    ln2_b: torch.Tensor


@dataclass
class Weights:
    word: torch.Tensor
    position: torch.Tensor
    token_type: torch.Tensor
    emb_ln_g: torch.Tensor
    emb_ln_b: torch.Tensor
    layers: list[Layer]
    pool_w: torch.Tensor
    pool_b: torch.Tensor
    cls_w: torch.Tensor
    cls_b: torch.Tensor


def _checkpoint_file(filename: str) -> Path:
    path = CHECKPOINT / filename
    if not path.exists():
        from huggingface_hub import hf_hub_download

        hf_hub_download(
            "textattack/bert-base-uncased-SST-2",
            filename,
            revision="95f0f6f8",
            local_dir=CHECKPOINT,
        )
    return path


def load_weights(kind: str = "pretrained", seed: int = 0) -> Weights:
    """Load the SST-2 checkpoint, or draw BERT-initialized random weights (normal, std 0.02) of the same shapes."""
    checkpoint = _checkpoint_file("pytorch_model.bin")
    if kind == "pretrained":
        sd = torch.load(checkpoint, map_location="cpu", weights_only=True)
        sd = {k: v.double() for k, v in sd.items()}
    else:
        g = torch.Generator().manual_seed(seed)
        ref = torch.load(checkpoint, map_location="meta", weights_only=True)
        sd = {}
        for k, v in ref.items():
            if k.endswith("LayerNorm.weight"):
                sd[k] = torch.ones(v.shape, dtype=torch.float64)
            elif k.endswith("bias") or k.endswith("LayerNorm.bias"):
                sd[k] = torch.zeros(v.shape, dtype=torch.float64)
            else:
                sd[k] = torch.randn(v.shape, generator=g, dtype=torch.float64) * 0.02
    p = "bert.encoder.layer."
    layers = []
    for i in range(LAYERS):
        a = f"{p}{i}."
        layers.append(
            Layer(
                wq=sd[a + "attention.self.query.weight"].T.contiguous(),
                bq=sd[a + "attention.self.query.bias"],
                wk=sd[a + "attention.self.key.weight"].T.contiguous(),
                bk=sd[a + "attention.self.key.bias"],
                wv=sd[a + "attention.self.value.weight"].T.contiguous(),
                bv=sd[a + "attention.self.value.bias"],
                wo=sd[a + "attention.output.dense.weight"].T.contiguous(),
                bo=sd[a + "attention.output.dense.bias"],
                ln1_g=sd[a + "attention.output.LayerNorm.weight"],
                ln1_b=sd[a + "attention.output.LayerNorm.bias"],
                w1=sd[a + "intermediate.dense.weight"].T.contiguous(),
                b1=sd[a + "intermediate.dense.bias"],
                w2=sd[a + "output.dense.weight"].T.contiguous(),
                b2=sd[a + "output.dense.bias"],
                ln2_g=sd[a + "output.LayerNorm.weight"],
                ln2_b=sd[a + "output.LayerNorm.bias"],
            )
        )
    e = "bert.embeddings."
    return Weights(
        word=sd[e + "word_embeddings.weight"],
        position=sd[e + "position_embeddings.weight"],
        token_type=sd[e + "token_type_embeddings.weight"],
        emb_ln_g=sd[e + "LayerNorm.weight"],
        emb_ln_b=sd[e + "LayerNorm.bias"],
        layers=layers,
        pool_w=sd["bert.pooler.dense.weight"].T.contiguous(),
        pool_b=sd["bert.pooler.dense.bias"],
        cls_w=sd["classifier.weight"].T.contiguous(),
        cls_b=sd["classifier.bias"],
    )


def _vocab() -> dict[str, int]:
    words = _checkpoint_file("vocab.txt").read_text(encoding="utf-8").splitlines()
    return {w: i for i, w in enumerate(words)}


def _basic_tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join((c for c in text if unicodedata.category(c) != "Mn"))
    tokens, word = ([], "")
    for c in text:
        if c.isspace():
            if word:
                tokens.append(word)
            word = ""
        elif (
            unicodedata.category(c).startswith("P")
            or 33 <= ord(c) <= 47
            or 58 <= ord(c) <= 64
            or (91 <= ord(c) <= 96)
            or (123 <= ord(c) <= 126)
        ):
            if word:
                tokens.append(word)
            tokens.append(c)
            word = ""
        else:
            word += c
    if word:
        tokens.append(word)
    return tokens


def tokenize(text: str, length: int = 128) -> tuple[torch.Tensor, int]:
    """WordPiece ids of ``[CLS] text [SEP]`` padded to ``length``, and the number of valid tokens (bert-base-uncased rules)."""
    vocab = _vocab()
    ids = [vocab["[CLS]"]]
    for word in _basic_tokens(text):
        start, pieces = (0, [])
        while start < len(word):
            end = len(word)
            while end > start:
                piece = word[start:end] if start == 0 else "##" + word[start:end]
                if piece in vocab:
                    pieces.append(vocab[piece])
                    break
                end -= 1
            if end == start:
                pieces = [vocab["[UNK]"]]
                break
            start = end
        ids.extend(pieces)
    ids = ids[: length - 1] + [vocab["[SEP]"]]
    valid = len(ids)
    return (torch.tensor(ids + [0] * (length - valid)), valid)


class ValidationItem(TypedDict):
    text: str
    label: int


def sst2_validation(count: int | None = None) -> list[ValidationItem]:
    if not SST2_VALIDATION.exists():
        from datasets import Dataset, load_dataset

        loaded = load_dataset(
            "nyu-mll/glue",
            "sst2",
            split="validation",
            revision="bcdcba79",
            cache_dir=str(CACHE / "datasets"),
        )
        data = cast(Dataset, loaded)
        with SST2_VALIDATION.open("w", encoding="utf-8") as stream:
            for row in data:
                stream.write(
                    json.dumps({"text": row["sentence"], "label": row["label"]}) + "\n"
                )
    lines = SST2_VALIDATION.read_text().splitlines()
    return [json.loads(line) for line in lines[:count]]


def synthetic_ids(length: int = 128, seed: int = 0) -> torch.Tensor:
    """``[CLS]`` + uniformly drawn word-piece ids + ``[SEP]``: a 128-token performance input without padding."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(1996, 30522, (length,), generator=g)
    ids[0], ids[-1] = (101, 102)
    return ids


def layer_norm(x: torch.Tensor, g: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    return (x - mu) / torch.sqrt(var + LN_EPS) * g + b


def embed(w: Weights, ids: torch.Tensor) -> torch.Tensor:
    """Client-side embedding: word + position + segment-0 embeddings followed by LayerNorm, ``[T, 768]``."""
    t = ids.numel()
    x = w.word[ids] + w.position[:t] + w.token_type[0]
    return layer_norm(x, w.emb_ln_g, w.emb_ln_b)


def gelu(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * x * (1 + torch.erf(x / math.sqrt(2)))


def exact_forward(
    w: Weights,
    x: torch.Tensor,
    valid: int,
    observe: Callable[[int, str, torch.Tensor], None] | None = None,
) -> torch.Tensor:
    """Original BERT encoder, pooler and classifier on embedded ``x`` with the first ``valid`` keys attended; returns logits."""
    t = x.shape[0]
    key_mask = torch.zeros(t, dtype=torch.float64)
    key_mask[valid:] = -1000000000.0
    for i, layer in enumerate(w.layers):
        q = (x @ layer.wq + layer.bq).view(t, HEADS, HEAD_DIM).transpose(0, 1)
        k = (x @ layer.wk + layer.bk).view(t, HEADS, HEAD_DIM).transpose(0, 1)
        v = (x @ layer.wv + layer.bv).view(t, HEADS, HEAD_DIM).transpose(0, 1)
        s = q @ k.transpose(1, 2) / math.sqrt(HEAD_DIM) + key_mask
        p = torch.softmax(s, -1)
        a = (p @ v).transpose(0, 1).reshape(t, HIDDEN)
        h = x + a @ layer.wo + layer.bo
        if observe:
            observe(i, "scores", s[..., :valid][:, :valid])
            observe(i, "ln1_in", h[:valid])
        x1 = layer_norm(h, layer.ln1_g, layer.ln1_b)
        if observe:
            observe(i, "ln1_out", x1[:valid])
        u = x1 @ layer.w1 + layer.b1
        h2 = x1 + gelu(u) @ layer.w2 + layer.b2
        if observe:
            observe(i, "gelu_in", u[:valid])
            observe(i, "ln2_in", h2[:valid])
        x = layer_norm(h2, layer.ln2_g, layer.ln2_b)
        if observe:
            observe(i, "ln2_out", x[:valid])
    pooled = x[0] @ w.pool_w + w.pool_b
    if observe:
        observe(LAYERS, "tanh_in", pooled)
    return torch.tanh(pooled) @ w.cls_w + w.cls_b
