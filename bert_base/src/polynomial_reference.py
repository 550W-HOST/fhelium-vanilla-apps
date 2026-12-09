"""Cleartext evaluation of the encrypted circuit's approximations: the polynomials, Newton steps, tournament and masks of :mod:`bert_base.model` applied to float64 matrices.

The difference between this reference and :func:`bert_base.reference.exact_forward` is the approximation error; the difference between the encrypted logits and this reference is the CKKS error.
"""

from __future__ import annotations

import torch

from . import model as M
from . import reference as R


def _chebval(coefficients: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    c0, c1 = coefficients[-2], coefficients[-1]
    twice = 2 * x
    for index in range(len(coefficients) - 3, -1, -1):
        c0, c1 = coefficients[index] - c1, c0 + c1 * twice
    return c0 + c1 * x


def _p(polynomial: M.P.Polynomial, x: torch.Tensor) -> torch.Tensor:
    coefficients = torch.tensor(
        [c.real for c in polynomial.coefficients], dtype=torch.float64, device=x.device
    )
    return _chebval(coefficients, x)


def _isqrt(
    layer: M.Layer,
    polynomial: M.P.Polynomial,
    v: torch.Tensor,
    interval: tuple[float, float],
    steps: int,
) -> torch.Tensor:
    lo, hi = interval
    kappa = 2 / (hi - lo)
    y = _p(polynomial, kappa * (v - lo) - 1)
    for _ in range(steps):
        y = 1.5 * y - 0.5 * v * y**3
    return y


def _maximum(layer: M.Layer, s: torch.Tensor) -> torch.Tensor:
    """Tournament of :meth:`Layer.maximum` over relative keys r = 16a + i; ``s`` is [heads, tokens, 8, 16] in true units."""
    u = M.UNIT_S

    def combine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return 2 * ((a * u + b * u) / 4 + _p(layer.abs_polynomial, a * u - b * u)) / u

    values = [s[:, :, a] for a in range(s.shape[2])]
    while len(values) > 1:
        half = len(values) // 2
        values = [combine(a, b) for a, b in zip(values[:half], values[half:])]
    z = values[0]
    for shift in (8, 4, 2, 1):
        z = combine(z[..., :shift], z[..., shift : 2 * shift])
    return z[..., 0]


def polynomial_forward(model: M.BertBase, x: torch.Tensor, valid: int) -> torch.Tensor:
    """Logits of the approximated circuit on embedded ``x`` [tokens, 768] with the first ``valid`` tokens real."""
    x = x.to(device=model.ctx.device, dtype=torch.float64)
    t = M.TOKENS

    def n(a: torch.Tensor) -> torch.Tensor:
        return a.to(device=x.device, dtype=torch.float64)

    pad = torch.arange(t, device=x.device) >= valid
    relative = (
        torch.arange(t, device=x.device)[:, None]
        + torch.arange(t, device=x.device)[None, :]
    ) % t  # key index of (token, r)
    for layer, w in zip(model.layers, model.weights.layers):
        q = (x @ n(w.wq) + n(w.bq)).reshape(t, R.HEADS, R.HEAD_DIM).permute(1, 0, 2) / 8
        k = (x @ n(w.wk) + n(w.bk)).reshape(t, R.HEADS, R.HEAD_DIM).permute(1, 0, 2)
        v = (x @ n(w.wv) + n(w.bv)).reshape(t, R.HEADS, R.HEAD_DIM).permute(1, 0, 2)
        v[:, pad] = 0.0
        s = q @ k.transpose(-1, -2) - M.PAD_OFFSET * pad[None, None, :]
        sr = torch.gather(s, 2, relative.expand_as(s))
        c = _maximum(layer, sr.reshape(R.HEADS, t, t // M.HEAD_LANES, M.HEAD_LANES))
        e = _p(layer.exp_polynomial, (s - c[:, :, None]) * M.UNIT_S) ** 32
        e = e * ~pad[None, None, :]
        d = e.sum(-1)
        lo, hi = layer.d_range
        y = _p(layer.inv_polynomial, 2 * (d - lo) / (hi - lo) - 1)
        y = 2 * y - d * y**2
        o = ((e @ v) * y[:, :, None]).permute(1, 0, 2).reshape(t, R.HIDDEN)
        h = x + o @ n(w.wo) + n(w.bo)
        c1 = h - h.mean(1, keepdim=True)
        inv1 = _isqrt(layer, layer.isqrt1, (c1**2).mean(1), layer.v1, 1)[:, None]
        g = (c1 * inv1 * n(w.ln1_g)) @ n(w.w1) + n(w.ln1_b) @ n(w.w1) + n(w.b1)
        a = torch.empty_like(g)
        for lanes, coefficients in zip(layer.hidden, layer.gelu_coefficients):
            a[:, lanes] = _chebval(coefficients, g[:, lanes] / layer.gelu_radius[lanes])
        y1 = c1 * inv1 * n(w.ln1_g) + n(w.ln1_b)
        h2 = y1 + a @ n(w.w2) + n(w.b2)
        c2 = h2 - h2.mean(1, keepdim=True)
        inv2 = _isqrt(layer, layer.isqrt2, (c2**2).mean(1), layer.v2, 2)[:, None]
        x = c2 * inv2 * n(w.ln2_g) + n(w.ln2_b)
    w = model.weights
    pooled = x[0] @ n(w.pool_w) + n(w.pool_b)
    return (
        _p(model.tanh_polynomial, pooled / model.tanh_radius) @ n(w.cls_w) + n(w.cls_b)
    ).cpu()
