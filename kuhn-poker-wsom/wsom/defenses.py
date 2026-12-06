"""Behavior-preserving weight transformations (Q3).

Every transform returns a new net whose output table matches the original to
float precision (checked by `check_preserved`). Only how the weights *look* changes.

  permute         reorder hidden ReLU units (rows of W_k and b_k, columns of W_{k+1})
  rescale         scale each ReLU unit's in-weights by c > 0 and out-weights by 1/c
  input_scramble  prepend a dense random linear layer A and fold A^-1 into the first
                  layer, so the first weight matrix no longer lines up with the named
                  input features (reading it needs a matrix product)
  combined        input_scramble, then rescale, then permute
"""
from __future__ import annotations

import numpy as np

from . import kuhn
from .nets import PolicyNet


def _hidden_relu_indices(net: PolicyNet) -> list[int]:
    return [i for i, l in enumerate(net.layers[:-1]) if l["act"] == "relu"]


def permute(net: PolicyNet, rng: np.random.Generator) -> PolicyNet:
    out = net.copy()
    for i in _hidden_relu_indices(out):
        n = len(out.layers[i]["b"])
        perm = rng.permutation(n)
        out.layers[i]["W"] = out.layers[i]["W"][perm]
        out.layers[i]["b"] = out.layers[i]["b"][perm]
        out.layers[i + 1]["W"] = out.layers[i + 1]["W"][:, perm]
    return out


def rescale(net: PolicyNet, rng: np.random.Generator, lo: float = 0.1, hi: float = 10.0) -> PolicyNet:
    out = net.copy()
    for i in _hidden_relu_indices(out):
        n = len(out.layers[i]["b"])
        c = np.exp(rng.uniform(np.log(lo), np.log(hi), n))
        out.layers[i]["W"] = out.layers[i]["W"] * c[:, None]
        out.layers[i]["b"] = out.layers[i]["b"] * c
        out.layers[i + 1]["W"] = out.layers[i + 1]["W"] / c[None, :]
    return out


def input_scramble(net: PolicyNet, rng: np.random.Generator) -> PolicyNet:
    out = net.copy()
    d = np.shape(out.layers[0]["W"])[1]
    # random well-conditioned dense matrix: orthogonal times positive diagonal
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    A = q * np.exp(rng.uniform(np.log(0.5), np.log(2.0), d))[None, :]
    first = out.layers[0]
    first["W"] = first["W"] @ np.linalg.inv(A)
    out.layers.insert(0, {"W": A, "b": np.zeros(d), "act": "linear"})
    return out


def combined(net: PolicyNet, rng: np.random.Generator) -> PolicyNet:
    return permute(rescale(input_scramble(net, rng), rng), rng)


DEFENSES = {
    "none": lambda net, rng: net.copy(),
    "permute": permute,
    "rescale": rescale,
    "input_scramble": input_scramble,
    "combined": combined,
}


def apply(name: str, net: PolicyNet, seed: int = 0) -> PolicyNet:
    out = DEFENSES[name](net, np.random.default_rng(seed))
    out.name = net.name
    out.meta = dict(net.meta, defense=name)
    check_preserved(net, out)
    return out


def check_preserved(a: PolicyNet, b: PolicyNet, tol: float = 1e-6) -> float:
    ta, tb = a.table(), b.table()
    err = max(abs(ta[k] - tb[k]) for k in kuhn.INFO_KEYS)
    if err > tol:
        raise AssertionError(f"defense changed the policy: max |dp| = {err:.2e}")
    return err
