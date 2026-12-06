"""Tiny numpy MLP policy nets (11 -> 16 -> 2 by default), trained on a CPU in about a second.

A net is a list of layers. Each layer is a dict with "W" (out x in), "b" (out,)
and "act" ("relu", "linear" or "softmax" for the last one). The output is the
softmax over the two Kuhn actions; both actions are always legal in Kuhn poker.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import kuhn


@dataclass(eq=False)
class PolicyNet:
    layers: list[dict]
    name: str = ""
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------ forward
    def logits(self, x: np.ndarray) -> np.ndarray:
        h = np.atleast_2d(np.asarray(x, dtype=np.float64))
        for layer in self.layers:
            h = h @ np.asarray(layer["W"]).T + np.asarray(layer["b"])
            if layer["act"] == "relu":
                h = np.maximum(h, 0.0)
        return h

    def probs(self, x: np.ndarray) -> np.ndarray:
        z = self.logits(x)
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def table(self) -> dict[str, float]:
        p = self.probs(kuhn.info_tensors())[:, 1]
        return {k: float(v) for k, v in zip(kuhn.INFO_KEYS, p)}

    def num_params(self) -> int:
        return int(sum(np.size(l["W"]) + np.size(l["b"]) for l in self.layers))

    def arch(self) -> str:
        dims = [np.shape(self.layers[0]["W"])[1]] + [np.shape(l["W"])[0] for l in self.layers]
        acts = [l["act"] for l in self.layers]
        return " -> ".join(str(d) for d in dims) + f"  (activations: {', '.join(acts)}, then softmax)"

    # ------------------------------------------------------------ io
    def to_json(self) -> dict:
        return {
            "name": self.name,
            "meta": self.meta,
            "layers": [
                {"W": np.asarray(l["W"]).tolist(), "b": np.asarray(l["b"]).tolist(), "act": l["act"]}
                for l in self.layers
            ],
        }

    @classmethod
    def from_json(cls, d: dict) -> "PolicyNet":
        layers = [{"W": np.array(l["W"]), "b": np.array(l["b"]), "act": l["act"]} for l in d["layers"]]
        return cls(layers=layers, name=d.get("name", ""), meta=d.get("meta", {}))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_json()))

    @classmethod
    def load(cls, path: str | Path) -> "PolicyNet":
        return cls.from_json(json.loads(Path(path).read_text()))

    def copy(self) -> "PolicyNet":
        return PolicyNet.from_json(json.loads(json.dumps(self.to_json())))


def init_net(rng: np.random.Generator, in_dim: int = 11, hidden: int = 16, out_dim: int = 2) -> PolicyNet:
    return PolicyNet(layers=[
        {"W": rng.normal(0, np.sqrt(2.0 / in_dim), (hidden, in_dim)), "b": np.zeros(hidden), "act": "relu"},
        {"W": rng.normal(0, np.sqrt(1.0 / hidden), (out_dim, hidden)), "b": np.zeros(out_dim), "act": "linear"},
    ])


def distill(target: dict[str, float], seed: int = 0, hidden: int = 16, steps: int = 4000,
            lr: float = 0.02, l2: float = 1e-4, eps: float = 0.005) -> PolicyNet:
    """Fit a 2-layer MLP to a policy table by full-batch Adam on cross-entropy.

    Targets are clipped to [eps, 1 - eps] so pure actions are reachable with finite logits.
    """
    rng = np.random.default_rng(seed)
    net = init_net(rng, hidden=hidden)
    X = kuhn.info_tensors()
    p1 = np.clip(np.array([target[k] for k in kuhn.INFO_KEYS]), eps, 1 - eps)
    Y = np.stack([1 - p1, p1], axis=1)
    params = [net.layers[0]["W"], net.layers[0]["b"], net.layers[1]["W"], net.layers[1]["b"]]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    b1, b2 = 0.9, 0.999
    n = len(X)
    for t in range(1, steps + 1):
        W1, c1, W2, c2 = params
        pre = X @ W1.T + c1
        h = np.maximum(pre, 0)
        z = h @ W2.T + c2
        z = z - z.max(1, keepdims=True)
        P = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        dz = (P - Y) / n
        gW2 = dz.T @ h + l2 * W2
        gc2 = dz.sum(0)
        dh = dz @ W2 * (pre > 0)
        gW1 = dh.T @ X + l2 * W1
        gc1 = dh.sum(0)
        for i, g in enumerate([gW1, gc1, gW2, gc2]):
            m[i] = b1 * m[i] + (1 - b1) * g
            v[i] = b2 * v[i] + (1 - b2) * g * g
            mh = m[i] / (1 - b1 ** t)
            vh = v[i] / (1 - b2 ** t)
            params[i] -= lr * mh / (np.sqrt(vh) + 1e-8)
    net.layers[0]["W"], net.layers[0]["b"], net.layers[1]["W"], net.layers[1]["b"] = params
    return net
