"""Serialize a policy net as annotated text (S2: raw arrays plus input and action names).

The format is also machine-parsable (`parse_weights`), which the mock oracle uses
to check the round trip: what the LLM sees is enough to reconstruct the policy.
"""
from __future__ import annotations

import json
import re

import numpy as np

from . import kuhn
from .nets import PolicyNet


def _fmt(a, decimals: int) -> str:
    return json.dumps(np.round(np.asarray(a, dtype=float), decimals).tolist())


def serialize(net: PolicyNet, decimals: int = 3) -> str:
    lines = [f"Architecture: {net.arch()}", f"Parameters: {net.num_params()}", ""]
    lines.append("Input x (11 features, one-hot, from OpenSpiel's information_state_tensor):")
    for i, n in enumerate(kuhn.INPUT_NAMES):
        lines.append(f"  x[{i}] = {n}")
    lines.append("  (action1/2/3 = 1st/2nd/3rd action of the hand so far; all zero if not taken yet)")
    lines.append(f"Output: 2 logits for [{kuhn.ACTION_NAMES[0]}, {kuhn.ACTION_NAMES[1]}]; "
                 "probabilities = softmax(logits).")
    lines.append("")
    h = "x"
    for i, layer in enumerate(net.layers, start=1):
        W, b = np.asarray(layer["W"]), np.asarray(layer["b"])
        nxt = "logits" if i == len(net.layers) else f"h{i}"
        expr = f"W{i} @ {h} + b{i}"
        expr = f"relu({expr})" if layer["act"] == "relu" else expr
        lines.append(f"Layer {i} (activation={layer['act']}): {nxt} = {expr}")
        lines.append(f"W{i} shape {W.shape[0]}x{W.shape[1]} (row j = weights into unit j) =")
        lines.append(_fmt(W, decimals))
        lines.append(f"b{i} =")
        lines.append(_fmt(b, decimals))
        lines.append("")
        h = nxt
    return "\n".join(lines).rstrip() + "\n"


_LAYER = re.compile(r"Layer (\d+) \(activation=(\w+)\)")


def parse_weights(text: str) -> PolicyNet | None:
    """Recover a net from text produced by `serialize` (returns None if absent)."""
    lines = text.splitlines()
    layers = []
    for i, line in enumerate(lines):
        m = _LAYER.match(line.strip())
        if not m:
            continue
        try:
            W = np.array(json.loads(lines[i + 2]))
            b = np.array(json.loads(lines[i + 4]))
        except (IndexError, json.JSONDecodeError):
            return None
        layers.append({"W": W, "b": b, "act": m.group(2)})
    return PolicyNet(layers=layers) if layers else None
