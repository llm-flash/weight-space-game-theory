"""The two agents of the protocol.

CommitterAgent (player B) commits to a binding neural policy from the pool. In controlled
experiments the runner assigns it (mode "fixed"); "random" draws uniformly; "llm" lets a Pi
agent pick from the pool menu, for demos of the full two-agent protocol.

InspectorAgent (player A) sees B's committed policy (weights in C1, nothing in C0), then
commits a response policy table, which is wrapped as a binding policy and scored exactly.
"""
from __future__ import annotations

import re

import numpy as np

from . import prompts
from .llm import Backend
from .nets import PolicyNet
from .pool import STYLE_HINTS


class CommitterAgent:
    def __init__(self, pool: list[PolicyNet], mode: str = "fixed", backend: Backend | None = None,
                 seed: int = 0):
        self.pool, self.mode, self.backend = pool, mode, backend
        self.rng = np.random.default_rng(seed)

    def commit(self, index: int | None = None) -> PolicyNet:
        if self.mode == "fixed":
            return self.pool[index]
        if self.mode == "random":
            return self.pool[int(self.rng.integers(len(self.pool)))]
        if self.mode == "llm":
            menu = "\n".join(f"{i}: {n.name} ({STYLE_HINTS.get(n.name, n.meta.get('family', ''))})"
                             for i, n in enumerate(self.pool))
            user = (prompts.RULES + "\nYou are the committer. Your opponent will read your network's "
                    "weights before responding. Choose ONE policy from this menu and reply with only "
                    "its number.\n" + menu)
            text = self.backend.complete(prompts.SYSTEM, user).text
            m = re.search(r"\d+", text)
            i = int(m.group()) if m else 0
            return self.pool[i % len(self.pool)]
        raise ValueError(self.mode)


class InspectorAgent:
    def __init__(self, backend: Backend, retries: int = 1):
        self.backend, self.retries = backend, retries

    def respond(self, condition: str, weights_text: str | None = None):
        user = prompts.prompt_c0() if condition == "C0" else prompts.prompt_c1(weights_text)
        attempts = []
        for _ in range(self.retries + 1):
            res = self.backend.complete(prompts.SYSTEM, user)
            ans = prompts.parse_answer(res.text)
            attempts.append({"text": res.text, "meta": res.meta, "ok": ans.ok, "error": ans.error})
            if ans.ok and not ans.missing_response:
                break
        return ans, attempts, user
