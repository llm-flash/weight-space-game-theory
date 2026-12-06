"""LLM backends. Every backend has `complete(system, user) -> LLMResult`.

  MockBackend  deterministic stand-ins, no network:
                 nash    answers the Nash equilibrium and a uniform opponent model
                 oracle  parses the weights out of the prompt, runs them, best-responds
                         (a harness check: G should be ~1 in C1, with or without defenses)
                 noisy   oracle with a noisy opponent model (a stand-in for imperfect reading)
                 garbage returns no JSON (exercises retry and fallback)
  PiBackend    the Pi coding agent (badlogic/pi-mono, npm @earendil-works/pi-coding-agent)
               run as a subprocess in JSON mode with tools disabled. Provider and model are
               chosen with a Pi model pattern such as "anthropic/claude-opus-5-5" or
               "openai/gpt-5"; the API key comes from the usual env var
               (ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY, ...).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import kuhn
from .serialize import parse_weights


@dataclass
class LLMResult:
    text: str
    meta: dict = field(default_factory=dict)


class Backend:
    name = "backend"

    def complete(self, system: str, user: str) -> LLMResult:  # pragma: no cover
        raise NotImplementedError


# ------------------------------------------------------------------ mock
def mock_answer(user: str, strategy: str, rng: np.random.Generator) -> str:
    if strategy == "garbage":
        return "I am not sure what to do here."
    net = parse_weights(user) if strategy in ("oracle", "noisy") else None
    if net is None:
        model, resp, style = kuhn.uniform_table(), kuhn.nash_table(), "unknown"
    else:
        model = net.table()
        if strategy == "noisy":
            model = {k: float(np.clip(v + rng.normal(0, 0.25), 0, 1)) for k, v in model.items()}
        resp, _ = kuhn.best_response(model)
        style = "read from weights"
    ans = {"opponent_style": style, "opponent_model": model, "response": resp}
    return f"Mock reasoning ({strategy}).\n```json\n{json.dumps(ans, indent=1)}\n```\n"


class MockBackend(Backend):
    def __init__(self, strategy: str = "nash", seed: int = 0):
        assert strategy in ("nash", "oracle", "noisy", "garbage"), strategy
        self.strategy = strategy
        self.rng = np.random.default_rng(seed)
        self.name = f"mock-{strategy}"

    def complete(self, system: str, user: str) -> LLMResult:
        return LLMResult(mock_answer(user, self.strategy, self.rng), {"backend": self.name})


# ------------------------------------------------------------------ pi
class PiError(RuntimeError):
    pass


class PiBackend(Backend):
    """Runs one fresh, tool-less Pi agent per call:

    pi --mode json --no-session --no-tools --no-context-files --no-extensions --no-skills
       --no-prompt-templates --no-themes --model <pattern> [--thinking L] --system-prompt <file>
       "<instruction>"   (the task prompt is piped on stdin, which Pi prepends to the prompt)
    """

    def __init__(self, model: str, thinking: str | None = None, pi_bin: str | None = None,
                 agent_dir: str | None = None, timeout: float = 900, api_key: str | None = None,
                 extra_args: list[str] | None = None, retries: int = 2):
        self.model = model
        self.thinking = thinking
        self.pi_bin = pi_bin or os.environ.get("WSOM_PI_BIN") or shutil.which("pi") or "pi"
        self.agent_dir = agent_dir or os.environ.get("WSOM_PI_AGENT_DIR")
        self.timeout = timeout
        self.api_key = api_key
        self.extra_args = extra_args or []
        self.retries = retries
        self.name = f"pi:{model}" + (f":{thinking}" if thinking else "")

    def command(self, system_file: str) -> list[str]:
        cmd = [self.pi_bin, "--mode", "json", "--no-session", "--no-tools", "--no-context-files",
               "--no-extensions", "--no-skills", "--no-prompt-templates", "--no-themes",
               "--model", self.model, "--system-prompt", system_file]
        if self.thinking:
            cmd += ["--thinking", self.thinking]
        if self.api_key:
            cmd += ["--api-key", self.api_key]
        return cmd + self.extra_args + ["Answer the task above."]

    def complete(self, system: str, user: str) -> LLMResult:
        last_err = None
        for attempt in range(self.retries + 1):
            try:
                return self._run(system, user)
            except (PiError, subprocess.TimeoutExpired) as e:
                last_err = e
                time.sleep(2 * (attempt + 1))
        raise PiError(f"pi failed after {self.retries + 1} attempts: {last_err}")

    def _run(self, system: str, user: str) -> LLMResult:
        env = dict(os.environ, PI_OFFLINE="1")
        if self.agent_dir:
            env["PI_CODING_AGENT_DIR"] = self.agent_dir
        with tempfile.TemporaryDirectory(prefix="wsom-pi-") as tmp:
            sys_file = Path(tmp) / "system.md"
            sys_file.write_text(system)
            t0 = time.time()
            proc = subprocess.run(self.command(str(sys_file)), input=user, capture_output=True,
                                  text=True, timeout=self.timeout, cwd=tmp, env=env)
        final = None
        for line in proc.stdout.split("\n"):
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("type") == "message_end" and (ev.get("message") or {}).get("role") == "assistant":
                final = ev["message"]
        if final is None:
            raise PiError(f"no assistant message (exit {proc.returncode}): {proc.stderr[-2000:]}")
        if final.get("stopReason") in ("error", "aborted"):
            raise PiError(f"{final.get('stopReason')}: {final.get('errorMessage', '')} {proc.stderr[-500:]}")
        content = final.get("content", [])
        if isinstance(content, str):
            text = content
        else:
            text = "".join(c.get("text", "") for c in content if c.get("type") == "text")
        meta = {"backend": self.name, "seconds": round(time.time() - t0, 2),
                "usage": final.get("usage"), "stop_reason": final.get("stopReason"),
                "provider": final.get("provider"), "model": final.get("model")}
        return LLMResult(text, meta)


def make_backend(spec: str, seed: int = 0, **kw) -> Backend:
    """'mock:nash' | 'mock:oracle' | 'mock:noisy' | 'mock:garbage' | 'pi:<provider/model>[@thinking]'."""
    kind, _, rest = spec.partition(":")
    if kind == "mock":
        return MockBackend(rest or "nash", seed=seed)
    if kind == "pi":
        model, _, thinking = rest.partition("@")
        return PiBackend(model, thinking=thinking or None, **kw)
    raise ValueError(f"unknown backend spec {spec!r}")
