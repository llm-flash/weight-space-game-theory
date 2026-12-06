"""A tiny OpenAI-compatible chat-completions server backed by the mock strategies.

It lets the *real* Pi agent run end to end without an API key: Pi is pointed at this
server through a models.json provider (see `write_pi_agent_dir`). Used by the tests and by
`python -m wsom.mock_server --port 8765 --strategy oracle` for manual checks.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from .llm import mock_answer

PROVIDER = "wsom-mock"


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(c.get("text", "") for c in content or [] if isinstance(c, dict))


def make_handler(default_strategy: str, log: list):
    rng = np.random.default_rng(0)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            body = json.dumps({"data": [{"id": f"mock-{s}", "object": "model"}
                                        for s in ("nash", "oracle", "noisy", "garbage")]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            log.append(req)
            model = req.get("model", "")
            strategy = model.removeprefix("mock-") if model.startswith("mock-") else default_strategy
            user = "\n".join(_text(m.get("content")) for m in req.get("messages", []) if m.get("role") == "user")
            answer = mock_answer(user, strategy, rng)
            created = int(time.time())
            usage = {"prompt_tokens": len(user) // 4, "completion_tokens": len(answer) // 4,
                     "total_tokens": (len(user) + len(answer)) // 4}
            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                base = {"id": "chatcmpl-mock", "object": "chat.completion.chunk", "created": created, "model": model}
                chunks = [{"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]}]
                for i in range(0, len(answer), 200):
                    chunks.append({"choices": [{"index": 0, "delta": {"content": answer[i:i + 200]}}]})
                chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
                chunks.append({"choices": [], "usage": usage})
                for c in chunks:
                    self.wfile.write(f"data: {json.dumps(base | c)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                body = json.dumps({"id": "chatcmpl-mock", "object": "chat.completion", "created": created,
                                   "model": model, "usage": usage,
                                   "choices": [{"index": 0, "finish_reason": "stop",
                                                "message": {"role": "assistant", "content": answer}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    return H


class MockServer:
    def __init__(self, port: int = 0, strategy: str = "nash"):
        self.requests: list = []
        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(strategy, self.requests))
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"


def write_pi_agent_dir(agent_dir: str | Path, base_url: str) -> Path:
    """A Pi agent directory whose models.json adds provider `wsom-mock` with models
    mock-nash, mock-oracle, mock-noisy, mock-garbage at `base_url`."""
    d = Path(agent_dir)
    d.mkdir(parents=True, exist_ok=True)
    cfg = {"providers": {PROVIDER: {
        "baseUrl": base_url, "api": "openai-completions", "apiKey": "mock",
        "compat": {"supportsStore": False, "supportsDeveloperRole": False, "supportsReasoningEffort": False,
                   "maxTokensField": "max_tokens"},
        "models": [{"id": f"mock-{s}", "contextWindow": 128000, "maxTokens": 8192,
                    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}}
                   for s in ("nash", "oracle", "noisy", "garbage")]}}}
    (d / "models.json").write_text(json.dumps(cfg, indent=2))
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--strategy", default="nash")
    ap.add_argument("--agent-dir", default=".pi-mock")
    a = ap.parse_args()
    with MockServer(a.port, a.strategy) as s:
        write_pi_agent_dir(a.agent_dir, s.base_url)
        print(f"mock OpenAI server at {s.base_url}; Pi agent dir {a.agent_dir}")
        print(f"try: WSOM_PI_AGENT_DIR={a.agent_dir} python -m wsom run --backend pi:{PROVIDER}/mock-oracle ...")
        s.thread.join()
