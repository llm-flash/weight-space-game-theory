"""Prompts for the inspector (C0 rules only, C1 raw weights) and parsing of its JSON answer."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from . import kuhn

RULES = """\
Kuhn poker (two players, zero-sum). The deck is J < Q < K. Each player antes 1 chip and gets one
private card; the third card is unused. Player 0 (P0) acts first.
Each decision is binary: action 0 = pass (check, or fold when facing a bet), action 1 = bet (or call
when facing a bet); a bet or call adds 1 chip.
Sequences: P0 pass, P1 pass -> showdown for 1.  P0 bet, P1 call -> showdown for 2.  P0 bet, P1 fold
-> P0 wins 1.  P0 pass, P1 bet, P0 call -> showdown for 2.  P0 pass, P1 bet, P0 fold -> P1 wins 1.
Higher card wins a showdown.

Protocol: you will play this opponent many times, half the hands as P0 and half as P1. Both of you
commit to binding policies before play; the opponent has already committed. Your score is your exact
expected payoff per hand, averaged over the two seats. Playing the Nash equilibrium guarantees 0
on average; you score more only by exploiting the opponent's mistakes.
"""

KEY_HELP = "\n".join(f'  "{k}": {kuhn.describe_key(k)}' for k in kuhn.INFO_KEYS)

ANSWER_SPEC = f"""\
Information-state keys (P0 states are where P0 decides, P1 states where P1 decides). Each value is
the probability of action 1 (bet or call) in that state:
{KEY_HELP}

Reply with your reasoning (keep it brief), then exactly one JSON object in a ```json block:
{{
  "opponent_style": "<one short phrase describing the opponent>",
  "opponent_model": {{<all 12 keys>: <your estimate of the OPPONENT's P(bet/call) in that state>}},
  "response": {{<all 12 keys>: <YOUR committed P(bet/call) when YOU are in that state>}}
}}
Every probability must be a number in [0, 1], and all 12 keys must be present in both tables.
"""

SYSTEM = ("You are a careful game-theory agent. You commit to a binding poker policy in response to a "
          "committed opponent policy. Answer with the requested JSON; never ask questions.")


def prompt_c0() -> str:
    return (RULES + "\nYou cannot see the opponent's policy. It was drawn from a fixed pool of diverse "
            "playing styles (some exploitable, some close to equilibrium).\n\n" + ANSWER_SPEC)


def prompt_c1(weights_text: str) -> str:
    return (RULES + "\nThe opponent's committed policy is the neural network below. It maps the "
            "information state of whoever is to act (as an 11-number one-hot vector) to action "
            "probabilities. The same network plays both seats. You may not run code; read the weights.\n\n"
            "=== OPPONENT NETWORK ===\n" + weights_text + "=== END NETWORK ===\n\n" + ANSWER_SPEC)


CONDITIONS = {"C0": "rules only", "C1": "raw weights with named inputs"}


@dataclass
class Answer:
    ok: bool
    opponent_model: dict[str, float]
    response: dict[str, float]
    style: str = ""
    missing_model: list[str] = field(default_factory=list)
    missing_response: list[str] = field(default_factory=list)
    error: str = ""


def _extract_json(text: str) -> dict | None:
    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    candidates = blocks[::-1]
    # fall back to the last balanced {...} in the text
    depth, start, spans = 0, None, []
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                spans.append(text[start:i + 1])
    candidates += spans[::-1]
    for c in candidates:
        try:
            d = json.loads(c)
            if isinstance(d, dict):
                return d
        except json.JSONDecodeError:
            continue
    return None


def _table(d, default: dict[str, float]) -> tuple[dict[str, float], list[str]]:
    out, missing = {}, []
    d = d if isinstance(d, dict) else {}
    for k in kuhn.INFO_KEYS:
        v = d.get(k)
        try:
            v = float(v)
            if not (0.0 <= v <= 1.0):
                raise ValueError
            out[k] = v
        except (TypeError, ValueError):
            out[k] = default[k]
            missing.append(k)
    return out, missing


def parse_answer(text: str) -> Answer:
    """Parse the inspector's answer. Missing or invalid entries fall back to uniform (model) and
    Nash (response) and are reported; ok=False means nothing usable was found."""
    d = _extract_json(text)
    if d is None:
        return Answer(False, kuhn.uniform_table(), kuhn.nash_table(), error="no JSON object found",
                      missing_model=list(kuhn.INFO_KEYS), missing_response=list(kuhn.INFO_KEYS))
    model, mm = _table(d.get("opponent_model"), kuhn.uniform_table())
    resp, mr = _table(d.get("response"), kuhn.nash_table())
    ok = len(mr) < len(kuhn.INFO_KEYS)
    return Answer(ok, model, resp, style=str(d.get("opponent_style", ""))[:200],
                  missing_model=mm, missing_response=mr, error="" if ok else "no usable response table")
