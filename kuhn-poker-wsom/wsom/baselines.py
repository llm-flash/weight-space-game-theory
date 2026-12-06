"""Non-LLM baselines: Nash floor, exact best-response ceiling, frequentist BR from N samples."""
from __future__ import annotations

import numpy as np

from . import kuhn


def sample_table(truth: dict[str, float], n: int, rng: np.random.Generator) -> dict[str, float]:
    """Frequentist estimate from n sampled actions at every info state (the behavior budget)."""
    return {k: float(rng.binomial(n, truth[k]) / n) for k in kuhn.INFO_KEYS}


def frequentist_br(truth: dict[str, float], n: int, rng: np.random.Generator) -> tuple[dict, dict]:
    est = sample_table(truth, n, rng)
    resp, _ = kuhn.best_response(est)
    return est, resp
