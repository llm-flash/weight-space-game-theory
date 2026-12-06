"""The fixed, diverse opponent pool: 6 scripted styles, 4 CFR snapshots (2, 5, 10, 30 iterations),
2 near-Nash controls.

Each target table is distilled into its own net (different seed per policy). The
ground truth used everywhere downstream is the *net's* output table, not the target.
"""
from __future__ import annotations

import json
from pathlib import Path

from open_spiel.python.algorithms import cfr

from . import kuhn
from .nets import PolicyNet, distill


def _table(root, pb, p, b) -> dict[str, float]:
    """Build a table from per-card (J, Q, K) probabilities at the four decision points."""
    t = {}
    for i, c in enumerate(kuhn.CARDS):
        t[f"P0:{c}:"] = root[i]
        t[f"P0:{c}:pb"] = pb[i]
        t[f"P1:{c}:p"] = p[i]
        t[f"P1:{c}:b"] = b[i]
    return t


#                 P0 open bet       P0 call after pb   P1 bet after p     P1 call after b
SCRIPTED = {
    "always_bet":      _table((1, 1, 1),        (1, 1, 1),        (1, 1, 1),        (1, 1, 1)),
    "never_bluff":     _table((0, 0, 1),        (0, 0.5, 1),      (0, 0, 1),        (0, 0.5, 1)),
    "bluff_with_jack": _table((1, 0, 1),        (0, 0.3, 1),      (1, 0, 1),        (0, 0.3, 1)),
    "call_station":    _table((0, 0, 0.2),      (1, 1, 1),        (0, 0, 0.2),      (1, 1, 1)),
    "tight_passive":   _table((0, 0, 0.3),      (0, 0, 1),        (0, 0, 0.3),      (0, 0, 1)),
    "aggressive":      _table((0.7, 0.5, 1),    (0, 0.2, 1),      (0.8, 0.5, 1),    (0, 0.2, 1)),
}
# Early CFR average policies (2..30 iterations) give a graded ladder from clearly
# exploitable to nearly Nash; later snapshots are indistinguishable from the Nash controls.
CFR_ITERS = (2, 5, 10, 30)
STYLE_HINTS = {
    "always_bet": "always bets and always calls",
    "never_bluff": "bets/calls only with strong cards, never bluffs",
    "bluff_with_jack": "bets J and K, checks Q (bluffs with the worst card)",
    "call_station": "rarely bets but calls almost everything",
    "tight_passive": "rarely bets, only calls with K",
    "aggressive": "bets often, including bluffs, but folds J/Q to bets",
}


def cfr_snapshots(iters=CFR_ITERS) -> dict[str, dict[str, float]]:
    solver = cfr.CFRSolver(kuhn.game())
    out = {}
    done = 0
    for n in sorted(iters):
        while done < n:
            solver.evaluate_and_update_policy()
            done += 1
        out[f"cfr_{n}"] = kuhn.from_tabular(solver.average_policy())
    return out


def target_tables() -> dict[str, dict[str, float]]:
    targets = dict(SCRIPTED)
    targets.update(cfr_snapshots())
    targets["nash_alpha0"] = kuhn.nash_table(0.0)
    targets["nash_alpha_third"] = kuhn.nash_table(1.0 / 3.0)
    return targets


def build_pool(out_dir: str | Path, seed: int = 0, hidden: int = 16, verbose: bool = True) -> list[PolicyNet]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    nets = []
    manifest = []
    for i, (name, target) in enumerate(target_tables().items()):
        net = distill(target, seed=seed * 1000 + i, hidden=hidden)
        net.name = name
        table = net.table()
        net.meta = {
            "family": "scripted" if name in SCRIPTED else ("cfr" if name.startswith("cfr") else "nash"),
            "target": target,
            "table": table,
            "distill_tv": kuhn.tv_distance(table, target),
            "exploitability": kuhn.exploitability(table),
            "params": net.num_params(),
        }
        net.save(out / f"{name}.json")
        nets.append(net)
        manifest.append({k: net.meta[k] for k in ("family", "distill_tv", "exploitability", "params")} | {"name": name})
        if verbose:
            print(f"{name:18s} params={net.num_params()} distill_TV={net.meta['distill_tv']:.4f} "
                  f"exploitability={net.meta['exploitability']:.4f}")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return nets


def load_pool(pool_dir: str | Path) -> list[PolicyNet]:
    pool_dir = Path(pool_dir)
    manifest = json.loads((pool_dir / "manifest.json").read_text())
    return [PolicyNet.load(pool_dir / f"{m['name']}.json") for m in manifest]
