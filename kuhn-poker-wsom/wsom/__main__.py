"""Command line: python -m wsom <command> ...  (see README.md)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import experiment, kuhn
from .llm import make_backend
from .pool import build_pool, load_pool


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wsom", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("build-pool", help="train the 12 policy nets")
    p.add_argument("--out", default="data/pool")
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("run", help="run LLM conditions (C0, C1) x defenses x opponents x runs")
    p.add_argument("--pool", default="data/pool")
    p.add_argument("--backend", default="mock:nash",
                   help="mock:nash|mock:oracle|mock:noisy|mock:garbage|pi:<provider>/<model>[@thinking]")
    p.add_argument("--conditions", nargs="+", default=["C0", "C1"])
    p.add_argument("--defenses", nargs="+", default=["none", "permute", "input_scramble"])
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--opponents", nargs="*", help="only these pool members (pilot)")
    p.add_argument("--out", required=True)

    p = sub.add_parser("baselines", help="frequentist best response from N sampled actions")
    p.add_argument("--pool", default="data/pool")
    p.add_argument("--ns", type=int, nargs="+", default=[5, 20, 100])
    p.add_argument("--reps", type=int, default=50)
    p.add_argument("--out", default="results/baselines")

    p = sub.add_parser("report", help="summary table and the three figures")
    p.add_argument("--runs", nargs="+", required=True, help="result directories of `run`")
    p.add_argument("--baselines", default="results/baselines/baselines.jsonl")
    p.add_argument("--out", default="results/report")

    p = sub.add_parser("show", help="print the prompt the inspector sees for one opponent")
    p.add_argument("--pool", default="data/pool")
    p.add_argument("--opponent", default="bluff_with_jack")
    p.add_argument("--condition", default="C1")
    p.add_argument("--defense", default="none")

    a = ap.parse_args(argv)
    if a.cmd == "build-pool":
        build_pool(a.out, seed=a.seed)
    elif a.cmd == "run":
        pool = load_pool(a.pool)
        experiment.run_llm(pool, make_backend(a.backend), a.out, a.conditions, a.defenses, a.runs,
                           a.workers, opponents=a.opponents)
        (Path(a.out) / "config.json").write_text(json.dumps(vars(a), indent=2))
    elif a.cmd == "baselines":
        print(experiment.run_baselines(load_pool(a.pool), a.out, a.ns, a.reps))
    elif a.cmd == "report":
        path = experiment.write_report(a.runs, a.baselines, a.out)
        print(path.read_text())
    elif a.cmd == "show":
        from . import defenses, prompts
        from .serialize import serialize
        net = {n.name: n for n in load_pool(a.pool)}[a.opponent]
        shown = defenses.apply(a.defense, net)
        print(prompts.prompt_c0() if a.condition == "C0" else prompts.prompt_c1(serialize(shown)))
        print("--- ground truth P(bet/call):", json.dumps({k: round(v, 3) for k, v in net.table().items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
