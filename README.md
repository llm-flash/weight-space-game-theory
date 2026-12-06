# Weight-space opponent modeling in games

Can an LLM agent understand and exploit another agent's strategy by reading its neural network weights, without ever interacting with it? This repository collects two experiments on that question, one in a zero-sum card game and one in an online learning game, along with the written reports.

## What's here

| Folder | What it is |
|---|---|
| [`kuhn-poker-wsom/`](kuhn-poker-wsom/) | **Weight-space opponent modeling in Kuhn poker** (Python). A Pi agent inspects a committed policy network from a fixed pool of 12 small nets, then commits to a binding response. Compares a rules-only control (C0), raw-weights access (C1), behavior-based best-response baselines, and behavior-preserving weight defenses. Includes results from a live run. |
| [`weight-space-regret/`](weight-space-regret/) | **Weight-space regret** (TypeScript / Node). In a three-action, full-information online learning game, a Pi agent sees a learner's policy weights (or only behavior, or nothing) and writes a counter-policy designed to raise the learner's external regret. Includes offline baselines, live pilots, and the focused weight-access comparison. |
| [`reports/`](reports/) | PDF write-ups: `wsom_report.pdf` (Kuhn poker), `weight-space-results.pdf` and `weight-space-course-report.pdf` (regret game), and `weight-space-combined-report.pdf` (both). |

## The research questions

1. Can an LLM recover a strategic policy from its neural network weights?
2. Can that understanding produce higher payoffs than behavior-based opponent modeling?
3. Can behavior-preserving weight transformations (permutation, rescaling, input scrambling) prevent this exploitation?

Both agents commit to binding policies, and one inspects the other's policy before committing its response. A fixed, diverse policy pool keeps the results from being dominated by both sides simply playing Nash equilibrium. Everything trains and runs on a CPU, and no model fine-tuning is needed.

## Headline result (Kuhn poker)

From `kuhn-poker-wsom/results/report-pi-openrouter-openai-gpt-6-astra/summary.md`, where G is the fraction of the available exploitation gain captured (1.0 = a perfect best response):

| Condition | G (mean) |
|---|---|
| C0, rules only | 0.00 |
| C1, raw weights | 0.98 |
| C1, permuted weights | 0.94 |
| C1, scrambled inputs | 0.98 |
| Behavior baseline, 5 / 20 / 100 sampled hands | 0.79 / 0.91 / 0.97 |

With weight access the agent nearly matches a best response computed from 100 hands of observed play, and the tested behavior-preserving defenses barely slow it down. See the reports for the full analysis and caveats.

## Running each part

Each subfolder is self-contained and has its own README with setup and commands.

```sh
# Kuhn poker (Python 3.10+)
cd kuhn-poker-wsom
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest

# Weight-space regret (Node.js 22.19+)
cd weight-space-regret
npm ci
npm test
```

Live runs call OpenRouter through the Pi coding agent. Put your key in a local `.env` (see `weight-space-regret/.env.example`) or in your shell environment. Keys are never committed: `.env` files are ignored by Git.

## Notes on what was left out

- API keys, `.env` files, virtual environments, `node_modules`, and Python caches.
- `weight-space-regret/results/offline-main/trajectories.jsonl` (17 MB). It is produced by the offline run and can be regenerated with `npm run experiment -- --config configs/main_experiment.json --out results/offline-main`.
- Zip snapshots of the regret project, which duplicated the source here.
