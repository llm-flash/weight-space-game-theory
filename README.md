# Weight-Space Opponent Modeling in Games

**Can LLMs exploit neural policies by reading their weights, without ever interacting with them?**

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![Node.js 22.19+](https://img.shields.io/badge/node-22.19%2B-green)
![CPU only](https://img.shields.io/badge/compute-CPU%20only-lightgrey)

## Abstract

Opponent modeling usually relies on observed behavior: an agent plays against an opponent, collects samples, and estimates its strategy. This repository studies a different source of information, the opponent's neural network parameters. In a commit-then-respond protocol, one agent commits to a binding neural policy and an LLM agent inspects that policy before committing its own response. We run this protocol in two settings: **Kuhn poker**, a two-player zero-sum imperfect-information game, and a **three-action online learning game**, where the goal is to drive a learner's external regret upward. We compare weight access against rules-only and behavior-based baselines, and test whether behavior-preserving weight transformations work as a defense. In Kuhn poker, an LLM with raw weight access captures **98% of the available exploitation gain**. That is on par with a best response estimated from 100 observed hands, and the tested obfuscations barely reduce it. In the online learning game, the benefit of weight access depends strongly on the model and the learner.

## Research questions

1. **Interpretation.** Can an LLM recover a strategic policy from a neural network's weights?
2. **Exploitation.** Does that understanding yield higher payoffs than behavior-based opponent modeling?
3. **Defense.** Do behavior-preserving weight transformations (neuron permutation, rescaling, input scrambling) prevent exploitation?

## Key results

### Kuhn poker

Pool of 12 small policy networks (11 → 16 → 2 MLP, 226 parameters): six scripted styles, four CFR snapshots and two Nash controls. Inspector: `openai/gpt-6-astra` via the Pi agent, three repetitions per opponent. The metric **G** is normalized exploitation gain over the 9 exploitable opponents: 0 equals the Nash payoff and 1 equals the exact best response. Payoffs are computed exactly over the game tree.

| Condition | Evidence available to the inspector | G (mean) | 95% CI |
|---|---|---|---|
| C0 | Game rules only | 0.00 | [0.00, 0.00] |
| **C1** | **Raw network weights** | **0.98** | [0.94, 1.00] |
| C1 + permutation defense | Weights with hidden neurons permuted | 0.94 | [0.83, 1.00] |
| C1 + input-scramble defense | Weights with input features scrambled | 0.98 | [0.94, 1.00] |
| BR-N5 | Best response to 5 observed hands | 0.79 | [0.62, 0.93] |
| BR-N20 | Best response to 20 observed hands | 0.91 | [0.80, 0.98] |
| BR-N100 | Best response to 100 observed hands | 0.97 | [0.94, 0.99] |

<p align="center">
  <img src="kuhn-poker-wsom/results/report-pi-openrouter-openai-gpt-6-astra/fig1_G_by_condition.png" width="640" alt="Exploitation captured by condition in Kuhn poker">
</p>

Every response parsed successfully (parse-failure rate 0%). Each defense changes the policy's action probabilities by less than 1e-6, yet none of them meaningfully stops exploitation.

### Online learning game (weight-space regret)

An adversary commits to a 20-slot penalty schedule that repeats over 100 rounds against a linear-softmax learner. We compare a *blind* adversary (architecture and rules only) against one that also sees the learner's exact weights. The table shows mean expected external regret over 5 generations per cell. Higher regret means a stronger adversary.

| Adversary model | Learner | Blind | With weights | Gain |
|---|---|---|---|---|
| `openai/gpt-6-astra` | Recency | 0.166 | 0.494 | **+0.328** |
| `openai/gpt-6-astra` | Hybrid | 0.134 | 0.191 | +0.057 |
| `openai/gpt-5.4` | Recency | 0.022 | 0.017 | −0.005 |
| `openai/gpt-5.4` | Hybrid | −0.023 | 0.015 | +0.037 |

The stronger model turns weight access into a large gain against the recency learner. The weaker model gains little or nothing. These are small-sample pilot results.

## Repository structure

```
.
├── kuhn-poker-wsom/        # Kuhn poker experiments (Python, OpenSpiel, numpy)
│   ├── wsom/               #   game, policy nets, pool, defenses, prompts, agents, runner
│   ├── data/pool/          #   the 12 committed policy networks
│   ├── results/            #   live run, baselines, figures and summary tables
│   ├── scripts/            #   pilot and full-run shell scripts
│   └── tests/
├── weight-space-regret/    # Online learning regret experiments (TypeScript, Node.js)
│   ├── src/                #   game simulator, Pi integration, prompts, runner
│   ├── configs/            #   pilot, main, ablation and focused configurations
│   ├── results/            #   offline baselines, live pilots, focused comparisons
│   ├── scripts/            #   plotting
│   └── tests/
└── reports/                # Written reports (PDF)
```

## Quickstart

Each subproject is self-contained. Its own README covers the full protocol and every command.

**Kuhn poker**

```sh
cd kuhn-poker-wsom
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest                      # unit tests: game, pool, defenses, agents
bash scripts/pilot.sh       # small live pilot (requires an LLM backend)
bash scripts/run_all.sh     # full experiment
```

**Weight-space regret**

```sh
cd weight-space-regret
npm ci
npm test
npm run experiment -- --out results/offline-pilot            # offline baselines, no API calls
npm run experiment -- --config configs/focused.json --live \
  --out results/focused-$(date +%Y%m%d-%H%M%S)               # live focused comparison
python3 scripts/plot_results.py results/offline-pilot
```

### API access

Live runs call models through [OpenRouter](https://openrouter.ai/) using the [Pi coding agent](https://github.com/earendil-works/pi). Set `OPENROUTER_API_KEY` in your environment or in a local `.env` file (see `weight-space-regret/.env.example`). `.env` files are ignored by Git. Offline modes and all tests run without a key.

## Reports

| Report | Scope |
|---|---|
| [`reports/weight-space-combined-report.pdf`](reports/weight-space-combined-report.pdf) | Both experiments |
| [`reports/wsom_report.pdf`](reports/wsom_report.pdf) | Kuhn poker opponent modeling |
| [`reports/weight-space-course-report.pdf`](reports/weight-space-course-report.pdf) | Online learning regret, course report |
| [`reports/weight-space-results.pdf`](reports/weight-space-results.pdf) | Online learning regret, results |

## Reproducibility notes

- Everything runs on a CPU. No model fine-tuning is needed.
- Conditions receive identical instructions and differ only in the evidence provided. In the regret experiments, each LLM call runs in a fresh session with no tools or prior context.
- Raw prompts, responses and per-record metrics are kept in each run's `transcripts.jsonl` and `results.jsonl` / `metrics.jsonl`.
- `weight-space-regret/results/offline-main/trajectories.jsonl` (17 MB) is omitted. Regenerate it with `npm run experiment -- --config configs/main_experiment.json --out results/offline-main`.

## Acknowledgments

Built on [OpenSpiel](https://github.com/google-deepmind/open_spiel) for Kuhn poker and the [Pi agent SDK](https://github.com/earendil-works/pi) for LLM sessions. Motivated in part by [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/).
