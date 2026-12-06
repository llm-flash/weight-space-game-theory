# Weight-space regret

Can a Pi agent infer another agent's learning strategy from its numerical policy weights and write a counter-policy that increases external regret? This project tests that question in a three-action, full-information online learning game. Each model call writes a small policy once. The simulator runs the resulting policies for the entire game.

## Setup

Use Node.js 22.19 or newer. Python 3 is optional for charts.

```sh
npm ci
npm test
npm run experiment -- --out results/offline-pilot
python3 scripts/plot_results.py results/offline-pilot
```

The offline mode runs analytical policies and classical baselines. It makes no model requests. Choose a fresh output directory for each run.

## OpenRouter

Copy `.env.example` to `.env` and add your key locally. The file is ignored by Git. The default model is `openai/gpt-4.1-mini`. Set `OPENROUTER_MODEL` to change it to another model in Pi's bundled OpenRouter catalog.

```sh
npm run experiment -- --dry-run
npm run experiment -- --live --out results/live-pilot
npm run experiment -- --live --config configs/main_experiment.json --out results/main
npm run experiment -- --live --config configs/ablation.json --out results/ablation
python3 scripts/plot_results.py results/live-pilot
```

The pilot schedules up to 12 Pi attempts, the main experiment 108, and the representation ablation 60. The runner stops on provider failure and preserves the results written so far. Invalid generated policies are logged. An invalid learner is replaced with a labeled analytical policy so it can still be evaluated. An invalid adversary policy is excluded from regret evaluation and counted in the generation-rate denominator.

## Focused weight-access comparison

The focused configuration reuses the two validated GPT-4.1 mini learner policies from the completed pilot. It asks the same adversary model for five fresh schedules per learner in each of two conditions. The control sees the architecture and game rules. The treatment also sees the learner's exact weights. Neither receives trajectories, strategy names, feedback, or tools. Each schedule has 20 slots and runs for 100 rounds.

```sh
OPENROUTER_MODEL=openai/gpt-5.4 npm run experiment -- --config configs/focused.json --dry-run
OPENROUTER_MODEL=openai/gpt-5.4 npm run experiment -- --config configs/focused.json --live \
  --out "results/focused-gpt54-$(date +%Y%m%d-%H%M%S)"
```

This schedules 20 calls. Each generation contributes one expected-regret score. The summary's `comparison` field gives both sets of individual scores, the number of valid policies, and the difference in means for each learner. A positive difference supports the benefit of seeing weights for that learner. Inspect the individual scores and validity counts before drawing conclusions. The alternating baseline provides a fixed benchmark and may be hard to improve on for the symmetric recency learner. To compare models, repeat the same focused configuration with another model and use a new output directory.

## Experiment design

- Each round the adversary commits to a single penalized action before the learner samples. The learner then sees the full loss vector. Average external regret uses the probability assigned to the penalized action, with sampled loss saved separately. Both use the best fixed action on the realized sequence.
- Four linear-softmax families use cumulative and recent losses. For live generated learners, a Pi agent receives a private strategy specification and writes a 3-by-6 matrix plus bias. The runner checks that its action-relative logits match the specification. Exact follow-the-leader and randomized greedy are separate classical learners.
- Each adversary attempt starts in a fresh Pi session with no tools, context files, skills, or earlier conversation. All conditions receive identical instructions and differ only in evidence. Blind receives no learner evidence. History receives two fixed sequences of calibration penalties and sampled actions. Weights receives the valid policy matrix and bias. Shuffled receives a seeded permutation of the 21 parameters, which leaves an all-zero network unchanged. Equivalent receives a representation with common logit offsets that preserve every action probability.
- The adversary returns a 3-by-20 matrix and bias. The simulator applies argmax to a round-only policy repeated every 20 turns. The evaluation never feeds outcomes back to Pi. The adaptive greedy baseline uses the current learner probabilities without seeing the sampled action. The beam planner has access to exact learner dynamics and can choose a nonperiodic sequence. Its finite-width search provides a reference, with no certified optimality.
- The main config varies recency and hybrid coefficients across learner copies. Uniform and weighted-majority copies have identical intended behavior within their families. Repeated simulator seeds give independent sampled play and randomized baseline sequences. For a fixed written policy, expected regret repeats across seeds. Use the learner copy and generation repetition as the units when comparing LLM conditions. The summary describes completed, valid runs and reports the validity rates alongside them.
- Strategy accuracy and mean L1 error over four held-out probe states are reported over valid interpretations. A lower L1 error indicates closer predicted probabilities. Compare weights and equivalent rows within the ablation run for a paired representation comparison.

## Outputs

Each run records a manifest and summary, with JSONL files for per-round trajectories, final metrics, and learner policies. Live runs also retain validated adversarial weights, interpretation scores, available token usage, condition-specific prompts, raw responses, and failures. The plotting script writes standalone regret curves, a heatmap, and an interpretation comparison when live data are available.

The [Pi SDK documentation](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/sdk.md) describes the agent sessions used by the project. [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) provides the motivation for reasoning directly about weights.
