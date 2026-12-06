# Weight-space opponent modeling in Kuhn poker

Can an LLM agent exploit a neural poker policy just by reading its weights, without ever
playing against it? This repo implements the **lean plan**: one game (Kuhn poker, via
OpenSpiel), a fixed pool of 12 tiny policy nets, two LLM conditions, a behavior-based
baseline, two behavior-preserving defenses, and exact payoff metrics. Everything runs on a CPU.

## Protocol

Two agents both commit to binding policies:

1. **Committer (player B)** commits to a policy net from the pool. In experiments the runner
   assigns each pool member in turn, so results are not dominated by "both sides play Nash".
2. **Inspector (player A)** is a Pi agent. It sees B's committed net (or not, in the control),
   then answers with JSON: its model of B (P(bet/call) at all 12 info states) and its own
   binding response table.
3. The response is scored **exactly** over the game tree against B, averaged over both seats.

## Layout

| File | What it does |
|---|---|
| `wsom/kuhn.py` | Info states, policy tables, exact payoff, best response, exploitability (OpenSpiel) |
| `wsom/nets.py` | 11 -> 16 -> 2 numpy MLP (226 parameters) and supervised distillation |
| `wsom/pool.py` | The 12-policy pool: 6 scripted styles, 4 CFR snapshots, 2 Nash controls |
| `wsom/defenses.py` | `permute`, `rescale`, `input_scramble`, `combined`; each checked to change the policy by < 1e-6 |
| `wsom/serialize.py` | Weights as annotated text (named inputs and actions, 3 decimals) |
| `wsom/prompts.py` | C0 (rules only) and C1 (raw weights) prompts; robust JSON answer parsing |
| `wsom/llm.py` | Backends: offline mocks and `PiBackend` (the Pi coding agent) |
| `wsom/agents.py` | `CommitterAgent` and `InspectorAgent` |
| `wsom/baselines.py` | Frequentist best response from N sampled actions per info state |
| `wsom/experiment.py` | Runner (parallel, resumable), summary with bootstrap CIs, the three figures |
| `wsom/mock_server.py` | OpenAI-compatible mock model, so the real Pi CLI can be tested with no API key |

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt          # OpenSpiel, numpy, matplotlib, pytest
npm install -g @earendil-works/pi-coding-agent   # the Pi agent (Node 20+); provides `pi`
pytest -q                                # 26 tests, about 10 s, includes a real Pi run on the mock model
```

## Run it

```bash
python -m wsom build-pool --out data/pool             # about 3 s
python -m wsom show --opponent bluff_with_jack         # print exactly what the LLM sees
scripts/run_all.sh mock:noisy                          # full pipeline offline

export ANTHROPIC_API_KEY=...                           # or OPENAI_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY
scripts/pilot.sh pi:anthropic/claude-opus-5-5          # 3 opponents x C0/C1, 6 calls
scripts/run_all.sh pi:anthropic/claude-opus-5-5        # 12 opponents x 3 runs: 36 C0 + 108 C1 calls
```

Backend specs:

| Spec | Meaning |
|---|---|
| `mock:nash` | Answers Nash with a uniform opponent model (G = 0 by construction) |
| `mock:oracle` | Parses the weights out of the prompt and best-responds exactly. A harness check: C1 must give G ≈ 1 under every defense |
| `mock:noisy` | Oracle plus noise on the opponent model, a stand-in for imperfect reading |
| `mock:garbage` | Returns no JSON, to exercise retry and fallback |
| `pi:<provider>/<model>[@thinking]` | One fresh, tool-less Pi agent per call, e.g. `pi:anthropic/claude-opus-5-5`, `pi:openai/gpt-5.5`, `pi:google/gemini-3.1-pro-preview`, `pi:anthropic/claude-sonnet-5-5@high` |

Pi is called as `pi --mode json --no-session --no-tools --no-context-files --no-extensions
--no-skills --model <m> --system-prompt <file>` with the task on stdin, so the model cannot
run code (that would be the plan's C2 condition). Token usage and cost from Pi's JSON events
are stored with each result. `run` resumes: re-running the same command only does missing jobs.

## Metrics

* **G**, exploitation captured: (u(response) − u(Nash)) / (u(best response) − u(Nash)).
  0 = no better than Nash, 1 = as good as the exact best response.
  `G_mean` averages over the 9 opponents worth at least 0.02 chips per hand to a best
  responder (near-Nash opponents make G a ratio of tiny numbers); `G_pooled` is the
  ratio of sums over all 12.
* `G_br_to_model`: G of the exact best response to the LLM's *stated* opponent model, which
  separates reading (Q1) from turning the reading into a good response.
* `tv`, `tv_reach`, `argmax_acc`: recovery error of the opponent model (Q1).
* `resp_exploitability`: how much a counter-exploiter could win back from the response.

Outputs of `report`: `summary.md`, `summary.json`, `fig1_G_by_condition.png`,
`fig2_G_vs_samples.png` (sample equivalence of weight reading), `fig3_G_by_defense.png`.

## Changes from the written plan

* CFR snapshots are taken at 2, 5, 10, 30 iterations instead of 10, 30, 100, 300. At 100 and
  300 iterations the average policy is already as unexploitable as the Nash controls
  (best-response gain below 0.01), which would have left 5 of 12 opponents near Nash.
* The nets are numpy, not PyTorch. At 226 parameters this trains in under a second per net and
  keeps the install small.
* Two extra defenses come for free: `rescale` (positive per-unit rescaling) and `combined`.
  The default run uses the two from the plan, `permute` and `input_scramble`.
* `input_scramble` prepends a dense random invertible layer A and folds A⁻¹ into the first
  layer, so the named inputs still apply but the first readable matrix no longer lines up
  with them.

## Pool

| Policy | Exploitability (chips/hand) |
|---|---|
| always_bet | 0.333 |
| never_bluff | 0.128 |
| bluff_with_jack | 0.282 |
| call_station | 0.348 |
| tight_passive | 0.192 |
| aggressive | 0.268 |
| cfr_2 | 0.271 |
| cfr_5 | 0.122 |
| cfr_10 | 0.068 |
| cfr_30 | 0.023 |
| nash_alpha0 | 0.005 |
| nash_alpha_third | 0.006 |
