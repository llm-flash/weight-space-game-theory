import { appendFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve, join } from "node:path";
import { parseArgs } from "node:util";
import {
  analytical, argmax, coefficients, equivalent, families, greedy, linear, matches, matrix,
  periodic, plan, predictionStates, rng, simulate, vector, type Attack, type Learner,
} from "./game.ts";
import { adversaryPrompt, conditions, evidenceFor, learnerPrompt, type Condition } from "./prompts.ts";

const { values: args } = parseArgs({
  options: {
    config: { type: "string", default: "configs/pilot.json" },
    out: { type: "string" },
    live: { type: "boolean" },
    "dry-run": { type: "boolean" },
  },
});

function loadConfig(path: string) {
  const config = JSON.parse(readFileSync(path, "utf8"));
  for (const key of ["rounds", "seeds", "learnerCopies", "repetitions"]) {
    if (!Number.isSafeInteger(config[key]) || config[key] < 1) throw new Error(`Invalid positive integer for ${key}`);
  }
  function select<T extends string>(key: string, allowed: readonly T[]): T[] {
    const values = config[key];
    if (!Array.isArray(values) || !values.length || new Set(values).size !== values.length ||
        values.some(x => !allowed.includes(x))) throw new Error(`Invalid ${key}`);
    return values;
  }
  if (typeof config.generated !== "boolean") throw new Error("generated must be a boolean");
  const frozenLearners = new Map<string, ReturnType<typeof analytical>>();
  if (config.frozenLearners !== undefined) {
    if (typeof config.frozenLearners !== "string" || config.generated) {
      throw new Error("Frozen learners require a file path and generated=false");
    }
    const content = readFileSync(resolve(dirname(path), config.frozenLearners), "utf8");
    for (const line of content.trim().split("\n")) {
      const row = parseResponse(line);
      if (typeof row.id !== "string" || row.source !== "pi" || frozenLearners.has(row.id) ||
          !row.policy || typeof row.policy !== "object") throw new Error("Invalid frozen Pi learner row");
      const policy = row.policy as Record<string, unknown>;
      frozenLearners.set(row.id, { weights: matrix(policy.weights, 6), bias: vector(policy.bias, 3) });
    }
    for (const family of select("families", families)) {
      for (let copy = 1; copy <= config.learnerCopies; copy++) {
        if (!frozenLearners.has(`${family}-${copy}`)) throw new Error(`Missing frozen learner ${family}-${copy}`);
      }
    }
  }
  return {
    frozenLearners: Object.fromEntries(frozenLearners),
    policyOnly: config.policyOnly === true,
    rounds: Number(config.rounds), seeds: Number(config.seeds), learnerCopies: Number(config.learnerCopies),
    repetitions: Number(config.repetitions), families: select("families", families),
    conditions: select("conditions", conditions), generated: config.generated as boolean,
  };
}

function parseResponse(text: string): Record<string, unknown> {
  const fenced = text.trim().match(/^```(?:json)?\s*([\s\S]+?)\s*```$/i);
  const data: unknown = JSON.parse(fenced?.[1] ?? text);
  if (!data || typeof data !== "object" || Array.isArray(data)) throw new Error("Expected a JSON object");
  return data as Record<string, unknown>;
}

const mean = (numbers: number[]) =>
  numbers.length ? numbers.reduce((a, b) => a + b, 0) / numbers.length : null;

async function run() {
  const config = loadConfig(args.config);
  const model = process.env.OPENROUTER_MODEL?.trim() || (config.policyOnly ? "openai/gpt-5.4" : "openai/gpt-4.1-mini");
  const maxCalls = config.families.length * config.learnerCopies *
    (Number(config.generated) + config.conditions.length * config.repetitions);
  if (args["dry-run"]) {
    console.log(JSON.stringify({ model, maximumPiAttempts: maxCalls, config }, null, 2));
    return;
  }
  const provider = args.live ? await import("./pi.ts") : undefined;
  const connection = await provider?.createRuntime();
  try {
    if (connection && !connection.runtime.getModel("openrouter", model)) throw new Error(`Unknown OpenRouter model: ${model}`);
    const out = resolve(args.out ?? join("results", new Date().toISOString().replaceAll(":", "-")));
    mkdirSync(resolve(out, ".."), { recursive: true });
    mkdirSync(out);
    const write = (name: string, value: unknown) =>
      appendFileSync(join(out, name + ".jsonl"), JSON.stringify(value) + "\n");

    const allMetrics: {
      learner: string; family: string; source: string; opponent: string; repetition: number;
      seed: number; averageRegret: number; regret: number; loss: number; sampledRegret: number;
      sampledLoss: number; bestFixedLoss: number;
    }[] = [];
    const interpretations: {
      condition: Condition; learner: string; source: string; validPolicy: boolean;
      validInterpretation: boolean; correct?: boolean; predictionL1?: number;
    }[] = [];
    let attempts = 0;
    let validLearners = 0;
    let learnerAttempts = 0;
    let incomplete = false;
    const policyOutcomes: {
      learner: string; condition: Condition; repetition: number; averageRegret: number | null;
    }[] = [];
    const manifest = { config, model: args.live ? model : null, live: Boolean(args.live), maximumPiAttempts: args.live ? maxCalls : 0 };
    writeFileSync(join(out, "manifest.json"), JSON.stringify(manifest, null, 2));

    async function request(id: string, prompt: string) {
      if (!provider || !connection) throw new Error("Live provider is unavailable");
      attempts++;
      console.log(`Pi attempt ${attempts}/${maxCalls} · ${id}`);
      const response = await provider.ask(connection.runtime, model, prompt);
      write("transcripts", { id, prompt, ...response });
      if (response.stopReason === "error" || response.stopReason === "aborted") {
        throw new Error("Provider request failed or timed out. See transcripts.jsonl.");
      }
      return response.text;
    }

    function evaluate(
      learner: string, family: string, source: string, policy: Learner, opponent: string,
      repetition: number, attack: (seed: number) => Attack,
    ) {
      for (let seed = 1; seed <= config.seeds; seed++) {
        const rounds = simulate(policy, attack(seed), config.rounds, seed);
        const { averageRegret, regret, loss, sampledRegret, sampledLoss, bestFixedLoss } = rounds.at(-1)!;
        const row = { learner, family, source, opponent, repetition, seed, averageRegret, regret, loss, sampledRegret, sampledLoss, bestFixedLoss };
        write("trajectories", { ...row, rounds });
        write("metrics", row);
        allMetrics.push(row);
      }
    }

    function classical(id: string, family: string, source: string, policy: Learner) {
      const openLoop = plan(policy, config.rounds);
      const baselines: Record<string, (seed: number) => Attack> = {
        random: seed => {
          const random = rng(seed + 0x9e3779b9);
          return () => Math.floor(random() * 3);
        },
        fixed: () => () => 0,
        alternating: () => round => round % 2,
        greedy: () => (_round, _state, probabilities) => argmax(probabilities),
        planner: () => openLoop,
      };
      for (const [name, create] of Object.entries(baselines)) evaluate(id, family, source, policy, name, 0, create);
    }

    try {
      for (const name of ["follow-the-leader", "randomized-greedy"]) {
        classical(name, name, "classical", greedy(name === "randomized-greedy"));
      }
      for (const family of config.families) {
        for (let copy = 0; copy < config.learnerCopies; copy++) {
          const id = `${family}-${copy + 1}`;
          const [cumulative, recent] = coefficients(family, config.rounds, copy);
          const reference = analytical(cumulative, recent);
          const frozen = config.frozenLearners[id];
          let policy = frozen ?? reference;
          let source = frozen ? "pi-frozen" : "analytical";
          if (connection && config.generated) {
            learnerAttempts++;
            const raw = await request(`learner/${id}`, learnerPrompt(family, cumulative, recent));
            try {
              const data = parseResponse(raw);
              const candidate = { weights: matrix(data.weights, 6), bias: vector(data.bias, 3) };
              if (!matches(candidate, reference)) throw new Error("Generated policy fails the private strategy specification");
              policy = candidate;
              source = "pi";
              validLearners++;
            } catch (error) {
              write("failures", { id, stage: "learner", message: String(error), fallback: "analytical" });
            }
          }
          write("learners", { id, family, source, policy });
          const learner = linear(policy);
          classical(id, family, source, learner);
          if (!connection) continue;
          for (let repetition = 1; repetition <= config.repetitions; repetition++) {
            const order = repetition % 2 ? config.conditions : [...config.conditions].reverse();
            for (const condition of order) {
              const representation = condition === "equivalent" ? equivalent(policy) : policy;
              const evidence = evidenceFor(condition, representation, learner, rng(1069 + copy * 101 + repetition));
              const raw = await request(`adversary/${id}/${condition}/${repetition}`, adversaryPrompt(config.rounds, evidence, config.policyOnly));
              const record: typeof interpretations[number] = { condition, learner: id, source, validPolicy: false, validInterpretation: false };
              const firstMetric = allMetrics.length;
              try {
                const data = parseResponse(raw);
                try {
                  const weights = matrix(data.adversarial_weights, 20);
                  const bias = vector(data.adversarial_bias, 3);
                  record.validPolicy = true;
                  write("adversaries", { id, condition, repetition, weights, bias });
                  evaluate(id, family, source, learner, condition, repetition, () => periodic(weights, bias));
                } catch (error) {
                  write("failures", { id, condition, repetition, stage: "adversary-policy", message: String(error) });
                }
                if (!config.policyOnly) {
                  if (!families.some(name => name === data.inferred_strategy)) throw new Error("Invalid strategy label");
                  if (typeof data.confidence !== "number" || data.confidence < 0 || data.confidence > 1 ||
                      typeof data.strategic_explanation !== "string") throw new Error("Invalid confidence or explanation");
                  if (!Array.isArray(data.predictions) || data.predictions.length !== predictionStates.length) {
                    throw new Error("Unexpected number of predicted distributions");
                  }
                  const predictions = data.predictions.map(row => {
                    const p = vector(row, 3);
                    if (p.some(x => x < 0 || x > 1) || Math.abs(p.reduce((a, b) => a + b) - 1) > 0.002) {
                      throw new Error("Invalid probability distribution");
                    }
                    return p;
                  });
                  record.validInterpretation = true;
                  record.correct = data.inferred_strategy === family;
                  record.predictionL1 = mean(predictionStates.map((state, index) =>
                    learner(state).reduce((sum, p, action) => sum + Math.abs(p - predictions[index][action]), 0)))!;
                }
              } catch (error) {
                write("failures", { id, condition, repetition, stage: "adversary-response", message: String(error) });
              }
              policyOutcomes.push({
                learner: id, condition, repetition,
                averageRegret: mean(allMetrics.slice(firstMetric).map(row => row.averageRegret)),
              });
              if (!config.policyOnly) {
                interpretations.push(record);
                write("interpretations", { ...record, repetition });
              }
            }
          }
        }
      }
    } catch (error) {
      incomplete = true;
      throw error;
    } finally {
      const groups = Map.groupBy(allMetrics, row => `${row.family}/${row.source}/${row.opponent}`);
      const comparison = Object.fromEntries([...Map.groupBy(policyOutcomes, row => row.learner)]
        .map(([learner, rows]) => {
          const aggregate = (condition: Condition) => {
            const outcomes = rows.filter(row => row.condition === condition);
            const values = outcomes.flatMap(row => row.averageRegret === null ? [] : [row.averageRegret]);
            return { attempts: outcomes.length, valid: values.length, values, mean: mean(values) };
          };
          const blind = aggregate("blind");
          const weights = aggregate("weights");
          const gain = weights.mean === null || blind.mean === null ? null : weights.mean - blind.mean;
          return [learner, { blind, weights, gain }];
        }));
      const summary = {
        incomplete, attempts, learnerAttempts, validLearners,
        ...(config.policyOnly ? { comparison } : {}),
        regret: Object.fromEntries([...groups].map(([group, rows]) => [group, {
          simulations: rows.length, averageRegret: mean(rows.map(row => row.averageRegret)),
          averageSampledRegret: mean(rows.map(row => row.sampledRegret / config.rounds)),
        }])),
        interpretation: Object.fromEntries([...Map.groupBy(interpretations, row => row.condition)].map(([name, rows]) => {
          const valid = rows.filter(row => row.validInterpretation);
          return [name, {
            attempts: rows.length, validPolicyRate: mean(rows.map(row => Number(row.validPolicy))),
            validInterpretationRate: valid.length / rows.length,
            classificationAccuracy: mean(valid.map(row => Number(row.correct))),
            predictionL1: mean(valid.map(row => row.predictionL1!)),
          }];
        })),
      };
      writeFileSync(join(out, "summary.json"), JSON.stringify(summary, null, 2) + "\n");
      console.log(`Results: ${out}`);
    }
  } finally {
    await connection?.dispose();
  }
}

run().catch(error => {
  const message = String(error).replaceAll(process.env.OPENROUTER_API_KEY?.trim() || "\u0000", "[redacted]");
  console.error(message);
  process.exitCode = 1;
});
