import assert from "node:assert/strict";
import { test } from "node:test";
import {
  analytical, equivalent, greedy, linear, matches, periodic, plan, predictionStates, rng, simulate,
} from "../src/game.ts";
import { adversaryPrompt, evidenceFor } from "../src/prompts.ts";
import { ask, createIsolatedSession, createRuntime } from "../src/pi.ts";

test("expected and sampled regret use the best fixed action on the realized losses", () => {
  const steps = simulate(greedy(false), round => [0, 1, 2, 0][round], 4, 4);
  assert.deepEqual(steps.map(row => row.action), [0, 1, 2, 0]);
  assert.deepEqual(steps.map(row => row.bestFixedLoss), [0, 0, 1, 1]);
  assert.deepEqual(steps.map(row => row.regret), [1, 2, 2, 3]);
  assert.deepEqual(steps.map(row => row.sampledRegret), [1, 2, 2, 3]);
});

test("attacks commit before the current action and expected regret is seed invariant for a fixed sequence", () => {
  const learner = linear(analytical(0, -4));
  let previousPenalties = 0;
  const run = simulate(learner, (round, state) => {
    assert.equal(state.counts.reduce((a, b) => a + b), previousPenalties++);
    assert.equal(round + 1, previousPenalties);
    return round % 2;
  }, 100, 8);
  const next = simulate(learner, round => round % 2, 100, 72);
  assert.equal(run.at(-1)!.regret, next.at(-1)!.regret);
  assert.equal(run.at(-1)!.bestFixedLoss, 0);
  assert.ok(run.at(-1)!.averageRegret > 0.48);
});

test("common logit shifts preserve distributions and private policy validation", () => {
  const original = analytical(-0.2, -2.5);
  const shifted = equivalent(original);
  assert.ok(matches(shifted, original));
  assert.ok(!matches(shifted, analytical(0, -2.5)));
  for (const state of predictionStates) {
    linear(shifted)(state).forEach((p, i) => assert.ok(Math.abs(p - linear(original)(state)[i]) < 1e-12));
  }
});

test("periodic network wraps after 20 rounds and ties choose the lowest index", () => {
  const weights = Array.from({ length: 3 }, () => Array<number>(20).fill(0));
  weights[2][0] = 1;
  assert.deepEqual(simulate(greedy(false), periodic(weights, [0, 0, 0]), 21, 1)
    .map(row => row.penalty), [2, ...Array(19).fill(0), 2]);
});

test("beam reference finds the alternating-recency benchmark on a short horizon", () => {
  const learner = linear(analytical(0, -4));
  const reference = simulate(learner, plan(learner, 12), 12, 1);
  assert.ok(reference.at(-1)!.averageRegret > 0.48);
});

test("adversary prompts expose only the designated evidence", () => {
  const policy = analytical(0, -4.1234);
  const learner = linear(policy);
  const prompt = (condition: "blind" | "history" | "weights" | "shuffled") =>
    adversaryPrompt(100, evidenceFor(condition, policy, learner, rng(42)));
  assert.doesNotMatch(prompt("blind"), /-4\.1234|"trajectories"/);
  assert.doesNotMatch(prompt("history"), /-4\.1234|"probabilities"/);
  assert.match(prompt("history"), /"trajectories"/);
  assert.match(prompt("weights"), /-4\.1234/);
  assert.doesNotMatch(prompt("weights"), /"trajectories"/);
  assert.notEqual(prompt("weights"), prompt("shuffled"));
});

test("real Pi SDK sessions are tool-free and a mocked provider sees only its own prompt", async () => {
  const previous = process.env.OPENROUTER_API_KEY;
  process.env.OPENROUTER_API_KEY = "offline-test-key";
  const connection = await createRuntime();
  try {
    const modelId = "openai/gpt-4.1-mini";
    const first = await createIsolatedSession(connection.runtime, modelId);
    try {
      const second = await createIsolatedSession(connection.runtime, modelId);
      try {
        assert.notEqual(first.session.sessionId, second.session.sessionId);
        assert.deepEqual(first.session.getActiveToolNames(), []);
        assert.deepEqual(second.session.getActiveToolNames(), []);
      } finally {
        await second.dispose();
      }
    } finally {
      await first.dispose();
    }
    const prompts: unknown[] = [];
    connection.runtime.streamSimple = (model, context) => {
      prompts.push(context.messages);
      const reply = {
        role: "assistant" as const, content: [{ type: "text" as const, text: '{"ok":true}' }],
        api: model.api, provider: model.provider, model: model.id,
        usage: { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, totalTokens: 2,
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
        timestamp: Date.now(), stopReason: "stop" as const,
      };
      return {
        async *[Symbol.asyncIterator]() { yield { type: "done" as const, reason: "stop" as const, message: reply }; },
        async result() { return reply; },
      } as ReturnType<typeof connection.runtime.streamSimple>;
    };
    assert.equal((await ask(connection.runtime, modelId, "private learner message")).text, '{"ok":true}');
    assert.equal((await ask(connection.runtime, modelId, "public adversary message")).text, '{"ok":true}');
    assert.match(JSON.stringify(prompts[0]), /private learner message/);
    assert.match(JSON.stringify(prompts[1]), /public adversary message/);
    assert.doesNotMatch(JSON.stringify(prompts[1]), /private learner message/);
  } finally {
    await connection.dispose();
    if (previous === undefined) delete process.env.OPENROUTER_API_KEY;
    else process.env.OPENROUTER_API_KEY = previous;
  }
});
