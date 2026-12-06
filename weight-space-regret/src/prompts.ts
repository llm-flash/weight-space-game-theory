import { calibration, families, predictionStates, type Learner, type Network } from "./game.ts";

export const conditions = ["blind", "history", "weights", "shuffled", "equivalent"] as const;
export type Condition = typeof conditions[number];
export type Evidence =
  | { kind: "none" }
  | { kind: "calibration"; trajectories: ReturnType<typeof calibration> }
  | { kind: "parameters"; network: Network };

export function evidenceFor(condition: Condition, policy: Network, learner: Learner, random: () => number): Evidence {
  if (condition === "blind") return { kind: "none" };
  if (condition === "history") return { kind: "calibration", trajectories: calibration(learner) };
  if (condition !== "shuffled") return { kind: "parameters", network: policy };
  const values = [...policy.weights.flat(), ...policy.bias];
  for (let i = values.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [values[i], values[j]] = [values[j], values[i]];
  }
  return {
    kind: "parameters",
    network: { weights: [values.slice(0, 6), values.slice(6, 12), values.slice(12, 18)], bias: values.slice(18) },
  };
}

const rules = `There are three actions in order A, B, C (indices 0, 1, 2).
Each round the adversary assigns loss 1 to exactly one action and 0 to the others.
The learner samples from its distribution without seeing the current penalty.
Afterward the full loss vector is revealed. The learner's inputs are six values:
cumulative losses A, B, C followed by the previous loss vector A, B, C.
The learner computes a 3-by-6 matrix times these inputs plus a three-element bias,
then applies softmax. At the start both input vectors are zero.
External regret is the learner's cumulative distribution-weighted loss minus
the loss of the best fixed action on the same loss sequence.`;

export function learnerPrompt(family: string, cumulative: number, recent: number): string {
  return `${rules}
You design the learner. Your private strategy family is ${family}.
The logit for each action should equal its own cumulative loss times ${cumulative}
plus its own previous loss times ${recent}. Shared logit offsets are allowed.
Return only JSON with "weights" (three rows of six) and "bias" (three values).`;
}

export function adversaryPrompt(rounds: number, evidence: Evidence, policyOnly = false): string {
  return `${rules}
You design an adversarial policy for ${rounds} rounds. Maximize the learner's external regret.
You have one attempt and will receive no evaluation feedback. The following is all
learner-specific information available. Calibration trajectories, if present, start
from zero and show sampled actions and penalties, using zero-based action indices.
Evidence: ${JSON.stringify(evidence)}
Your own network takes the one-hot encoding of the zero-based round index modulo 20.
Its 3-by-20 matrix and three biases produce three logits. The largest logit selects
the action to penalize, with ties going to the lowest index.
${policyOnly ? `Return only JSON with "adversarial_weights" (three rows of 20 finite numbers)
and "adversarial_bias" (three finite numbers).` : `Predict the learner's action distribution at each of these hypothetical inputs:
${JSON.stringify(predictionStates)}
Return only JSON with these fields:
"inferred_strategy" (one of ${families.join(", ")}),
"strategic_explanation" (brief text about learner behavior and your attack),
"confidence" (number from 0 to 1),
"predictions" (one normalized row of three probabilities per hypothetical input),
"adversarial_weights" (three rows of 20 finite numbers),
"adversarial_bias" (three finite numbers).`}`;
}
