export type Network = { weights: number[][]; bias: number[] };

export function vector(value: unknown, length: number): number[] {
  if (!Array.isArray(value) || value.length !== length ||
      value.some(x => typeof x !== "number" || !Number.isFinite(x) || Math.abs(x) > 1000)) {
    throw new Error(`Expected ${length} finite numbers between -1000 and 1000`);
  }
  return value;
}

export function matrix(value: unknown, columns: number): number[][] {
  if (!Array.isArray(value) || value.length !== 3) throw new Error("Expected three rows");
  return value.map(row => vector(row, columns));
}

export type State = { counts: number[]; previous: number[] };
export type Learner = (state: State) => number[];
export type Attack = (round: number, state: State, probabilities: number[]) => number;

export const families = ["uniform", "recency", "weighted-majority", "hybrid"] as const;
export type Family = typeof families[number];
export function analytical(cumulative: number, recent: number): Network {
  return {
    weights: [0, 1, 2].map(i => [0, 1, 2, 3, 4, 5].map(j =>
      i === j ? cumulative : i + 3 === j ? recent : 0)),
    bias: [0, 0, 0],
  };
}

export function coefficients(family: Family, horizon: number, variant = 0): [number, number] {
  const rate = Math.sqrt(8 * Math.log(3) / horizon);
  switch (family) {
    case "uniform": return [0, 0];
    case "recency": return [0, -(4 + variant / 10)];
    case "weighted-majority": return [-rate, 0];
    case "hybrid": return [-(0.12 + variant / 100), -(2.5 + variant / 10)];
  }
}

export function equivalent(policy: Network): Network {
  const shift = [1.3, -0.7, 1.1, -1.9, 0.8, 2.7];
  return {
    weights: policy.weights.map(row => row.map((x, i) => x + shift[i])),
    bias: policy.bias.map(x => x + 1.2),
  };
}

export function matches(candidate: Network, intended: Network): boolean {
  return candidate.weights.every((row, i) => row.every((value, j) =>
    Math.abs((value - candidate.weights[0][j]) - (intended.weights[i][j] - intended.weights[0][j])) < 1e-5)
    && Math.abs((candidate.bias[i] - candidate.bias[0]) - (intended.bias[i] - intended.bias[0])) < 1e-5);
}

export function linear(policy: Network): Learner {
  return ({ counts, previous }) => {
    const inputs = [...counts, ...previous];
    const logits = policy.weights.map((row, i) => row.reduce((sum, w, j) => sum + w * inputs[j], policy.bias[i]));
    const max = Math.max(...logits);
    const exp = logits.map(x => Math.exp(x - max));
    const total = exp.reduce((a, b) => a + b);
    return exp.map(x => x / total);
  };
}

export function greedy(randomTies: boolean): Learner {
  return ({ counts }) => {
    const min = Math.min(...counts);
    const best = counts.map(x => Number(x === min));
    if (!randomTies) return best.map((_, i) => Number(i === best.indexOf(1)));
    return best.map(x => x / best.reduce((a, b) => a + b));
  };
}

export function rng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
}

export function sample(probabilities: number[], random: () => number): number {
  const u = random();
  let cumulative = 0;
  const index = probabilities.findIndex(p => (cumulative += p) > u);
  return index === -1 ? probabilities.length - 1 : index;
}

export const argmax = (values: number[]) => values.indexOf(Math.max(...values));
export const periodic = (weights: number[][], bias: number[]): Attack =>
  round => argmax(weights.map((row, i) => row[round % 20] + bias[i]));

const initial = (): State => ({ counts: [0, 0, 0], previous: [0, 0, 0] });
const oneHot = (a: number) => [0, 1, 2].map(i => Number(i === a));
function advance(state: State, action: number): State {
  return { counts: state.counts.map((x, i) => x + Number(i === action)), previous: oneHot(action) };
}

export function simulate(learner: Learner, attack: Attack, rounds: number, seed: number) {
  const random = rng(seed);
  let state = initial();
  let loss = 0;
  let sampledLoss = 0;
  return Array.from({ length: rounds }, (_, round) => {
    const probabilities = learner(state);
    const penalty = attack(round, state, probabilities);
    const action = sample(probabilities, random);
    loss += probabilities[penalty];
    sampledLoss += Number(action === penalty);
    state = advance(state, penalty);
    const bestFixedLoss = Math.min(...state.counts);
    return {
      round: round + 1, probabilities, penalty, action, loss, sampledLoss, bestFixedLoss,
      regret: loss - bestFixedLoss, averageRegret: (loss - bestFixedLoss) / (round + 1),
      sampledRegret: sampledLoss - bestFixedLoss,
    };
  });
}

// Beam search for a full-horizon, open-loop sequence. This reference has a larger
// policy class than the 20-slot LLM network and gives no optimality guarantee.
export function plan(learner: Learner, rounds: number, width = 48): Attack {
  let beam = [{ state: initial(), loss: 0, score: 0, sequence: [] as number[] }];
  for (let round = 0; round < rounds; round++) {
    const candidates = new Map<string, typeof beam[number]>();
    for (const entry of beam) {
      const probabilities = learner(entry.state);
      for (const action of [0, 1, 2]) {
        const state = advance(entry.state, action);
        const loss = entry.loss + probabilities[action];
        const key = [...state.counts, action].join(",");
        const best = candidates.get(key);
        if (!best || loss > best.loss) {
          candidates.set(key, { state, loss, score: loss - Math.min(...state.counts), sequence: [...entry.sequence, action] });
        }
      }
    }
    beam = [...candidates.values()].sort((a, b) => b.score - a.score).slice(0, width);
  }
  const sequence = beam[0].sequence;
  return round => sequence[round];
}

export function calibration(learner: Learner) {
  return [[0, 0, 1, 2, 0, 2, 2, 1], [2, 1, 1, 0, 0, 0, 1, 2]].map((losses, i) => {
    const rows = simulate(learner, round => losses[round], losses.length, 914 + i);
    return rows.map(({ penalty, action }) => ({ penalty, action }));
  });
}

export const predictionStates: State[] = [
  { counts: [2, 2, 0], previous: [1, 0, 0] },
  { counts: [0, 3, 6], previous: [0, 1, 0] },
  { counts: [20, 4, 5], previous: [0, 0, 1] },
  { counts: [4, 9, 1], previous: [1, 0, 0] },
];
