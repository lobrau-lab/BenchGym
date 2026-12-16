import { DEFAULT_GRID_LAYOUT, ENV_CATALOG } from './environments';
import { SeededRNG } from './rng';
import { AlgoId, EnvId, GridLayout, Hyperparams, SerializedAgent } from './types';

export interface GridHeatmapCell {
  value: number;
  bestAction: number;
}

export interface RLAgent {
  readonly algoId: AlgoId;
  readonly envId: EnvId;
  getEpsilon(): number;
  startEpisode(seed?: number): void;
  selectAction(obs: number[], evalMode?: boolean): number;
  observeStep(
    obs: number[],
    action: number,
    reward: number,
    nextObs: number[],
    done: boolean
  ): number; // returns step loss or TD error magnitude
  endEpisode(totalReward: number): number; // returns episode loss/metric
  updateHyperparams(hp: Hyperparams): void;
  serialize(): SerializedAgent;
  getGridValueMap?(layout: GridLayout): Record<string, GridHeatmapCell>;
  getActionProbs?(obs: number[]): number[];
}

function discretizeObs(envId: EnvId, obs: number[]): string {
  if (envId === 'gridworld') {
    const r = Math.round(obs[0] * 7);
    const c = Math.round(obs[1] * 7);
    return `${r},${c}`;
  }
  if (envId === 'cartpole') {
    const b0 = Math.max(-2, Math.min(2, Math.round(obs[0] * 2.2)));
    const b1 = Math.max(-2, Math.min(2, Math.round(obs[1] * 2.5)));
    const b2 = Math.max(-4, Math.min(4, Math.round(obs[2] * 4.5)));
    const b3 = Math.max(-3, Math.min(3, Math.round(obs[3] * 3.5)));
    return `${b0}|${b1}|${b2}|${b3}`;
  }
  if (envId === 'lander') {
    const dx = Math.max(-3, Math.min(3, Math.round(obs[0] * 4)));
    const y = Math.max(0, Math.min(4, Math.floor(obs[1] * 4.5)));
    const vx = Math.max(-2, Math.min(2, Math.round(obs[2] * 2)));
    const vy = Math.max(-2, Math.min(2, Math.round(obs[3] * 2)));
    const ang = Math.max(-2, Math.min(2, Math.round(obs[4] * 3.5)));
    return `${dx}|${y}|${vx}|${vy}|${ang}`;
  }
  return 'bandit';
}

function argmax(arr: number[], rng: SeededRNG): number {
  let maxVal = -Infinity;
  const best: number[] = [];
  for (let i = 0; i < arr.length; i++) {
    if (arr[i] > maxVal + 1e-9) {
      maxVal = arr[i];
      best.length = 0;
      best.push(i);
    } else if (Math.abs(arr[i] - maxVal) <= 1e-9) {
      best.push(i);
    }
  }
  return best[rng.int(0, best.length)] ?? 0;
}

function softmax(logits: number[]): number[] {
  const maxL = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(Math.max(-30, Math.min(30, v - maxL))));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

/**
 * 1. Tabular Q-Learning & SARSA Agent
 */
export class TabularTDAgent implements RLAgent {
  readonly algoId: AlgoId;
  readonly envId: EnvId;
  private actionCount: number;
  private hp: Hyperparams;
  private epsilon: number;
  private rng: SeededRNG;
  private qTable: Record<string, number[]> = {};
  private banditCounts: number[] = [];
  private banditValues: number[] = [];
  private pendingTransition: {
    key: string;
    action: number;
    reward: number;
    nextKey: string;
    done: boolean;
  } | null = null;
  private episodeTdSum = 0;
  private episodeSteps = 0;

  constructor(algoId: 'q_learning' | 'sarsa', envId: EnvId, hp: Hyperparams) {
    this.algoId = algoId;
    this.envId = envId;
    this.actionCount = ENV_CATALOG[envId].actionNames.length;
    this.hp = { ...hp };
    this.epsilon = hp.epsilon;
    this.rng = new SeededRNG(hp.seed + 101);
    this.resetBanditMemory();
  }

  private resetBanditMemory() {
    this.banditCounts = new Array(this.actionCount).fill(0);
    this.banditValues = new Array(this.actionCount).fill(0.5);
  }

  private getQ(key: string): number[] {
    if (!this.qTable[key]) {
      this.qTable[key] = new Array(this.actionCount).fill(0);
    }
    return this.qTable[key];
  }

  getEpsilon(): number {
    return this.epsilon;
  }

  updateHyperparams(hp: Hyperparams): void {
    this.hp = { ...hp };
  }

  startEpisode(seed?: number): void {
    if (seed !== undefined) {
      this.rng = new SeededRNG(seed + 17);
    }
    this.pendingTransition = null;
    this.episodeTdSum = 0;
    this.episodeSteps = 0;
    if (this.envId === 'bandit') {
      this.resetBanditMemory();
    }
  }

  selectAction(obs: number[], evalMode = false): number {
    const eps = evalMode ? (this.envId === 'bandit' ? Math.min(0.12, this.epsilon) : 0) : this.epsilon;
    if (this.envId === 'bandit') {
      if (this.rng.next() < eps) {
        return this.rng.int(0, this.actionCount);
      }
      return argmax(this.banditValues, this.rng);
    }

    const key = discretizeObs(this.envId, obs);
    const q = this.getQ(key);
    if (this.rng.next() < eps) {
      return this.rng.int(0, this.actionCount);
    }
    return argmax(q, this.rng);
  }

  getActionProbs(obs: number[]): number[] {
    if (this.envId === 'bandit') {
      return softmax(this.banditValues.map((v) => v * 5));
    }
    const q = this.getQ(discretizeObs(this.envId, obs));
    return softmax(q.map((v) => v * 2));
  }

  observeStep(
    obs: number[],
    action: number,
    reward: number,
    nextObs: number[],
    done: boolean
  ): number {
    this.episodeSteps += 1;

    if (this.envId === 'bandit') {
      this.banditCounts[action] += 1;
      const alpha = Math.max(this.hp.learningRate, 1 / this.banditCounts[action]);
      const td = reward - this.banditValues[action];
      this.banditValues[action] += alpha * td;
      this.episodeTdSum += Math.abs(td);
      return Math.abs(td);
    }

    const key = discretizeObs(this.envId, obs);
    const nextKey = discretizeObs(this.envId, nextObs);
    const q = this.getQ(key);
    const nextQ = this.getQ(nextKey);

    if (this.algoId === 'q_learning') {
      const target = done ? reward : reward + this.hp.discountFactor * Math.max(...nextQ);
      const td = target - q[action];
      q[action] += this.hp.learningRate * td;
      this.episodeTdSum += Math.abs(td);
      return Math.abs(td);
    } else {
      // SARSA on-policy backup
      let tdError = 0;
      if (this.pendingTransition) {
        const prev = this.pendingTransition;
        const prevQ = this.getQ(prev.key);
        const target = prev.reward + this.hp.discountFactor * q[action];
        const td = target - prevQ[prev.action];
        prevQ[prev.action] += this.hp.learningRate * td;
        tdError = Math.abs(td);
        this.episodeTdSum += tdError;
      }
      if (done) {
        const td = reward - q[action];
        q[action] += this.hp.learningRate * td;
        tdError = Math.abs(td);
        this.episodeTdSum += tdError;
        this.pendingTransition = null;
      } else {
        this.pendingTransition = { key, action, reward, nextKey, done };
      }
      return tdError;
    }
  }

  endEpisode(): number {
    this.epsilon = Math.max(this.hp.minEpsilon, this.epsilon * this.hp.epsilonDecay);
    return this.episodeSteps > 0 ? this.episodeTdSum / this.episodeSteps : 0;
  }

  getGridValueMap(layout: GridLayout): Record<string, GridHeatmapCell> {
    const map: Record<string, GridHeatmapCell> = {};
    for (let r = 0; r < layout.rows; r++) {
      for (let c = 0; c < layout.cols; c++) {
        const key = `${r},${c}`;
        const q = this.qTable[key];
        if (q) {
          let bestA = 0;
          let bestV = q[0];
          for (let a = 1; a < q.length; a++) {
            if (q[a] > bestV) {
              bestV = q[a];
              bestA = a;
            }
          }
          map[key] = { value: bestV, bestAction: bestA };
        }
      }
    }
    return map;
  }

  serialize(): SerializedAgent {
    return {
      algoId: this.algoId,
      envId: this.envId,
      state: {
        epsilon: this.epsilon,
        qTable: this.qTable,
      },
    };
  }

  loadState(state: Record<string, unknown>): void {
    if (typeof state.epsilon === 'number') this.epsilon = state.epsilon;
    if (state.qTable && typeof state.qTable === 'object') {
      this.qTable = JSON.parse(JSON.stringify(state.qTable)) as Record<string, number[]>;
    }
  }
}

/**
 * 2. REINFORCE Policy Gradient Agent (Linear + Nonlinear Basis Softmax Policy)
 */
export class ReinforceAgent implements RLAgent {
  readonly algoId: AlgoId = 'reinforce';
  readonly envId: EnvId;
  private actionCount: number;
  private featDim: number;
  private hp: Hyperparams;
  private rng: SeededRNG;
  private weights: number[][]; // [actionCount][featDim]
  private baseline = 0;
  private trajectory: { feat: number[]; action: number; probs: number[]; reward: number }[] = [];
  private banditPrefs: number[] = [];
  private banditAvgReward = 0;
  private banditStep = 0;

  constructor(envId: EnvId, hp: Hyperparams) {
    this.envId = envId;
    this.actionCount = ENV_CATALOG[envId].actionNames.length;
    this.hp = { ...hp };
    this.rng = new SeededRNG(hp.seed + 307);
    this.featDim = this.computeFeatureDim();
    this.weights = Array.from({ length: this.actionCount }, () =>
      Array.from({ length: this.featDim }, () => this.rng.gaussian(0, 0.08))
    );
    this.banditPrefs = new Array(this.actionCount).fill(0);
  }

  private computeFeatureDim(): number {
    if (this.envId === 'gridworld') return 64; // one-hot 8x8 state
    if (this.envId === 'cartpole') return 11; // bias + 4 linear + 4 squares + 2 cross terms
    if (this.envId === 'lander') return 14; // bias + 6 linear + 6 squares + x*vx
    return 8;
  }

  private extractFeatures(obs: number[]): number[] {
    if (this.envId === 'gridworld') {
      const f = new Array(64).fill(0);
      const r = Math.max(0, Math.min(7, Math.round(obs[0] * 7)));
      const c = Math.max(0, Math.min(7, Math.round(obs[1] * 7)));
      f[r * 8 + c] = 1;
      return f;
    }
    if (this.envId === 'cartpole') {
      const [x, xd, th, thd] = obs;
      return [1, x, xd, th, thd, x * x, xd * xd, th * th, thd * thd, x * th, th * thd];
    }
    if (this.envId === 'lander') {
      const [dx, y, vx, vy, ang, om] = obs;
      return [
        1,
        dx,
        y,
        vx,
        vy,
        ang,
        om,
        dx * dx,
        y * y,
        vx * vx,
        vy * vy,
        ang * ang,
        dx * vx,
        ang * om,
      ];
    }
    return obs;
  }

  getEpsilon(): number {
    return 0;
  }

  updateHyperparams(hp: Hyperparams): void {
    this.hp = { ...hp };
  }

  startEpisode(seed?: number): void {
    if (seed !== undefined) this.rng = new SeededRNG(seed + 53);
    this.trajectory = [];
    if (this.envId === 'bandit') {
      this.banditPrefs = new Array(this.actionCount).fill(0);
      this.banditAvgReward = 0;
      this.banditStep = 0;
    }
  }

  getActionProbs(obs: number[]): number[] {
    if (this.envId === 'bandit') {
      return softmax(this.banditPrefs);
    }
    const feat = this.extractFeatures(obs);
    const logits = this.weights.map((row) => {
      let sum = 0;
      for (let i = 0; i < feat.length; i++) sum += row[i] * feat[i];
      return sum;
    });
    return softmax(logits);
  }

  selectAction(obs: number[], evalMode = false): number {
    const probs = this.getActionProbs(obs);
    if (evalMode && this.envId !== 'bandit') {
      return argmax(probs, this.rng);
    }
    const r = this.rng.next();
    let acc = 0;
    for (let i = 0; i < probs.length; i++) {
      acc += probs[i];
      if (r <= acc) return i;
    }
    return probs.length - 1;
  }

  observeStep(obs: number[], action: number, reward: number): number {
    if (this.envId === 'bandit') {
      this.banditStep += 1;
      const probs = softmax(this.banditPrefs);
      this.banditAvgReward += (reward - this.banditAvgReward) / this.banditStep;
      const adv = reward - this.banditAvgReward;
      const lr = Math.max(0.05, this.hp.learningRate * 1.4);
      for (let a = 0; a < this.actionCount; a++) {
        const indicator = a === action ? 1 : 0;
        this.banditPrefs[a] += lr * adv * (indicator - probs[a]);
      }
      return -Math.log(Math.max(1e-6, probs[action])) * Math.abs(adv);
    }

    const feat = this.extractFeatures(obs);
    const probs = this.getActionProbs(obs);
    this.trajectory.push({ feat, action, probs, reward });
    return 0;
  }

  endEpisode(totalReward: number): number {
    if (this.envId === 'bandit') {
      const probs = softmax(this.banditPrefs);
      // Policy entropy
      return -probs.reduce((acc, p) => acc + (p > 1e-8 ? p * Math.log(p) : 0), 0);
    }

    const T = this.trajectory.length;
    if (T === 0) return 0;

    const returns = new Array<number>(T);
    let G = 0;
    for (let t = T - 1; t >= 0; t--) {
      G = this.trajectory[t].reward + this.hp.discountFactor * G;
      returns[t] = G;
    }

    const meanG = returns.reduce((a, b) => a + b, 0) / T;
    const stdG =
      Math.sqrt(returns.reduce((acc, v) => acc + (v - meanG) ** 2, 0) / T) + 1e-6;

    this.baseline = 0.9 * this.baseline + 0.1 * totalReward;
    const lr = this.hp.learningRate * (this.envId === 'gridworld' ? 0.35 : 0.18);

    let entropySum = 0;
    for (let t = 0; t < T; t++) {
      const { feat, action, probs } = this.trajectory[t];
      const adv = Math.max(-3, Math.min(3, (returns[t] - meanG) / stdG));
      for (let a = 0; a < this.actionCount; a++) {
        const gradFactor = ((a === action ? 1 : 0) - probs[a]) * adv;
        const row = this.weights[a];
        for (let i = 0; i < feat.length; i++) {
          if (feat[i] !== 0) {
            row[i] = Math.max(-8, Math.min(8, row[i] + lr * gradFactor * feat[i]));
          }
        }
      }
      entropySum += -probs.reduce((acc, p) => acc + (p > 1e-8 ? p * Math.log(p) : 0), 0);
    }

    this.trajectory = [];
    return entropySum / T;
  }

  getGridValueMap(layout: GridLayout): Record<string, GridHeatmapCell> {
    const map: Record<string, GridHeatmapCell> = {};
    for (let r = 0; r < layout.rows; r++) {
      for (let c = 0; c < layout.cols; c++) {
        const idx = r * 8 + c;
        const logits = this.weights.map((row) => row[idx]);
        const probs = softmax(logits);
        let bestA = 0;
        for (let a = 1; a < probs.length; a++) {
          if (probs[a] > probs[bestA]) bestA = a;
        }
        // Confidence scaled to -1..10 range for consistent color mapping
        map[`${r},${c}`] = { value: (probs[bestA] - 0.25) * 12, bestAction: bestA };
      }
    }
    return map;
  }

  serialize(): SerializedAgent {
    return {
      algoId: this.algoId,
      envId: this.envId,
      state: {
        weights: this.weights,
        baseline: this.baseline,
      },
    };
  }

  loadState(state: Record<string, unknown>): void {
    if (Array.isArray(state.weights)) {
      this.weights = JSON.parse(JSON.stringify(state.weights)) as number[][];
    }
    if (typeof state.baseline === 'number') {
      this.baseline = state.baseline;
    }
  }
}

/**
 * 3. Neuroevolution (Evolution Strategies / Genetic 2-Layer MLP Policy)
 */
interface MLPGenome {
  w1: number[]; // hidden * inDim
  b1: number[]; // hidden
  w2: number[]; // outDim * hidden
  b2: number[]; // outDim
  fitness: number;
}

export class NeuroEvoAgent implements RLAgent {
  readonly algoId: AlgoId = 'neuroevo';
  readonly envId: EnvId;
  private inDim: number;
  private hidden = 10;
  private outDim: number;
  private hp: Hyperparams;
  private rng: SeededRNG;

  private population: MLPGenome[] = [];
  private activeIdx = 0;
  private champion: MLPGenome;
  private generation = 0;
  private lastGenSpread = 0;

  constructor(envId: EnvId, hp: Hyperparams) {
    this.envId = envId;
    this.inDim = envId === 'cartpole' ? 4 : envId === 'lander' ? 6 : 8;
    this.outDim = ENV_CATALOG[envId].actionNames.length;
    this.hp = { ...hp };
    this.rng = new SeededRNG(hp.seed + 709);

    const popSize = Math.max(8, hp.populationSize || 16);
    this.population = Array.from({ length: popSize }, () => this.randomGenome(0.6));
    this.champion = this.cloneGenome(this.population[0]);
    this.champion.fitness = -Infinity;
  }

  private randomGenome(scale: number): MLPGenome {
    return {
      w1: Array.from({ length: this.hidden * this.inDim }, () => this.rng.gaussian(0, scale)),
      b1: Array.from({ length: this.hidden }, () => this.rng.gaussian(0, scale * 0.4)),
      w2: Array.from({ length: this.outDim * this.hidden }, () => this.rng.gaussian(0, scale)),
      b2: Array.from({ length: this.outDim }, () => this.rng.gaussian(0, scale * 0.4)),
      fitness: -Infinity,
    };
  }

  private cloneGenome(g: MLPGenome): MLPGenome {
    return {
      w1: [...g.w1],
      b1: [...g.b1],
      w2: [...g.w2],
      b2: [...g.b2],
      fitness: g.fitness,
    };
  }

  private mutateGenome(parent: MLPGenome, std: number): MLPGenome {
    return {
      w1: parent.w1.map((v) => v + this.rng.gaussian(0, std)),
      b1: parent.b1.map((v) => v + this.rng.gaussian(0, std * 0.6)),
      w2: parent.w2.map((v) => v + this.rng.gaussian(0, std)),
      b2: parent.b2.map((v) => v + this.rng.gaussian(0, std * 0.6)),
      fitness: -Infinity,
    };
  }

  private forward(g: MLPGenome, obs: number[]): number[] {
    const h = new Array<number>(this.hidden);
    for (let j = 0; j < this.hidden; j++) {
      let sum = g.b1[j];
      const offset = j * this.inDim;
      for (let i = 0; i < this.inDim; i++) {
        sum += g.w1[offset + i] * (obs[i] ?? 0);
      }
      h[j] = Math.tanh(sum);
    }
    const out = new Array<number>(this.outDim);
    for (let k = 0; k < this.outDim; k++) {
      let sum = g.b2[k];
      const offset = k * this.hidden;
      for (let j = 0; j < this.hidden; j++) {
        sum += g.w2[offset + j] * h[j];
      }
      out[k] = sum;
    }
    return out;
  }

  getEpsilon(): number {
    return Math.max(0.02, this.hp.mutationStd * Math.pow(0.97, this.generation));
  }

  updateHyperparams(hp: Hyperparams): void {
    this.hp = { ...hp };
  }

  startEpisode(): void {
    // Active candidate index advances after endEpisode
  }

  getActionProbs(obs: number[]): number[] {
    const g = this.champion.fitness > -Infinity ? this.champion : this.population[this.activeIdx];
    return softmax(this.forward(g, obs));
  }

  selectAction(obs: number[], evalMode = false): number {
    const g =
      evalMode && this.champion.fitness > -Infinity
        ? this.champion
        : this.population[this.activeIdx];
    const logits = this.forward(g, obs);
    return argmax(logits, this.rng);
  }

  observeStep(): number {
    return 0;
  }

  endEpisode(totalReward: number): number {
    const current = this.population[this.activeIdx];
    current.fitness = totalReward;
    if (totalReward >= this.champion.fitness) {
      this.champion = this.cloneGenome(current);
    }

    this.activeIdx += 1;
    if (this.activeIdx >= this.population.length) {
      this.evolveGeneration();
      this.activeIdx = 0;
    }
    return this.lastGenSpread;
  }

  private evolveGeneration(): void {
    this.generation += 1;
    const sorted = [...this.population].sort((a, b) => b.fitness - a.fitness);
    const topFit = sorted[0].fitness;
    const lowFit = sorted[sorted.length - 1].fitness;
    this.lastGenSpread = Math.abs(topFit - lowFit);

    const eliteCount = Math.max(3, Math.floor(this.population.length * 0.25));
    const elites = sorted.slice(0, eliteCount);
    const std = this.getEpsilon();

    const nextPop: MLPGenome[] = [this.cloneGenome(this.champion), this.cloneGenome(elites[0])];
    while (nextPop.length < this.population.length) {
      const parent = elites[this.rng.int(0, elites.length)];
      nextPop.push(this.mutateGenome(parent, std));
    }
    this.population = nextPop;
  }

  serialize(): SerializedAgent {
    return {
      algoId: this.algoId,
      envId: this.envId,
      state: {
        champion: this.champion,
        generation: this.generation,
        population: this.population.slice(0, 8),
      },
    };
  }

  loadState(state: Record<string, unknown>): void {
    if (state.champion && typeof state.champion === 'object') {
      this.champion = JSON.parse(JSON.stringify(state.champion)) as MLPGenome;
    }
    if (typeof state.generation === 'number') {
      this.generation = state.generation;
    }
    if (Array.isArray(state.population) && state.population.length > 0) {
      const loaded = JSON.parse(JSON.stringify(state.population)) as MLPGenome[];
      const popSize = Math.max(8, this.hp.populationSize || 16);
      this.population = [...loaded];
      while (this.population.length < popSize) {
        this.population.push(this.mutateGenome(this.champion, this.getEpsilon()));
      }
    }
  }
}

/**
 * 4. Bandit Specialized Agents (UCB1 & Thompson Sampling)
 */
export class BanditAgent implements RLAgent {
  readonly algoId: 'ucb1' | 'thompson';
  readonly envId: EnvId = 'bandit';
  private hp: Hyperparams;
  private rng: SeededRNG;
  private counts = new Array(8).fill(0);
  private means = new Array(8).fill(0);
  private sqSums = new Array(8).fill(0);
  private totalSteps = 0;

  constructor(algoId: 'ucb1' | 'thompson', hp: Hyperparams) {
    this.algoId = algoId;
    this.hp = { ...hp };
    this.rng = new SeededRNG(hp.seed + 911);
  }

  getEpsilon(): number {
    return this.algoId === 'ucb1' ? this.hp.ucbC : 0;
  }

  updateHyperparams(hp: Hyperparams): void {
    this.hp = { ...hp };
  }

  startEpisode(seed?: number): void {
    if (seed !== undefined) this.rng = new SeededRNG(seed + 41);
    this.counts = new Array(8).fill(0);
    this.means = new Array(8).fill(0);
    this.sqSums = new Array(8).fill(0);
    this.totalSteps = 0;
  }

  selectAction(): number {
    for (let a = 0; a < 8; a++) {
      if (this.counts[a] === 0) return a;
    }
    if (this.algoId === 'ucb1') {
      const scores = this.means.map(
        (m, a) => m + this.hp.ucbC * Math.sqrt(Math.log(this.totalSteps + 1) / this.counts[a])
      );
      return argmax(scores, this.rng);
    } else {
      // Thompson Sampling with empirical Gaussian posterior
      const samples = this.means.map((m, a) => {
        const n = this.counts[a];
        const postStd = Math.sqrt(0.18 / (n + 0.5));
        return this.rng.gaussian(m, postStd);
      });
      return argmax(samples, this.rng);
    }
  }

  observeStep(_obs: number[], action: number, reward: number): number {
    this.totalSteps += 1;
    const prevMean = this.means[action];
    this.counts[action] += 1;
    const n = this.counts[action];
    this.means[action] = prevMean + (reward - prevMean) / n;
    this.sqSums[action] += (reward - prevMean) * (reward - this.means[action]);
    return Math.abs(reward - prevMean);
  }

  endEpisode(): number {
    const avgStd =
      this.counts.reduce((acc, n) => acc + 1 / Math.sqrt(Math.max(1, n)), 0) / 8;
    return avgStd;
  }

  serialize(): SerializedAgent {
    return {
      algoId: this.algoId,
      envId: 'bandit',
      state: { ucbC: this.hp.ucbC },
    };
  }
}

/**
 * 5. Reference Baselines: Uniform Random & Domain Heuristic
 */
export class BaselineAgent implements RLAgent {
  readonly algoId: 'random' | 'heuristic';
  readonly envId: EnvId;
  private actionCount: number;
  private rng: SeededRNG;
  private gridLayout: GridLayout;
  private banditCounts = new Array(8).fill(0);
  private banditMeans = new Array(8).fill(1.0);

  constructor(
    algoId: 'random' | 'heuristic',
    envId: EnvId,
    seed = 42,
    gridLayout: GridLayout = DEFAULT_GRID_LAYOUT
  ) {
    this.algoId = algoId;
    this.envId = envId;
    this.actionCount = ENV_CATALOG[envId].actionNames.length;
    this.rng = new SeededRNG(seed + 13);
    this.gridLayout = gridLayout;
  }

  setGridLayout(layout: GridLayout): void {
    this.gridLayout = layout;
  }

  getEpsilon(): number {
    return this.algoId === 'random' ? 1 : 0;
  }

  updateHyperparams(): void {}

  startEpisode(seed?: number): void {
    if (seed !== undefined) this.rng = new SeededRNG(seed + 29);
    this.banditCounts = new Array(8).fill(0);
    this.banditMeans = new Array(8).fill(1.0);
  }

  selectAction(obs: number[]): number {
    if (this.algoId === 'random') {
      return this.rng.int(0, this.actionCount);
    }

    // Domain-specific engineered heuristic controllers
    if (this.envId === 'cartpole') {
      const [x, xDot, theta, thetaDot] = obs;
      const control = theta * 3.4 + thetaDot * 1.15 + x * 0.45 + xDot * 0.35;
      return control > 0 ? 1 : 0;
    }

    if (this.envId === 'gridworld') {
      const r = Math.max(0, Math.min(7, Math.round(obs[0] * 7)));
      const c = Math.max(0, Math.min(7, Math.round(obs[1] * 7)));
      return this.bfsNextAction(r, c);
    }

    if (this.envId === 'lander') {
      const [dx, y, vx, vy, angle, omega] = obs;
      const targetAngle = Math.max(-0.28, Math.min(0.28, -dx * 0.65 - vx * 0.45));
      const angleErr = targetAngle - angle - omega * 0.25;
      if (angleErr < -0.09) return 1; // Left RCS
      if (angleErr > 0.09) return 3; // Right RCS
      const targetVy = y > 0.25 ? -0.45 : -0.18;
      if (vy < targetVy) return 2; // Main Thrust
      return 0; // Coast
    }

    // Bandit optimistic greedy baseline
    return argmax(this.banditMeans, this.rng);
  }

  private bfsNextAction(startR: number, startC: number): number {
    const { rows, cols, goal, walls, hazards } = this.gridLayout;
    const blocked = new Set([...walls, ...hazards]);
    const queue: [number, number, number][] = [];
    const visited = new Set<string>([`${startR},${startC}`]);
    const deltas: [number, number][] = [
      [-1, 0],
      [0, 1],
      [1, 0],
      [0, -1],
    ];

    for (let a = 0; a < 4; a++) {
      const nr = startR + deltas[a][0];
      const nc = startC + deltas[a][1];
      const key = `${nr},${nc}`;
      if (nr >= 0 && nr < rows && nc >= 0 && nc < cols && !blocked.has(key)) {
        if (nr === goal[0] && nc === goal[1]) return a;
        visited.add(key);
        queue.push([nr, nc, a]);
      }
    }

    while (queue.length > 0) {
      const [r, c, firstAction] = queue.shift()!;
      for (let a = 0; a < 4; a++) {
        const nr = r + deltas[a][0];
        const nc = c + deltas[a][1];
        const key = `${nr},${nc}`;
        if (nr >= 0 && nr < rows && nc >= 0 && nc < cols && !blocked.has(key) && !visited.has(key)) {
          if (nr === goal[0] && nc === goal[1]) return firstAction;
          visited.add(key);
          queue.push([nr, nc, firstAction]);
        }
      }
    }
    return 0;
  }

  observeStep(_obs: number[], action: number, reward: number): number {
    if (this.envId === 'bandit') {
      this.banditCounts[action] += 1;
      const n = this.banditCounts[action];
      this.banditMeans[action] += (reward - this.banditMeans[action]) / n;
    }
    return 0;
  }

  endEpisode(): number {
    return 0;
  }

  serialize(): SerializedAgent {
    return {
      algoId: this.algoId,
      envId: this.envId,
      state: {},
    };
  }
}

export function createAgent(
  algoId: AlgoId,
  envId: EnvId,
  hp: Hyperparams,
  gridLayout?: GridLayout
): RLAgent {
  switch (algoId) {
    case 'q_learning':
      return new TabularTDAgent('q_learning', envId, hp);
    case 'sarsa':
      return new TabularTDAgent('sarsa', envId, hp);
    case 'reinforce':
      return new ReinforceAgent(envId, hp);
    case 'neuroevo':
      return new NeuroEvoAgent(envId, hp);
    case 'ucb1':
      return new BanditAgent('ucb1', hp);
    case 'thompson':
      return new BanditAgent('thompson', hp);
    case 'heuristic':
      return new BaselineAgent('heuristic', envId, hp.seed, gridLayout);
    case 'random':
      return new BaselineAgent('random', envId, hp.seed, gridLayout);
  }
}

export function deserializeAgent(
  serialized: SerializedAgent,
  hp: Hyperparams,
  gridLayout?: GridLayout
): RLAgent {
  const agent = createAgent(serialized.algoId, serialized.envId, hp, gridLayout);
  if (agent instanceof TabularTDAgent) {
    agent.loadState(serialized.state);
  } else if (agent instanceof ReinforceAgent) {
    agent.loadState(serialized.state);
  } else if (agent instanceof NeuroEvoAgent) {
    agent.loadState(serialized.state);
  }
  return agent;
}
