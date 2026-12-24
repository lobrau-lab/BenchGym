import { DEFAULT_GRID_LAYOUT, ENV_CATALOG } from './environments';
import { SeededRNG } from './rng';
import {
  AgentDiagnostics,
  AlgoId,
  EnvId,
  GridLayout,
  Hyperparams,
  SerializedAgent,
} from './types';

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
  ): number;
  endEpisode(totalReward: number): number;
  updateHyperparams(hp: Hyperparams): void;
  serialize(): SerializedAgent;
  getGridValueMap?(layout: GridLayout): Record<string, GridHeatmapCell>;
  getDiagnostics(obs: number[]): AgentDiagnostics;
}

function getObsDim(envId: EnvId): number {
  switch (envId) {
    case 'cartpole':
      return 4;
    case 'gridworld':
      return 6;
    case 'lander':
      return 6;
    case 'mountaincar':
      return 3;
    case 'pendulum':
      return 3;
    case 'bandit':
      return 8;
  }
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
  if (envId === 'mountaincar') {
    const p = Math.max(-6, Math.min(6, Math.round(obs[0] * 6)));
    const v = Math.max(-5, Math.min(5, Math.round(obs[1] * 5)));
    return `${p}|${v}`;
  }
  if (envId === 'pendulum') {
    const ca = Math.max(-4, Math.min(4, Math.round(obs[0] * 4)));
    const sa = Math.max(-4, Math.min(4, Math.round(obs[1] * 4)));
    const om = Math.max(-4, Math.min(4, Math.round(obs[2] * 4)));
    return `${ca}|${sa}|${om}`;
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
  if (logits.length === 0) return [];
  const maxL = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(Math.max(-30, Math.min(30, v - maxL))));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

function clip(v: number, lim = 2.0): number {
  return Math.max(-lim, Math.min(lim, v));
}

/**
 * 1. Deep Q-Network (DQN) with Experience Replay & Target Network
 */
interface ReplayTransition {
  obs: number[];
  action: number;
  reward: number;
  nextObs: number[];
  done: boolean;
}

interface QNetWeights {
  w1: number[]; // hidden * inDim
  b1: number[]; // hidden
  w2: number[]; // outDim * hidden
  b2: number[]; // outDim
}

export class DQNAgent implements RLAgent {
  readonly algoId: AlgoId = 'dqn';
  readonly envId: EnvId;
  private inDim: number;
  private hidden = 16;
  private outDim: number;
  private hp: Hyperparams;
  private epsilon: number;
  private rng: SeededRNG;

  private online: QNetWeights;
  private target: QNetWeights;
  private buffer: ReplayTransition[] = [];
  private bufferHead = 0;
  private readonly bufferCap = 1200;
  private totalUpdates = 0;
  private epLossSum = 0;
  private epLossCount = 0;

  constructor(envId: EnvId, hp: Hyperparams) {
    this.envId = envId;
    this.inDim = getObsDim(envId);
    this.outDim = ENV_CATALOG[envId].actionNames.length;
    this.hp = { ...hp };
    this.epsilon = hp.epsilon;
    this.rng = new SeededRNG(hp.seed + 131);
    this.online = this.initWeights();
    this.target = this.cloneWeights(this.online);
  }

  private initWeights(): QNetWeights {
    const s1 = Math.sqrt(1 / this.inDim);
    const s2 = Math.sqrt(1 / this.hidden);
    return {
      w1: Array.from({ length: this.hidden * this.inDim }, () => this.rng.gaussian(0, s1)),
      b1: new Array(this.hidden).fill(0),
      w2: Array.from({ length: this.outDim * this.hidden }, () => this.rng.gaussian(0, s2)),
      b2: new Array(this.outDim).fill(0),
    };
  }

  private cloneWeights(w: QNetWeights): QNetWeights {
    return { w1: [...w.w1], b1: [...w.b1], w2: [...w.w2], b2: [...w.b2] };
  }

  private forward(net: QNetWeights, obs: number[]): { h: number[]; q: number[] } {
    const h = new Array<number>(this.hidden);
    for (let j = 0; j < this.hidden; j++) {
      let sum = net.b1[j];
      const off = j * this.inDim;
      for (let i = 0; i < this.inDim; i++) {
        sum += net.w1[off + i] * (obs[i] ?? 0);
      }
      h[j] = Math.tanh(sum);
    }
    const q = new Array<number>(this.outDim);
    for (let k = 0; k < this.outDim; k++) {
      let sum = net.b2[k];
      const off = k * this.hidden;
      for (let j = 0; j < this.hidden; j++) {
        sum += net.w2[off + j] * h[j];
      }
      q[k] = sum;
    }
    return { h, q };
  }

  getEpsilon(): number {
    return this.epsilon;
  }

  updateHyperparams(hp: Hyperparams): void {
    this.hp = { ...hp };
  }

  startEpisode(seed?: number): void {
    if (seed !== undefined) this.rng = new SeededRNG(seed + 139);
    this.epLossSum = 0;
    this.epLossCount = 0;
  }

  selectAction(obs: number[], evalMode = false): number {
    const eps = evalMode ? 0 : this.epsilon;
    if (this.rng.next() < eps) {
      return this.rng.int(0, this.outDim);
    }
    const { q } = this.forward(this.online, obs);
    return argmax(q, this.rng);
  }

  observeStep(
    obs: number[],
    action: number,
    reward: number,
    nextObs: number[],
    done: boolean
  ): number {
    const item: ReplayTransition = {
      obs: [...obs],
      action,
      reward,
      nextObs: [...nextObs],
      done,
    };
    if (this.buffer.length < this.bufferCap) {
      this.buffer.push(item);
    } else {
      this.buffer[this.bufferHead] = item;
      this.bufferHead = (this.bufferHead + 1) % this.bufferCap;
    }

    const batchSize = Math.min(this.buffer.length, Math.max(8, this.hp.replayBatchSize || 16));
    if (this.buffer.length < 16) return 0;

    // Scale learning rate appropriately for neural network stability
    const lr = Math.min(0.035, Math.max(0.002, this.hp.learningRate * 0.08)) / batchSize;

    const dw1 = new Array<number>(this.online.w1.length).fill(0);
    const db1 = new Array<number>(this.online.b1.length).fill(0);
    const dw2 = new Array<number>(this.online.w2.length).fill(0);
    const db2 = new Array<number>(this.online.b2.length).fill(0);

    let batchLoss = 0;
    for (let b = 0; b < batchSize; b++) {
      const tr = this.buffer[this.rng.int(0, this.buffer.length)];
      const { h, q } = this.forward(this.online, tr.obs);
      const { q: nextQ } = this.forward(this.target, tr.nextObs);
      const maxNextQ = Math.max(...nextQ);
      const yTarget = tr.done ? tr.reward : tr.reward + this.hp.discountFactor * maxNextQ;
      const tdErr = clip(yTarget - q[tr.action], 4.0);
      batchLoss += Math.abs(tdErr);

      // Output layer gradient for selected action
      const outOff = tr.action * this.hidden;
      db2[tr.action] += tdErr;
      for (let j = 0; j < this.hidden; j++) {
        dw2[outOff + j] += tdErr * h[j];
        const dh = tdErr * this.online.w2[outOff + j] * (1 - h[j] * h[j]);
        db1[j] += dh;
        const inOff = j * this.inDim;
        for (let i = 0; i < this.inDim; i++) {
          dw1[inOff + i] += dh * (tr.obs[i] ?? 0);
        }
      }
    }

    // Apply clipped gradient step
    for (let i = 0; i < this.online.w1.length; i++) {
      this.online.w1[i] = clip(this.online.w1[i] + lr * dw1[i], 6);
    }
    for (let j = 0; j < this.online.b1.length; j++) {
      this.online.b1[j] = clip(this.online.b1[j] + lr * db1[j], 6);
    }
    for (let i = 0; i < this.online.w2.length; i++) {
      this.online.w2[i] = clip(this.online.w2[i] + lr * dw2[i], 6);
    }
    for (let k = 0; k < this.online.b2.length; k++) {
      this.online.b2[k] = clip(this.online.b2[k] + lr * db2[k], 6);
    }

    this.totalUpdates += 1;
    if (this.totalUpdates % 40 === 0) {
      this.target = this.cloneWeights(this.online);
    }

    const avgLoss = batchLoss / batchSize;
    this.epLossSum += avgLoss;
    this.epLossCount += 1;
    return avgLoss;
  }

  endEpisode(): number {
    this.epsilon = Math.max(this.hp.minEpsilon, this.epsilon * this.hp.epsilonDecay);
    return this.epLossCount > 0 ? this.epLossSum / this.epLossCount : 0;
  }

  getDiagnostics(obs: number[]): AgentDiagnostics {
    const { q } = this.forward(this.online, obs);
    const maxQ = Math.max(...q);
    return {
      actionProbs: softmax(q.map((v) => v * 1.5)),
      qValues: q,
      valueEstimate: maxQ,
      bufferFillPct: (this.buffer.length / this.bufferCap) * 100,
    };
  }

  getGridValueMap(layout: GridLayout): Record<string, GridHeatmapCell> {
    const map: Record<string, GridHeatmapCell> = {};
    for (let r = 0; r < layout.rows; r++) {
      for (let c = 0; c < layout.cols; c++) {
        const obs = [
          r / (layout.rows - 1),
          c / (layout.cols - 1),
          (layout.goal[0] - r) / layout.rows,
          (layout.goal[1] - c) / layout.cols,
          0,
          0,
        ];
        const { q } = this.forward(this.online, obs);
        let bestA = 0;
        for (let a = 1; a < q.length; a++) {
          if (q[a] > q[bestA]) bestA = a;
        }
        map[`${r},${c}`] = { value: q[bestA], bestAction: bestA };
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
        online: this.online,
        target: this.target,
      },
    };
  }

  loadState(state: Record<string, unknown>): void {
    if (typeof state.epsilon === 'number') this.epsilon = state.epsilon;
    if (state.online && typeof state.online === 'object') {
      this.online = JSON.parse(JSON.stringify(state.online)) as QNetWeights;
    }
    if (state.target && typeof state.target === 'object') {
      this.target = JSON.parse(JSON.stringify(state.target)) as QNetWeights;
    } else {
      this.target = this.cloneWeights(this.online);
    }
  }
}

/**
 * 2. Advantage Actor-Critic (A2C) Online Dual-Head Agent
 */
interface A2CWeights {
  w1: number[]; // hidden * inDim
  b1: number[]; // hidden
  wActor: number[]; // outDim * hidden
  bActor: number[]; // outDim
  wCritic: number[]; // hidden
  bCritic: number;
}

export class A2CAgent implements RLAgent {
  readonly algoId: AlgoId = 'a2c';
  readonly envId: EnvId;
  private inDim: number;
  private hidden = 16;
  private outDim: number;
  private hp: Hyperparams;
  private rng: SeededRNG;
  private net: A2CWeights;
  private epAdvSum = 0;
  private epSteps = 0;

  constructor(envId: EnvId, hp: Hyperparams) {
    this.envId = envId;
    this.inDim = getObsDim(envId);
    this.outDim = ENV_CATALOG[envId].actionNames.length;
    this.hp = { ...hp };
    this.rng = new SeededRNG(hp.seed + 227);
    const s1 = Math.sqrt(1 / this.inDim);
    const s2 = Math.sqrt(1 / this.hidden);
    this.net = {
      w1: Array.from({ length: this.hidden * this.inDim }, () => this.rng.gaussian(0, s1)),
      b1: new Array(this.hidden).fill(0),
      wActor: Array.from({ length: this.outDim * this.hidden }, () => this.rng.gaussian(0, s2 * 0.5)),
      bActor: new Array(this.outDim).fill(0),
      wCritic: Array.from({ length: this.hidden }, () => this.rng.gaussian(0, s2 * 0.5)),
      bCritic: 0,
    };
  }

  private forward(obs: number[]): { h: number[]; probs: number[]; value: number } {
    const h = new Array<number>(this.hidden);
    for (let j = 0; j < this.hidden; j++) {
      let sum = this.net.b1[j];
      const off = j * this.inDim;
      for (let i = 0; i < this.inDim; i++) {
        sum += this.net.w1[off + i] * (obs[i] ?? 0);
      }
      h[j] = Math.tanh(sum);
    }

    const logits = new Array<number>(this.outDim);
    for (let k = 0; k < this.outDim; k++) {
      let sum = this.net.bActor[k];
      const off = k * this.hidden;
      for (let j = 0; j < this.hidden; j++) {
        sum += this.net.wActor[off + j] * h[j];
      }
      logits[k] = sum;
    }

    let value = this.net.bCritic;
    for (let j = 0; j < this.hidden; j++) {
      value += this.net.wCritic[j] * h[j];
    }
    return { h, probs: softmax(logits), value };
  }

  getEpsilon(): number {
    return this.hp.entropyCoef ?? 0.02;
  }

  updateHyperparams(hp: Hyperparams): void {
    this.hp = { ...hp };
  }

  startEpisode(seed?: number): void {
    if (seed !== undefined) this.rng = new SeededRNG(seed + 233);
    this.epAdvSum = 0;
    this.epSteps = 0;
  }

  selectAction(obs: number[], evalMode = false): number {
    const { probs } = this.forward(obs);
    if (evalMode) return argmax(probs, this.rng);
    const r = this.rng.next();
    let acc = 0;
    for (let i = 0; i < probs.length; i++) {
      acc += probs[i];
      if (r <= acc) return i;
    }
    return probs.length - 1;
  }

  observeStep(
    obs: number[],
    action: number,
    reward: number,
    nextObs: number[],
    done: boolean
  ): number {
    const { h, probs, value } = this.forward(obs);
    const { value: nextValue } = this.forward(nextObs);
    const targetV = done ? reward : reward + this.hp.discountFactor * nextValue;
    const adv = clip(targetV - value, 3.0);

    const lrActor = Math.min(0.025, Math.max(0.001, this.hp.learningRate * 0.05));
    const lrCritic = lrActor * 1.8;
    const entCoef = this.hp.entropyCoef ?? 0.02;

    const dh = new Array<number>(this.hidden).fill(0);

    // Update critic head + accumulate shared hidden grad
    this.net.bCritic = clip(this.net.bCritic + lrCritic * adv, 30);
    for (let j = 0; j < this.hidden; j++) {
      dh[j] += adv * this.net.wCritic[j] * 0.5;
      this.net.wCritic[j] = clip(this.net.wCritic[j] + lrCritic * adv * h[j], 6);
    }

    // Update actor head with entropy regularization
    const entropy = -probs.reduce((acc, p) => acc + (p > 1e-8 ? p * Math.log(p) : 0), 0);
    for (let k = 0; k < this.outDim; k++) {
      const gradLogit =
        ((k === action ? 1 : 0) - probs[k]) * adv +
        entCoef * probs[k] * (-Math.log(Math.max(1e-6, probs[k])) - entropy);
      this.net.bActor[k] = clip(this.net.bActor[k] + lrActor * gradLogit, 6);
      const off = k * this.hidden;
      for (let j = 0; j < this.hidden; j++) {
        dh[j] += gradLogit * this.net.wActor[off + j];
        this.net.wActor[off + j] = clip(this.net.wActor[off + j] + lrActor * gradLogit * h[j], 6);
      }
    }

    // Backprop into shared trunk
    for (let j = 0; j < this.hidden; j++) {
      const dj = clip(dh[j] * (1 - h[j] * h[j]), 2.0);
      this.net.b1[j] = clip(this.net.b1[j] + lrActor * dj, 6);
      const off = j * this.inDim;
      for (let i = 0; i < this.inDim; i++) {
        this.net.w1[off + i] = clip(this.net.w1[off + i] + lrActor * dj * (obs[i] ?? 0), 6);
      }
    }

    this.epAdvSum += Math.abs(adv);
    this.epSteps += 1;
    return Math.abs(adv);
  }

  endEpisode(): number {
    return this.epSteps > 0 ? this.epAdvSum / this.epSteps : 0;
  }

  getDiagnostics(obs: number[]): AgentDiagnostics {
    const { probs, value } = this.forward(obs);
    return {
      actionProbs: probs,
      valueEstimate: value,
    };
  }

  getGridValueMap(layout: GridLayout): Record<string, GridHeatmapCell> {
    const map: Record<string, GridHeatmapCell> = {};
    for (let r = 0; r < layout.rows; r++) {
      for (let c = 0; c < layout.cols; c++) {
        const obs = [
          r / (layout.rows - 1),
          c / (layout.cols - 1),
          (layout.goal[0] - r) / layout.rows,
          (layout.goal[1] - c) / layout.cols,
          0,
          0,
        ];
        const { probs, value } = this.forward(obs);
        let bestA = 0;
        for (let a = 1; a < probs.length; a++) {
          if (probs[a] > probs[bestA]) bestA = a;
        }
        map[`${r},${c}`] = { value, bestAction: bestA };
      }
    }
    return map;
  }

  serialize(): SerializedAgent {
    return {
      algoId: this.algoId,
      envId: this.envId,
      state: { net: this.net },
    };
  }

  loadState(state: Record<string, unknown>): void {
    if (state.net && typeof state.net === 'object') {
      this.net = JSON.parse(JSON.stringify(state.net)) as A2CWeights;
    }
  }
}

/**
 * 3. Tabular Q-Learning & SARSA Agent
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

  getDiagnostics(obs: number[]): AgentDiagnostics {
    if (this.envId === 'bandit') {
      return {
        actionProbs: softmax(this.banditValues.map((v) => v * 5)),
        qValues: [...this.banditValues],
        valueEstimate: Math.max(...this.banditValues),
      };
    }
    const q = this.getQ(discretizeObs(this.envId, obs));
    return {
      actionProbs: softmax(q.map((v) => v * 2)),
      qValues: [...q],
      valueEstimate: Math.max(...q),
    };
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
 * 4. REINFORCE Policy Gradient Agent
 */
export class ReinforceAgent implements RLAgent {
  readonly algoId: AlgoId = 'reinforce';
  readonly envId: EnvId;
  private actionCount: number;
  private featDim: number;
  private hp: Hyperparams;
  private rng: SeededRNG;
  private weights: number[][];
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
    if (this.envId === 'gridworld') return 64;
    if (this.envId === 'cartpole') return 11;
    if (this.envId === 'lander') return 14;
    if (this.envId === 'mountaincar' || this.envId === 'pendulum') return 9;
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
    if (this.envId === 'mountaincar' || this.envId === 'pendulum') {
      const [a, b, c] = obs;
      return [1, a, b, c, a * a, b * b, c * c, a * b, b * c];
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

  getDiagnostics(obs: number[]): AgentDiagnostics {
    return {
      actionProbs: this.getActionProbs(obs),
      valueEstimate: this.baseline,
    };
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
 * 5. Neuroevolution (Evolution Strategies / Genetic 2-Layer MLP Policy)
 */
interface MLPGenome {
  w1: number[];
  b1: number[];
  w2: number[];
  b2: number[];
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
    this.inDim = getObsDim(envId);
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

  startEpisode(): void {}

  getDiagnostics(obs: number[]): AgentDiagnostics {
    const g = this.champion.fitness > -Infinity ? this.champion : this.population[this.activeIdx];
    const logits = this.forward(g, obs);
    return {
      actionProbs: softmax(logits),
      qValues: logits,
      valueEstimate: this.champion.fitness > -Infinity ? this.champion.fitness : undefined,
    };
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
 * 6. Bandit Specialized Agents (UCB1 & Thompson Sampling)
 */
export class BanditAgent implements RLAgent {
  readonly algoId: 'ucb1' | 'thompson';
  readonly envId: EnvId = 'bandit';
  private hp: Hyperparams;
  private rng: SeededRNG;
  private counts = new Array(8).fill(0);
  private means = new Array(8).fill(0);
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
      const samples = this.means.map((m, a) => {
        const n = this.counts[a];
        const postStd = Math.sqrt(0.18 / (n + 0.5));
        return this.rng.gaussian(m, postStd);
      });
      return argmax(samples, this.rng);
    }
  }

  getDiagnostics(): AgentDiagnostics {
    const scores = this.means.map((m, a) =>
      this.counts[a] > 0
        ? m + this.hp.ucbC * Math.sqrt(Math.log(this.totalSteps + 1) / this.counts[a])
        : 1.5
    );
    return {
      actionProbs: softmax(scores.map((s) => s * 4)),
      qValues: [...this.means],
      valueEstimate: Math.max(...this.means),
    };
  }

  observeStep(_obs: number[], action: number, reward: number): number {
    this.totalSteps += 1;
    const prevMean = this.means[action];
    this.counts[action] += 1;
    const n = this.counts[action];
    this.means[action] = prevMean + (reward - prevMean) / n;
    return Math.abs(reward - prevMean);
  }

  endEpisode(): number {
    return this.counts.reduce((acc, n) => acc + 1 / Math.sqrt(Math.max(1, n)), 0) / 8;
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
 * 7. Reference Baselines: Uniform Random & Domain Heuristic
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

  getEpsilon(): number {
    return this.algoId === 'random' ? 1 : 0;
  }

  updateHyperparams(): void {}

  startEpisode(seed?: number): void {
    if (seed !== undefined) this.rng = new SeededRNG(seed + 29);
    this.banditCounts = new Array(8).fill(0);
    this.banditMeans = new Array(8).fill(1.0);
  }

  getDiagnostics(obs: number[]): AgentDiagnostics {
    if (this.algoId === 'random') {
      return { actionProbs: new Array(this.actionCount).fill(1 / this.actionCount) };
    }
    const chosen = this.selectAction(obs);
    const probs = new Array(this.actionCount).fill(0);
    probs[chosen] = 1;
    return { actionProbs: probs };
  }

  selectAction(obs: number[]): number {
    if (this.algoId === 'random') {
      return this.rng.int(0, this.actionCount);
    }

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
      if (angleErr < -0.09) return 1;
      if (angleErr > 0.09) return 3;
      const targetVy = y > 0.25 ? -0.45 : -0.18;
      if (vy < targetVy) return 2;
      return 0;
    }

    if (this.envId === 'mountaincar') {
      // Energy-pumping controller: push in the direction of velocity
      const vel = obs[1] ?? 0;
      return vel >= 0 ? 2 : 0;
    }

    if (this.envId === 'pendulum') {
      // Swing-up energy pump when inverted, PD stabilizer when upright
      const cosT = obs[0] ?? -1;
      const sinT = obs[1] ?? 0;
      const omega = (obs[2] ?? 0) * 8;
      const angle = Math.atan2(sinT, cosT);
      if (cosT > 0.72) {
        const u = -8.5 * angle - 2.4 * omega;
        if (u < -1.2) return 0;
        if (u < -0.25) return 1;
        if (u > 1.2) return 4;
        if (u > 0.25) return 3;
        return 2;
      }
      // Pump energy in direction of angular motion
      return omega >= 0 ? 4 : 0;
    }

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
    case 'dqn':
      return new DQNAgent(envId, hp);
    case 'a2c':
      return new A2CAgent(envId, hp);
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
  if (agent instanceof DQNAgent) {
    agent.loadState(serialized.state);
  } else if (agent instanceof A2CAgent) {
    agent.loadState(serialized.state);
  } else if (agent instanceof TabularTDAgent) {
    agent.loadState(serialized.state);
  } else if (agent instanceof ReinforceAgent) {
    agent.loadState(serialized.state);
  } else if (agent instanceof NeuroEvoAgent) {
    agent.loadState(serialized.state);
  }
  return agent;
}
