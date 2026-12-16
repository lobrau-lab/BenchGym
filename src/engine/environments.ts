import { SeededRNG } from './rng';
import {
  AlgoMeta,
  EnvFrameState,
  EnvId,
  EnvMeta,
  EnvPerturbations,
  GridLayout,
  Hyperparams,
} from './types';

export const DEFAULT_GRID_LAYOUT: GridLayout = {
  rows: 8,
  cols: 8,
  start: [7, 0],
  goal: [0, 7],
  walls: ['1,2', '2,2', '3,2', '5,2', '5,3', '5,4', '2,5', '3,5', '4,5'],
  hazards: ['6,3', '6,4', '6,5', '1,5', '3,3'],
};

export const DEFAULT_PERTURBATIONS: EnvPerturbations = {
  obsNoise: 0,
  gravityScale: 1.0,
  windForce: 0,
};

export const DEFAULT_HYPERPARAMS: Hyperparams = {
  learningRate: 0.15,
  discountFactor: 0.96,
  epsilon: 0.35,
  epsilonDecay: 0.985,
  minEpsilon: 0.02,
  seed: 42,
  populationSize: 16,
  mutationStd: 0.28,
  ucbC: 1.4,
};

export const ENV_CATALOG: Record<EnvId, EnvMeta> = {
  cartpole: {
    id: 'cartpole',
    name: 'CartPole Balance',
    shortName: 'CartPole',
    domain: 'Classic Control',
    description:
      'Stabilize an inverted pendulum on a horizontal track by applying left or right impulse forces.',
    actionNames: ['Push Left', 'Push Right'],
    solvedThreshold: 195,
    maxSteps: 200,
    compatibleAlgos: ['neuroevo', 'q_learning', 'reinforce', 'sarsa', 'heuristic', 'random'],
    defaultAlgo: 'neuroevo',
    manualHint: 'Use Left / Right arrows or A / D keys to balance the pole.',
    perturbationLabels: {
      gravity: 'Gravity Scale',
      wind: 'Lateral Wind Force',
    },
  },
  gridworld: {
    id: 'gridworld',
    name: 'GridWorld Navigation',
    shortName: 'GridWorld',
    domain: 'Discrete MDP',
    description:
      'Navigate an 8x8 obstacle course to reach the target terminal while avoiding hazardous tiles. Click tiles to edit the map.',
    actionNames: ['Up', 'Right', 'Down', 'Left'],
    solvedThreshold: 7.5,
    maxSteps: 80,
    compatibleAlgos: ['q_learning', 'sarsa', 'reinforce', 'heuristic', 'random'],
    defaultAlgo: 'q_learning',
    manualHint: 'Use Arrow keys or W/A/S/D to move. Click grid cells to cycle Wall / Hazard / Open.',
    perturbationLabels: {
      gravity: 'Floor Slip Factor',
      wind: 'Hazard Penalty Bias',
    },
  },
  lander: {
    id: 'lander',
    name: 'Lunar Thruster Lander',
    shortName: 'Lunar Lander',
    domain: 'Continuous Physics',
    description:
      'Control main and rotational thrusters under lunar gravity to touch down gently within the target landing pad.',
    actionNames: ['Coast', 'Left RCS', 'Main Thrust', 'Right RCS'],
    solvedThreshold: 110,
    maxSteps: 220,
    compatibleAlgos: ['neuroevo', 'reinforce', 'q_learning', 'heuristic', 'random'],
    defaultAlgo: 'neuroevo',
    manualHint: 'Use Up / W for main thrust, Left / Right or A / D for rotational jets.',
    perturbationLabels: {
      gravity: 'Lunar Gravity Scale',
      wind: 'Crosswind Drift',
    },
  },
  bandit: {
    id: 'bandit',
    name: 'Adaptive 8-Arm Bandit',
    shortName: 'Multi-Bandit',
    domain: 'Exploration & Regret',
    description:
      'Balance exploration and exploitation across 8 stochastic reward arms to minimize cumulative regret over 120 pulls.',
    actionNames: ['Arm 1', 'Arm 2', 'Arm 3', 'Arm 4', 'Arm 5', 'Arm 6', 'Arm 7', 'Arm 8'],
    solvedThreshold: 88,
    maxSteps: 120,
    compatibleAlgos: ['ucb1', 'thompson', 'q_learning', 'reinforce', 'heuristic', 'random'],
    defaultAlgo: 'ucb1',
    manualHint: 'Press keys 1 through 8 or click an arm bar directly to sample its reward.',
    perturbationLabels: {
      gravity: 'Arm Non-Stationarity',
      wind: 'Reward Variance Shift',
    },
  },
};

export const ALGO_CATALOG: Record<string, AlgoMeta> = {
  neuroevo: {
    id: 'neuroevo',
    name: 'Neuroevolution (ES)',
    shortName: 'NeuroEvo',
    family: 'Evolutionary Policy',
    description: 'Evolves a 2-layer neural policy network via elite selection and Gaussian weight mutation.',
  },
  q_learning: {
    id: 'q_learning',
    name: 'Q-Learning (Off-Policy TD)',
    shortName: 'Q-Learning',
    family: 'Value-Based',
    description: 'Learns state-action value estimates using greedy Bellman optimality backups.',
  },
  sarsa: {
    id: 'sarsa',
    name: 'SARSA (On-Policy TD)',
    shortName: 'SARSA',
    family: 'Value-Based',
    description: 'Updates action values along the actual exploratory trajectory for safer hazard avoidance.',
  },
  reinforce: {
    id: 'reinforce',
    name: 'REINFORCE (Policy Gradient)',
    shortName: 'REINFORCE',
    family: 'Policy Gradient',
    description: 'Optimizes a parameterized softmax policy directly via Monte Carlo returns with baseline reduction.',
  },
  ucb1: {
    id: 'ucb1',
    name: 'UCB1 Confidence Bounds',
    shortName: 'UCB1',
    family: 'Optimism Under Uncertainty',
    description: 'Selects arms maximizing estimated value plus an upper confidence exploration bonus.',
  },
  thompson: {
    id: 'thompson',
    name: 'Thompson Sampling',
    shortName: 'Thompson',
    family: 'Bayesian Posterior',
    description: 'Samples reward beliefs from empirical Gaussian posteriors to balance exploration naturally.',
  },
  heuristic: {
    id: 'heuristic',
    name: 'Engineered Heuristic',
    shortName: 'Heuristic',
    family: 'Reference Baseline',
    description: 'Deterministic domain controller (PD control, shortest-path BFS, or greedy empirical oracle).',
    isBaseline: true,
  },
  random: {
    id: 'random',
    name: 'Uniform Random',
    shortName: 'Random',
    family: 'Null Baseline',
    description: 'Samples uniformly across all legal actions to establish a lower-bound performance floor.',
    isBaseline: true,
  },
};

export interface StepResult {
  obs: number[];
  reward: number;
  done: boolean;
  solved: boolean;
  frame: EnvFrameState;
}

export interface GymEnvironment {
  readonly id: EnvId;
  readonly actionCount: number;
  readonly obsSize: number;
  reset(seed: number, perturbations?: EnvPerturbations): { obs: number[]; frame: EnvFrameState };
  step(action: number): StepResult;
  getFrame(): EnvFrameState;
  getGridLayout?(): GridLayout;
  setGridLayout?(layout: GridLayout): void;
}

/**
 * 1. Classic CartPole Physics Environment
 */
export class CartPoleEnv implements GymEnvironment {
  readonly id: EnvId = 'cartpole';
  readonly actionCount = 2;
  readonly obsSize = 4;

  private rng = new SeededRNG(42);
  private pert: EnvPerturbations = { ...DEFAULT_PERTURBATIONS };

  private x = 0;
  private xDot = 0;
  private theta = 0;
  private thetaDot = 0;
  private stepCount = 0;
  private totalReward = 0;
  private done = false;
  private lastAction = 0;
  private lastReward = 0;

  private readonly gravityBase = 9.8;
  private readonly massCart = 1.0;
  private readonly massPole = 0.1;
  private readonly length = 0.5;
  private readonly forceMag = 10.0;
  private readonly tau = 0.02;
  private readonly thetaThreshold = (12 * Math.PI) / 180;
  private readonly xThreshold = 2.4;
  private readonly maxSteps = 200;

  reset(seed: number, perturbations: EnvPerturbations = DEFAULT_PERTURBATIONS) {
    this.rng = new SeededRNG(seed);
    this.pert = { ...perturbations };
    this.x = (this.rng.next() - 0.5) * 0.1;
    this.xDot = (this.rng.next() - 0.5) * 0.1;
    this.theta = (this.rng.next() - 0.5) * 0.1;
    this.thetaDot = (this.rng.next() - 0.5) * 0.1;
    this.stepCount = 0;
    this.totalReward = 0;
    this.done = false;
    this.lastAction = 0;
    this.lastReward = 0;
    return { obs: this.getObs(), frame: this.getFrame() };
  }

  private getObs(): number[] {
    const n = this.pert.obsNoise;
    const jitter = () => (n > 0 ? this.rng.gaussian(0, n) : 0);
    return [
      this.x / 2.4 + jitter(),
      Math.tanh(this.xDot / 2.0) + jitter(),
      this.theta / this.thetaThreshold + jitter(),
      Math.tanh(this.thetaDot / 2.0) + jitter(),
    ];
  }

  step(action: number): StepResult {
    if (this.done) {
      return {
        obs: this.getObs(),
        reward: 0,
        done: true,
        solved: this.totalReward >= 195,
        frame: this.getFrame(),
      };
    }

    const totalMass = this.massCart + this.massPole;
    const poleMassLength = this.massPole * this.length;
    const gravity = this.gravityBase * this.pert.gravityScale;
    const wind = this.pert.windForce * 1.8;
    const force = (action === 1 ? this.forceMag : -this.forceMag) + wind;

    const cosTheta = Math.cos(this.theta);
    const sinTheta = Math.sin(this.theta);

    const temp = (force + poleMassLength * this.thetaDot * this.thetaDot * sinTheta) / totalMass;
    const thetaAcc =
      (gravity * sinTheta - cosTheta * temp) /
      (this.length * (4.0 / 3.0 - (this.massPole * cosTheta * cosTheta) / totalMass));
    const xAcc = temp - (poleMassLength * thetaAcc * cosTheta) / totalMass;

    this.x += this.tau * this.xDot;
    this.xDot += this.tau * xAcc;
    this.theta += this.tau * this.thetaDot;
    this.thetaDot += this.tau * thetaAcc;
    this.stepCount += 1;
    this.lastAction = action;

    const failed =
      this.x < -this.xThreshold ||
      this.x > this.xThreshold ||
      this.theta < -this.thetaThreshold ||
      this.theta > this.thetaThreshold;

    const reachedMax = this.stepCount >= this.maxSteps;
    this.done = failed || reachedMax;
    const reward = failed ? 0 : 1;
    this.lastReward = reward;
    this.totalReward += reward;

    return {
      obs: this.getObs(),
      reward,
      done: this.done,
      solved: !failed && this.totalReward >= 195,
      frame: this.getFrame(),
    };
  }

  getFrame(): EnvFrameState {
    return {
      envId: 'cartpole',
      step: this.stepCount,
      done: this.done,
      lastAction: this.lastAction,
      lastReward: this.lastReward,
      totalReward: this.totalReward,
      x: this.x,
      xDot: this.xDot,
      theta: this.theta,
      thetaDot: this.thetaDot,
    };
  }
}

/**
 * 2. Interactive GridWorld Navigation MDP
 */
export class GridWorldEnv implements GymEnvironment {
  readonly id: EnvId = 'gridworld';
  readonly actionCount = 4;
  readonly obsSize = 6;

  private rng = new SeededRNG(42);
  private pert: EnvPerturbations = { ...DEFAULT_PERTURBATIONS };
  private layout: GridLayout;

  private row = 7;
  private col = 0;
  private stepCount = 0;
  private totalReward = 0;
  private done = false;
  private lastAction = 0;
  private lastReward = 0;
  private pathHistory: [number, number][] = [];
  private readonly maxSteps = 80;

  constructor(layout: GridLayout = DEFAULT_GRID_LAYOUT) {
    this.layout = {
      ...layout,
      walls: [...layout.walls],
      hazards: [...layout.hazards],
    };
  }

  getGridLayout(): GridLayout {
    return {
      ...this.layout,
      walls: [...this.layout.walls],
      hazards: [...this.layout.hazards],
    };
  }

  setGridLayout(layout: GridLayout): void {
    this.layout = {
      ...layout,
      walls: [...layout.walls],
      hazards: [...layout.hazards],
    };
  }

  reset(seed: number, perturbations: EnvPerturbations = DEFAULT_PERTURBATIONS) {
    this.rng = new SeededRNG(seed);
    this.pert = { ...perturbations };
    this.row = this.layout.start[0];
    this.col = this.layout.start[1];
    this.stepCount = 0;
    this.totalReward = 0;
    this.done = false;
    this.lastAction = 0;
    this.lastReward = 0;
    this.pathHistory = [[this.row, this.col]];
    return { obs: this.getObs(), frame: this.getFrame() };
  }

  private isWall(r: number, c: number): boolean {
    return this.layout.walls.includes(`${r},${c}`);
  }

  private isHazard(r: number, c: number): boolean {
    return this.layout.hazards.includes(`${r},${c}`);
  }

  private getObs(): number[] {
    const n = this.pert.obsNoise;
    const jitter = () => (n > 0 ? this.rng.gaussian(0, n * 0.5) : 0);
    const dr = (this.layout.goal[0] - this.row) / this.layout.rows;
    const dc = (this.layout.goal[1] - this.col) / this.layout.cols;
    // Also encode exact discrete state index in obs[0] & obs[1] for tabular agents
    return [
      this.row / (this.layout.rows - 1),
      this.col / (this.layout.cols - 1),
      dr + jitter(),
      dc + jitter(),
      this.isHazard(Math.max(0, this.row - 1), this.col) || this.isWall(Math.max(0, this.row - 1), this.col)
        ? 1
        : 0,
      this.isHazard(this.row, Math.min(this.layout.cols - 1, this.col + 1)) ||
      this.isWall(this.row, Math.min(this.layout.cols - 1, this.col + 1))
        ? 1
        : 0,
    ];
  }

  step(action: number): StepResult {
    if (this.done) {
      return {
        obs: this.getObs(),
        reward: 0,
        done: true,
        solved: this.row === this.layout.goal[0] && this.col === this.layout.goal[1],
        frame: this.getFrame(),
      };
    }

    // Slip probability increases if gravityScale > 1.0
    const slipProb = Math.max(0, Math.min(0.4, (this.pert.gravityScale - 1.0) * 0.45));
    let execAction = action;
    if (slipProb > 0 && this.rng.next() < slipProb) {
      execAction = this.rng.next() < 0.5 ? (action + 1) % 4 : (action + 3) % 4;
    }

    const deltas: [number, number][] = [
      [-1, 0], // Up
      [0, 1], // Right
      [1, 0], // Down
      [0, -1], // Left
    ];

    const [dr, dc] = deltas[execAction] || [0, 0];
    const nr = this.row + dr;
    const nc = this.col + dc;

    let reward = -0.12;
    if (
      nr >= 0 &&
      nr < this.layout.rows &&
      nc >= 0 &&
      nc < this.layout.cols &&
      !this.isWall(nr, nc)
    ) {
      this.row = nr;
      this.col = nc;
    } else {
      reward -= 0.15; // bump wall penalty
    }

    this.stepCount += 1;
    this.lastAction = action;
    this.pathHistory.push([this.row, this.col]);

    let solved = false;
    if (this.row === this.layout.goal[0] && this.col === this.layout.goal[1]) {
      reward += 10.0;
      this.done = true;
      solved = true;
    } else if (this.isHazard(this.row, this.col)) {
      const hazardExtra = Math.abs(this.pert.windForce) * 2.5;
      reward -= 10.0 + hazardExtra;
      this.done = true;
    } else if (this.stepCount >= this.maxSteps) {
      this.done = true;
    }

    this.lastReward = reward;
    this.totalReward += reward;

    return {
      obs: this.getObs(),
      reward,
      done: this.done,
      solved,
      frame: this.getFrame(),
    };
  }

  getFrame(): EnvFrameState {
    return {
      envId: 'gridworld',
      step: this.stepCount,
      done: this.done,
      lastAction: this.lastAction,
      lastReward: this.lastReward,
      totalReward: this.totalReward,
      agentRow: this.row,
      agentCol: this.col,
      grid: this.getGridLayout(),
      pathHistory: this.pathHistory.slice(-24),
    };
  }
}

/**
 * 3. Lunar Thruster Lander 2D Physics Environment
 */
export class LunarLanderEnv implements GymEnvironment {
  readonly id: EnvId = 'lander';
  readonly actionCount = 4; // 0: Coast, 1: Left RCS, 2: Main Thrust, 3: Right RCS
  readonly obsSize = 6;

  private rng = new SeededRNG(42);
  private pert: EnvPerturbations = { ...DEFAULT_PERTURBATIONS };

  private x = 0; // -1 to 1
  private y = 0.88; // 0 (ground) to 1 (top)
  private vx = 0;
  private vy = 0;
  private angle = 0; // radians
  private omega = 0;
  private fuel = 100;
  private padX = 0;
  private readonly padWidth = 0.32;

  private thrustMain = false;
  private thrustLeft = false;
  private thrustRight = false;
  private landed = false;
  private crashed = false;
  private prevShaping = 0;

  private stepCount = 0;
  private totalReward = 0;
  private done = false;
  private lastAction = 0;
  private lastReward = 0;
  private readonly maxSteps = 220;

  reset(seed: number, perturbations: EnvPerturbations = DEFAULT_PERTURBATIONS) {
    this.rng = new SeededRNG(seed);
    this.pert = { ...perturbations };

    this.padX = (this.rng.next() - 0.5) * 0.36;
    this.x = (this.rng.next() - 0.5) * 0.55;
    this.y = 0.86 + (this.rng.next() - 0.5) * 0.06;
    this.vx = (this.rng.next() - 0.5) * 0.08;
    this.vy = -0.02;
    this.angle = (this.rng.next() - 0.5) * 0.14;
    this.omega = 0;
    this.fuel = 100;

    this.thrustMain = false;
    this.thrustLeft = false;
    this.thrustRight = false;
    this.landed = false;
    this.crashed = false;
    this.stepCount = 0;
    this.totalReward = 0;
    this.done = false;
    this.lastAction = 0;
    this.lastReward = 0;
    this.prevShaping = this.computeShaping();

    return { obs: this.getObs(), frame: this.getFrame() };
  }

  private computeShaping(): number {
    const dist = Math.hypot(this.x - this.padX, this.y);
    const speed = Math.hypot(this.vx, this.vy);
    return -100 * dist - 80 * speed - 65 * Math.abs(this.angle);
  }

  private getObs(): number[] {
    const n = this.pert.obsNoise;
    const jitter = () => (n > 0 ? this.rng.gaussian(0, n * 0.5) : 0);
    return [
      this.x - this.padX + jitter(),
      this.y + jitter(),
      this.vx * 3.0 + jitter(),
      this.vy * 3.0 + jitter(),
      this.angle + jitter(),
      this.omega * 2.0 + jitter(),
    ];
  }

  step(action: number): StepResult {
    if (this.done) {
      return {
        obs: this.getObs(),
        reward: 0,
        done: true,
        solved: this.landed && this.totalReward >= 110,
        frame: this.getFrame(),
      };
    }

    const dt = 0.045;
    const gravity = -0.34 * this.pert.gravityScale;
    const wind = this.pert.windForce * 0.11;

    this.thrustMain = action === 2 && this.fuel > 0;
    this.thrustLeft = action === 1 && this.fuel > 0;
    this.thrustRight = action === 3 && this.fuel > 0;

    let ax = wind;
    let ay = gravity;
    let alpha = 0;
    let fuelCost = 0;

    if (this.thrustMain) {
      const mainPower = 0.78;
      ax += Math.sin(this.angle) * mainPower;
      ay += Math.cos(this.angle) * mainPower;
      fuelCost = 0.55;
    } else if (this.thrustLeft) {
      alpha = -1.65;
      ax -= 0.18;
      fuelCost = 0.18;
    } else if (this.thrustRight) {
      alpha = 1.65;
      ax += 0.18;
      fuelCost = 0.18;
    }

    this.fuel = Math.max(0, this.fuel - fuelCost);
    this.vx += ax * dt;
    this.vy += ay * dt;
    this.omega = this.omega * 0.96 + alpha * dt;
    this.x += this.vx * dt;
    this.y += this.vy * dt;
    this.angle += this.omega * dt;

    this.stepCount += 1;
    this.lastAction = action;

    const shaping = this.computeShaping();
    let reward = shaping - this.prevShaping - fuelCost * 0.12;
    this.prevShaping = shaping;

    // Out of bounds
    if (Math.abs(this.x) > 1.05 || this.y > 1.25 || Math.abs(this.angle) > 1.35) {
      this.crashed = true;
      this.done = true;
      reward -= 90;
    } else if (this.y <= 0.0) {
      this.y = 0.0;
      const onPad = Math.abs(this.x - this.padX) <= this.padWidth / 2;
      const gentle = Math.abs(this.vy) <= 0.28 && Math.abs(this.vx) <= 0.22 && Math.abs(this.angle) <= 0.26;

      if (onPad && gentle) {
        this.landed = true;
        reward += 130 + this.fuel * 0.25;
      } else if (onPad) {
        this.crashed = true;
        reward -= 35;
      } else {
        this.crashed = true;
        reward -= 85;
      }
      this.done = true;
    } else if (this.stepCount >= this.maxSteps) {
      this.done = true;
    }

    this.lastReward = reward;
    this.totalReward += reward;

    return {
      obs: this.getObs(),
      reward,
      done: this.done,
      solved: this.landed,
      frame: this.getFrame(),
    };
  }

  getFrame(): EnvFrameState {
    return {
      envId: 'lander',
      step: this.stepCount,
      done: this.done,
      lastAction: this.lastAction,
      lastReward: this.lastReward,
      totalReward: this.totalReward,
      landerX: this.x,
      landerY: this.y,
      landerVx: this.vx,
      landerVy: this.vy,
      landerAngle: this.angle,
      landerOmega: this.omega,
      fuel: this.fuel,
      thrustMain: this.thrustMain,
      thrustLeft: this.thrustLeft,
      thrustRight: this.thrustRight,
      landed: this.landed,
      crashed: this.crashed,
      padX: this.padX,
      padWidth: this.padWidth,
    };
  }
}

/**
 * 4. Adaptive 8-Arm Stochastic Bandit Environment
 */
export class MultiArmedBanditEnv implements GymEnvironment {
  readonly id: EnvId = 'bandit';
  readonly actionCount = 8;
  readonly obsSize = 8;

  private rng = new SeededRNG(42);
  private pert: EnvPerturbations = { ...DEFAULT_PERTURBATIONS };

  private armMeans: number[] = [];
  private armPulls: number[] = [];
  private armSums: number[] = [];
  private optimalArm = 0;
  private cumulativeRegret = 0;

  private stepCount = 0;
  private totalReward = 0;
  private done = false;
  private lastAction = 0;
  private lastReward = 0;
  private readonly maxSteps = 120;

  reset(seed: number, perturbations: EnvPerturbations = DEFAULT_PERTURBATIONS) {
    this.rng = new SeededRNG(seed);
    this.pert = { ...perturbations };

    this.armMeans = Array.from({ length: 8 }, () => 0.18 + this.rng.next() * 0.65);
    // Guarantee one clear best arm around 0.86-0.96 so solvedThreshold is meaningful
    const bestIdx = this.rng.int(0, 8);
    this.armMeans[bestIdx] = 0.88 + this.rng.next() * 0.08;
    this.optimalArm = bestIdx;

    this.armPulls = new Array(8).fill(0);
    this.armSums = new Array(8).fill(0);
    this.cumulativeRegret = 0;
    this.stepCount = 0;
    this.totalReward = 0;
    this.done = false;
    this.lastAction = -1;
    this.lastReward = 0;

    return { obs: this.getObs(), frame: this.getFrame() };
  }

  private getObs(): number[] {
    return this.armPulls.map((pulls, i) => (pulls > 0 ? this.armSums[i] / pulls : 0.5));
  }

  step(action: number): StepResult {
    if (this.done) {
      return {
        obs: this.getObs(),
        reward: 0,
        done: true,
        solved: this.totalReward >= 88,
        frame: this.getFrame(),
      };
    }

    const arm = Math.max(0, Math.min(7, action));
    const baseStd = 0.22 + Math.abs(this.pert.windForce) * 0.14 + this.pert.obsNoise * 0.5;
    const rawReward = this.rng.gaussian(this.armMeans[arm], baseStd);
    const reward = Math.max(0, Math.min(1.4, rawReward));

    const bestMean = Math.max(...this.armMeans);
    this.optimalArm = this.armMeans.indexOf(bestMean);
    this.cumulativeRegret += Math.max(0, bestMean - this.armMeans[arm]);

    this.armPulls[arm] += 1;
    this.armSums[arm] += reward;
    this.stepCount += 1;
    this.lastAction = arm;
    this.lastReward = reward;
    this.totalReward += reward;

    // Non-stationary drift if gravityScale > 1.0
    const drift = Math.max(0, (this.pert.gravityScale - 1.0) * 0.03);
    if (drift > 0) {
      for (let i = 0; i < 8; i++) {
        this.armMeans[i] = Math.max(0.05, Math.min(1.0, this.armMeans[i] + this.rng.gaussian(0, drift)));
      }
      const newBest = Math.max(...this.armMeans);
      this.optimalArm = this.armMeans.indexOf(newBest);
    }

    this.done = this.stepCount >= this.maxSteps;
    return {
      obs: this.getObs(),
      reward,
      done: this.done,
      solved: this.totalReward >= 88,
      frame: this.getFrame(),
    };
  }

  getFrame(): EnvFrameState {
    const estimates = this.armPulls.map((p, i) => (p > 0 ? this.armSums[i] / p : 0));
    const total = Math.max(1, this.stepCount);
    const ucb = this.armPulls.map((p, i) =>
      p > 0 ? estimates[i] + 1.4 * Math.sqrt(Math.log(total + 1) / p) : 1.5
    );
    return {
      envId: 'bandit',
      step: this.stepCount,
      done: this.done,
      lastAction: this.lastAction,
      lastReward: this.lastReward,
      totalReward: this.totalReward,
      armMeans: [...this.armMeans],
      armEstimates: estimates,
      armPulls: [...this.armPulls],
      armUcb: ucb,
      lastArmReward: this.lastReward,
      optimalArm: this.optimalArm,
      cumulativeRegret: this.cumulativeRegret,
    };
  }
}

export function createEnvironment(envId: EnvId, gridLayout?: GridLayout): GymEnvironment {
  switch (envId) {
    case 'cartpole':
      return new CartPoleEnv();
    case 'gridworld':
      return new GridWorldEnv(gridLayout || DEFAULT_GRID_LAYOUT);
    case 'lander':
      return new LunarLanderEnv();
    case 'bandit':
      return new MultiArmedBanditEnv();
  }
}
