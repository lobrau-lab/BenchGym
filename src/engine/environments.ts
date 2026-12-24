import { SeededRNG } from './rng';
import {
  AlgoMeta,
  EnvFrameState,
  EnvId,
  EnvMeta,
  EnvPerturbations,
  GridLayout,
  GridPresetId,
  Hyperparams,
} from './types';

export const GRID_PRESETS: Record<GridPresetId, { label: string; layout: GridLayout }> = {
  standard: {
    label: 'Standard Lab',
    layout: {
      rows: 8,
      cols: 8,
      start: [7, 0],
      goal: [0, 7],
      walls: ['1,2', '2,2', '3,2', '5,2', '5,3', '5,4', '2,5', '3,5', '4,5'],
      hazards: ['6,3', '6,4', '6,5', '1,5', '3,3'],
    },
  },
  cliff_walk: {
    label: 'Cliff Walk',
    layout: {
      rows: 8,
      cols: 8,
      start: [7, 0],
      goal: [7, 7],
      walls: ['2,2', '2,3', '2,4', '2,5'],
      hazards: ['7,1', '7,2', '7,3', '7,4', '7,5', '7,6'],
    },
  },
  two_room: {
    label: 'Two-Room Bottleneck',
    layout: {
      rows: 8,
      cols: 8,
      start: [7, 1],
      goal: [0, 6],
      walls: ['0,3', '1,3', '2,3', '4,3', '5,3', '6,3', '7,3', '3,5', '3,6', '3,7'],
      hazards: ['2,2', '4,2', '2,4', '5,5'],
    },
  },
};

export const DEFAULT_GRID_LAYOUT: GridLayout = GRID_PRESETS.standard.layout;

export const DEFAULT_PERTURBATIONS: EnvPerturbations = {
  obsNoise: 0,
  gravityScale: 1.0,
  windForce: 0,
  rewardShaping: true,
};

export const DEFAULT_HYPERPARAMS: Hyperparams = {
  learningRate: 0.12,
  discountFactor: 0.96,
  epsilon: 0.35,
  epsilonDecay: 0.985,
  minEpsilon: 0.02,
  seed: 42,
  populationSize: 16,
  mutationStd: 0.28,
  ucbC: 1.4,
  replayBatchSize: 16,
  entropyCoef: 0.02,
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
    compatibleAlgos: ['dqn', 'a2c', 'neuroevo', 'q_learning', 'reinforce', 'sarsa', 'heuristic', 'random'],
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
      'Navigate an 8x8 obstacle course to reach the goal while avoiding hazards. Use brush tools or presets to reshape the map.',
    actionNames: ['Up', 'Right', 'Down', 'Left'],
    solvedThreshold: 7.5,
    maxSteps: 80,
    compatibleAlgos: ['q_learning', 'sarsa', 'a2c', 'dqn', 'reinforce', 'heuristic', 'random'],
    defaultAlgo: 'q_learning',
    manualHint: 'Use Arrow keys or W/A/S/D to move. Paint walls, hazards, start, or goal directly on the board.',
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
    compatibleAlgos: ['neuroevo', 'dqn', 'a2c', 'reinforce', 'q_learning', 'heuristic', 'random'],
    defaultAlgo: 'neuroevo',
    manualHint: 'Use Up / W for main thrust, Left / Right or A / D for rotational jets.',
    supportsShaping: true,
    perturbationLabels: {
      gravity: 'Lunar Gravity Scale',
      wind: 'Crosswind Drift',
    },
  },
  mountaincar: {
    id: 'mountaincar',
    name: 'MountainCar Momentum',
    shortName: 'MountainCar',
    domain: 'Underactuated Control',
    description:
      'Build oscillatory momentum inside a steep sinusoidal valley to propel an underpowered car to the right peak.',
    actionNames: ['Reverse Left', 'Coast', 'Accelerate Right'],
    solvedThreshold: -95,
    maxSteps: 200,
    compatibleAlgos: ['dqn', 'a2c', 'neuroevo', 'q_learning', 'sarsa', 'reinforce', 'heuristic', 'random'],
    defaultAlgo: 'dqn',
    manualHint: 'Use Left / Right arrows or A / D to rock back and forth; Down / S to coast.',
    supportsShaping: true,
    perturbationLabels: {
      gravity: 'Hill Steepness',
      wind: 'Headwind Drag',
    },
  },
  pendulum: {
    id: 'pendulum',
    name: 'Pendulum Swing-Up',
    shortName: 'Pendulum',
    domain: 'Torque Stabilization',
    description:
      'Apply discrete motor torques to swing a weighted arm from downward rest to upright balance at 0 degrees.',
    actionNames: ['Strong CCW', 'Weak CCW', 'Coast', 'Weak CW', 'Strong CW'],
    solvedThreshold: -180,
    maxSteps: 180,
    compatibleAlgos: ['a2c', 'dqn', 'neuroevo', 'q_learning', 'reinforce', 'heuristic', 'random'],
    defaultAlgo: 'a2c',
    manualHint: 'Use Left / Right arrows (A / D) for strong torque or Q / E for fine torque; Space to coast.',
    perturbationLabels: {
      gravity: 'Gravity Scale',
      wind: 'Rotational Torque Bias',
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
  dqn: {
    id: 'dqn',
    name: 'Deep Q-Network (DQN)',
    shortName: 'DQN',
    family: 'Deep Value-Based',
    description:
      '2-layer neural Q-network with experience replay mini-batches, target network syncing, and gradient clipping.',
  },
  a2c: {
    id: 'a2c',
    name: 'Advantage Actor-Critic (A2C)',
    shortName: 'A2C',
    family: 'Actor-Critic',
    description:
      'Online dual-head TD(0) Actor-Critic learning both state values V(s) and an entropy-regularized softmax policy.',
  },
  neuroevo: {
    id: 'neuroevo',
    name: 'Neuroevolution (ES)',
    shortName: 'NeuroEvo',
    family: 'Evolutionary Policy',
    description:
      'Evolves a 2-layer neural policy network via elite selection and Gaussian weight mutation.',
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
    description:
      'Updates action values along the actual exploratory trajectory for safer cliff and hazard avoidance.',
  },
  reinforce: {
    id: 'reinforce',
    name: 'REINFORCE (Policy Gradient)',
    shortName: 'REINFORCE',
    family: 'Policy Gradient',
    description:
      'Optimizes a parameterized softmax policy directly via Monte Carlo returns with baseline reduction.',
  },
  ucb1: {
    id: 'ucb1',
    name: 'UCB1 Confidence Bounds',
    shortName: 'UCB1',
    family: 'Optimism Under Uncertainty',
    description:
      'Selects arms maximizing estimated value plus an upper confidence exploration bonus.',
  },
  thompson: {
    id: 'thompson',
    name: 'Thompson Sampling',
    shortName: 'Thompson',
    family: 'Bayesian Posterior',
    description:
      'Samples reward beliefs from empirical Gaussian posteriors to balance exploration naturally.',
  },
  heuristic: {
    id: 'heuristic',
    name: 'Engineered Heuristic',
    shortName: 'Heuristic',
    family: 'Reference Baseline',
    description:
      'Deterministic domain controller (PD control, energy pump, shortest-path BFS, or greedy empirical oracle).',
    isBaseline: true,
  },
  random: {
    id: 'random',
    name: 'Uniform Random',
    shortName: 'Random',
    family: 'Null Baseline',
    description:
      'Samples uniformly across all legal actions to establish a lower-bound performance floor.',
    isBaseline: true,
  },
};

export interface StepResult {
  obs: number[];
  reward: number;
  done: boolean;
  solved: boolean;
  outcomeCategory?: string;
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
  private failureReason: string | undefined;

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
    this.failureReason = undefined;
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
        outcomeCategory: this.failureReason || 'Balanced Full Horizon',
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

    const outOfTrack = this.x < -this.xThreshold || this.x > this.xThreshold;
    const poleTipped = this.theta < -this.thetaThreshold || this.theta > this.thetaThreshold;
    const failed = outOfTrack || poleTipped;

    const reachedMax = this.stepCount >= this.maxSteps;
    this.done = failed || reachedMax;
    const reward = failed ? 0 : 1;
    this.lastReward = reward;
    this.totalReward += reward;

    if (poleTipped) this.failureReason = 'Pole Angle Exceeded';
    else if (outOfTrack) this.failureReason = 'Track Limit Exceeded';
    else if (reachedMax) this.failureReason = 'Balanced Full Horizon';

    return {
      obs: this.getObs(),
      reward,
      done: this.done,
      solved: !failed && this.totalReward >= 195,
      outcomeCategory: this.failureReason || 'In Progress',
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
      failureReason: this.failureReason,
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
  private failureReason: string | undefined;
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
    this.failureReason = undefined;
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
    return [
      this.row / (this.layout.rows - 1),
      this.col / (this.layout.cols - 1),
      dr + jitter(),
      dc + jitter(),
      this.isHazard(Math.max(0, this.row - 1), this.col) ||
      this.isWall(Math.max(0, this.row - 1), this.col)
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
        outcomeCategory: this.failureReason || 'Reached Goal',
        frame: this.getFrame(),
      };
    }

    const slipProb = Math.max(0, Math.min(0.4, (this.pert.gravityScale - 1.0) * 0.45));
    let execAction = action;
    if (slipProb > 0 && this.rng.next() < slipProb) {
      execAction = this.rng.next() < 0.5 ? (action + 1) % 4 : (action + 3) % 4;
    }

    const deltas: [number, number][] = [
      [-1, 0],
      [0, 1],
      [1, 0],
      [0, -1],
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
      reward -= 0.15;
    }

    this.stepCount += 1;
    this.lastAction = action;
    this.pathHistory.push([this.row, this.col]);

    let solved = false;
    if (this.row === this.layout.goal[0] && this.col === this.layout.goal[1]) {
      reward += 10.0;
      this.done = true;
      solved = true;
      this.failureReason = 'Reached Goal';
    } else if (this.isHazard(this.row, this.col)) {
      const hazardExtra = Math.abs(this.pert.windForce) * 2.5;
      reward -= 10.0 + hazardExtra;
      this.done = true;
      this.failureReason = 'Fell Into Hazard';
    } else if (this.stepCount >= this.maxSteps) {
      this.done = true;
      this.failureReason = 'Step Horizon Timeout';
    }

    this.lastReward = reward;
    this.totalReward += reward;

    return {
      obs: this.getObs(),
      reward,
      done: this.done,
      solved,
      outcomeCategory: this.failureReason || 'In Progress',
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
      failureReason: this.failureReason,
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
  readonly actionCount = 4;
  readonly obsSize = 6;

  private rng = new SeededRNG(42);
  private pert: EnvPerturbations = { ...DEFAULT_PERTURBATIONS };

  private x = 0;
  private y = 0.88;
  private vx = 0;
  private vy = 0;
  private angle = 0;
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
  private failureReason: string | undefined;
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
    this.failureReason = undefined;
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
        solved: this.landed,
        outcomeCategory: this.failureReason || 'Soft Touchdown',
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
    const useShaping = this.pert.rewardShaping !== false;
    let reward = (useShaping ? shaping - this.prevShaping : -0.25) - fuelCost * 0.12;
    this.prevShaping = shaping;

    if (Math.abs(this.x) > 1.05 || this.y > 1.25 || Math.abs(this.angle) > 1.35) {
      this.crashed = true;
      this.done = true;
      reward -= 90;
      this.failureReason = 'Lost Attitude / Bounds';
    } else if (this.y <= 0.0) {
      this.y = 0.0;
      const onPad = Math.abs(this.x - this.padX) <= this.padWidth / 2;
      const gentle =
        Math.abs(this.vy) <= 0.28 && Math.abs(this.vx) <= 0.22 && Math.abs(this.angle) <= 0.26;

      if (onPad && gentle) {
        this.landed = true;
        reward += 130 + this.fuel * 0.25;
        this.failureReason = 'Soft Touchdown';
      } else if (onPad) {
        this.crashed = true;
        reward -= 35;
        this.failureReason = 'Hard Pad Impact';
      } else {
        this.crashed = true;
        reward -= 85;
        this.failureReason = 'Off-Pad Crash';
      }
      this.done = true;
    } else if (this.stepCount >= this.maxSteps) {
      this.done = true;
      this.failureReason = 'Fuel / Step Timeout';
    }

    this.lastReward = reward;
    this.totalReward += reward;

    return {
      obs: this.getObs(),
      reward,
      done: this.done,
      solved: this.landed,
      outcomeCategory: this.failureReason || 'In Progress',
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
      failureReason: this.failureReason,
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
 * 4. MountainCar Momentum Control Environment
 */
export class MountainCarEnv implements GymEnvironment {
  readonly id: EnvId = 'mountaincar';
  readonly actionCount = 3; // 0: Left, 1: Coast, 2: Right
  readonly obsSize = 3; // norm pos, norm vel, slope

  private rng = new SeededRNG(42);
  private pert: EnvPerturbations = { ...DEFAULT_PERTURBATIONS };

  private pos = -0.5;
  private vel = 0;
  private prevHeight = 0;
  private trail: number[] = [];
  private stepCount = 0;
  private totalReward = 0;
  private done = false;
  private lastAction = 1;
  private lastReward = 0;
  private failureReason: string | undefined;

  private readonly minPos = -1.2;
  private readonly maxPos = 0.6;
  private readonly goalPos = 0.5;
  private readonly maxSpeed = 0.07;
  private readonly maxSteps = 200;

  static heightAt(x: number): number {
    return Math.sin(3 * x) * 0.45 + 0.55;
  }

  reset(seed: number, perturbations: EnvPerturbations = DEFAULT_PERTURBATIONS) {
    this.rng = new SeededRNG(seed);
    this.pert = { ...perturbations };
    this.pos = -0.6 + this.rng.next() * 0.2;
    this.vel = 0;
    this.prevHeight = MountainCarEnv.heightAt(this.pos);
    this.trail = [this.pos];
    this.stepCount = 0;
    this.totalReward = 0;
    this.done = false;
    this.lastAction = 1;
    this.lastReward = 0;
    this.failureReason = undefined;
    return { obs: this.getObs(), frame: this.getFrame() };
  }

  private getObs(): number[] {
    const n = this.pert.obsNoise;
    const jitter = () => (n > 0 ? this.rng.gaussian(0, n * 0.4) : 0);
    const normPos = (this.pos + 0.3) / 0.9;
    const normVel = this.vel / this.maxSpeed;
    const slope = Math.cos(3 * this.pos);
    return [normPos + jitter(), normVel + jitter(), slope];
  }

  step(action: number): StepResult {
    if (this.done) {
      return {
        obs: this.getObs(),
        reward: 0,
        done: true,
        solved: this.pos >= this.goalPos,
        outcomeCategory: this.failureReason || 'Reached Summit',
        frame: this.getFrame(),
      };
    }

    const force = 0.0012;
    const gravity = 0.0025 * this.pert.gravityScale;
    const wind = -this.pert.windForce * 0.00035;

    this.vel += (action - 1) * force - Math.cos(3 * this.pos) * gravity + wind;
    this.vel = Math.max(-this.maxSpeed, Math.min(this.maxSpeed, this.vel));
    this.pos += this.vel;
    if (this.pos < this.minPos) {
      this.pos = this.minPos;
      if (this.vel < 0) this.vel = 0;
    }
    if (this.pos > this.maxPos) this.pos = this.maxPos;

    this.stepCount += 1;
    this.lastAction = action;
    this.trail.push(this.pos);
    if (this.trail.length > 26) this.trail.shift();

    const height = MountainCarEnv.heightAt(this.pos);
    const useShaping = this.pert.rewardShaping !== false;
    // Reward shaping encourages mechanical energy growth (height + kinetic speed)
    let reward = -1.0;
    if (useShaping) {
      reward += (height - this.prevHeight) * 2.2 + Math.abs(this.vel) * 3.5;
    }
    this.prevHeight = height;

    let solved = false;
    if (this.pos >= this.goalPos) {
      reward += 25;
      this.done = true;
      solved = true;
      this.failureReason = 'Reached Summit';
    } else if (this.stepCount >= this.maxSteps) {
      this.done = true;
      this.failureReason = 'Valley Trap Timeout';
    }

    this.lastReward = reward;
    this.totalReward += reward;

    return {
      obs: this.getObs(),
      reward,
      done: this.done,
      solved,
      outcomeCategory: this.failureReason || 'In Progress',
      frame: this.getFrame(),
    };
  }

  getFrame(): EnvFrameState {
    const energy =
      MountainCarEnv.heightAt(this.pos) + (this.vel * this.vel) / (2 * this.maxSpeed * this.maxSpeed);
    return {
      envId: 'mountaincar',
      step: this.stepCount,
      done: this.done,
      lastAction: this.lastAction,
      lastReward: this.lastReward,
      totalReward: this.totalReward,
      failureReason: this.failureReason,
      carPos: this.pos,
      carVel: this.vel,
      carEnergy: energy,
      carTrail: [...this.trail],
    };
  }
}

/**
 * 5. Inverted Pendulum Swing-Up Environment
 */
export class PendulumEnv implements GymEnvironment {
  readonly id: EnvId = 'pendulum';
  readonly actionCount = 5; // [-2, -0.8, 0, 0.8, 2]
  readonly obsSize = 3; // cos(theta), sin(theta), omega/8

  private rng = new SeededRNG(42);
  private pert: EnvPerturbations = { ...DEFAULT_PERTURBATIONS };

  private angle = Math.PI; // 0 = upright
  private omega = 0;
  private torque = 0;
  private uprightStreak = 0;
  private maxUprightStreak = 0;
  private stepCount = 0;
  private totalReward = 0;
  private done = false;
  private lastAction = 2;
  private lastReward = 0;
  private failureReason: string | undefined;

  private readonly maxSpeed = 8.0;
  private readonly dt = 0.05;
  private readonly maxSteps = 180;
  private readonly torqueTable = [-2.2, -0.9, 0, 0.9, 2.2];

  private normalizeAngle(a: number): number {
    let x = ((a + Math.PI) % (2 * Math.PI));
    if (x < 0) x += 2 * Math.PI;
    return x - Math.PI;
  }

  reset(seed: number, perturbations: EnvPerturbations = DEFAULT_PERTURBATIONS) {
    this.rng = new SeededRNG(seed);
    this.pert = { ...perturbations };
    // Start near bottom or side so swing-up is required
    this.angle = this.normalizeAngle(Math.PI + (this.rng.next() - 0.5) * 1.4);
    this.omega = (this.rng.next() - 0.5) * 1.2;
    this.torque = 0;
    this.uprightStreak = 0;
    this.maxUprightStreak = 0;
    this.stepCount = 0;
    this.totalReward = 0;
    this.done = false;
    this.lastAction = 2;
    this.lastReward = 0;
    this.failureReason = undefined;
    return { obs: this.getObs(), frame: this.getFrame() };
  }

  private getObs(): number[] {
    const n = this.pert.obsNoise;
    const jitter = () => (n > 0 ? this.rng.gaussian(0, n * 0.4) : 0);
    return [
      Math.cos(this.angle) + jitter(),
      Math.sin(this.angle) + jitter(),
      this.omega / this.maxSpeed + jitter(),
    ];
  }

  step(action: number): StepResult {
    if (this.done) {
      return {
        obs: this.getObs(),
        reward: 0,
        done: true,
        solved: this.totalReward >= -180,
        outcomeCategory: this.failureReason || 'Stabilized Upright',
        frame: this.getFrame(),
      };
    }

    const g = 10.0 * this.pert.gravityScale;
    const m = 1.0;
    const l = 1.0;
    const u = (this.torqueTable[action] ?? 0) + this.pert.windForce * 0.35;
    this.torque = u;

    const cost = this.angle * this.angle + 0.1 * this.omega * this.omega + 0.002 * u * u;
    const reward = -cost;

    const newOmega =
      this.omega +
      ((3 * g) / (2 * l)) * Math.sin(this.angle) * this.dt +
      (3 / (m * l * l)) * u * this.dt;
    this.omega = Math.max(-this.maxSpeed, Math.min(this.maxSpeed, newOmega * 0.992));
    this.angle = this.normalizeAngle(this.angle + this.omega * this.dt);

    if (Math.abs(this.angle) < 0.32 && Math.abs(this.omega) < 2.2) {
      this.uprightStreak += 1;
      if (this.uprightStreak > this.maxUprightStreak) {
        this.maxUprightStreak = this.uprightStreak;
      }
    } else {
      this.uprightStreak = 0;
    }

    this.stepCount += 1;
    this.lastAction = action;
    this.lastReward = reward;
    this.totalReward += reward;

    if (this.stepCount >= this.maxSteps) {
      this.done = true;
      if (this.totalReward >= -180 || this.maxUprightStreak >= 35) {
        this.failureReason = 'Stabilized Upright';
      } else if (this.maxUprightStreak >= 10) {
        this.failureReason = 'Partial Swing-Up';
      } else {
        this.failureReason = 'Failed to Invert';
      }
    }

    const solved = this.done && (this.totalReward >= -180 || this.maxUprightStreak >= 35);
    return {
      obs: this.getObs(),
      reward,
      done: this.done,
      solved,
      outcomeCategory: this.failureReason || 'In Progress',
      frame: this.getFrame(),
    };
  }

  getFrame(): EnvFrameState {
    return {
      envId: 'pendulum',
      step: this.stepCount,
      done: this.done,
      lastAction: this.lastAction,
      lastReward: this.lastReward,
      totalReward: this.totalReward,
      failureReason: this.failureReason,
      pendAngle: this.angle,
      pendOmega: this.omega,
      pendTorque: this.torque,
      uprightStreak: this.uprightStreak,
    };
  }
}

/**
 * 6. Adaptive 8-Arm Stochastic Bandit Environment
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
  private failureReason: string | undefined;
  private readonly maxSteps = 120;

  reset(seed: number, perturbations: EnvPerturbations = DEFAULT_PERTURBATIONS) {
    this.rng = new SeededRNG(seed);
    this.pert = { ...perturbations };

    this.armMeans = Array.from({ length: 8 }, () => 0.18 + this.rng.next() * 0.65);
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
    this.failureReason = undefined;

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
        outcomeCategory: this.failureReason || 'Low Regret Converged',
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

    const drift = Math.max(0, (this.pert.gravityScale - 1.0) * 0.03);
    if (drift > 0) {
      for (let i = 0; i < 8; i++) {
        this.armMeans[i] = Math.max(
          0.05,
          Math.min(1.0, this.armMeans[i] + this.rng.gaussian(0, drift))
        );
      }
      const newBest = Math.max(...this.armMeans);
      this.optimalArm = this.armMeans.indexOf(newBest);
    }

    this.done = this.stepCount >= this.maxSteps;
    if (this.done) {
      if (this.totalReward >= 88) this.failureReason = 'Low Regret Converged';
      else if (this.totalReward >= 72) this.failureReason = 'Moderate Exploration Regret';
      else this.failureReason = 'Suboptimal Arm Lock-in';
    }

    return {
      obs: this.getObs(),
      reward,
      done: this.done,
      solved: this.totalReward >= 88,
      outcomeCategory: this.failureReason || 'In Progress',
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
      failureReason: this.failureReason,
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
    case 'mountaincar':
      return new MountainCarEnv();
    case 'pendulum':
      return new PendulumEnv();
    case 'bandit':
      return new MultiArmedBanditEnv();
  }
}
