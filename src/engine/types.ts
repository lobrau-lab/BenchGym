export type EnvId = 'cartpole' | 'gridworld' | 'lander' | 'bandit';

export type AlgoId =
  | 'q_learning'
  | 'sarsa'
  | 'reinforce'
  | 'neuroevo'
  | 'ucb1'
  | 'thompson'
  | 'random'
  | 'heuristic';

export type StressConditionId = 'nominal' | 'noise' | 'physics' | 'adverse';

export interface EnvPerturbations {
  obsNoise: number; // 0 to 0.35 std dev
  gravityScale: number; // 0.6 to 1.6 (or slip prob for gridworld / drift for bandit)
  windForce: number; // -1.5 to 1.5 (or hazard severity)
}

export interface Hyperparams {
  learningRate: number;
  discountFactor: number;
  epsilon: number;
  epsilonDecay: number;
  minEpsilon: number;
  seed: number;
  populationSize: number; // for neuroevo
  mutationStd: number; // for neuroevo
  ucbC: number; // for UCB1
}

export interface EnvMeta {
  id: EnvId;
  name: string;
  shortName: string;
  domain: string;
  description: string;
  actionNames: string[];
  solvedThreshold: number;
  maxSteps: number;
  compatibleAlgos: AlgoId[];
  defaultAlgo: AlgoId;
  manualHint: string;
  perturbationLabels: {
    gravity: string;
    wind: string;
  };
}

export interface AlgoMeta {
  id: AlgoId;
  name: string;
  shortName: string;
  family: string;
  description: string;
  isBaseline?: boolean;
}

export interface GridLayout {
  rows: number;
  cols: number;
  start: [number, number];
  goal: [number, number];
  walls: string[]; // "r,c"
  hazards: string[]; // "r,c"
}

export interface EnvFrameState {
  envId: EnvId;
  step: number;
  done: boolean;
  lastAction: number;
  lastReward: number;
  totalReward: number;
  // CartPole
  x?: number;
  xDot?: number;
  theta?: number;
  thetaDot?: number;
  // GridWorld
  agentRow?: number;
  agentCol?: number;
  grid?: GridLayout;
  pathHistory?: [number, number][];
  // LunarLander
  landerX?: number;
  landerY?: number;
  landerVx?: number;
  landerVy?: number;
  landerAngle?: number;
  landerOmega?: number;
  fuel?: number;
  thrustMain?: boolean;
  thrustLeft?: boolean;
  thrustRight?: boolean;
  landed?: boolean;
  crashed?: boolean;
  padX?: number;
  padWidth?: number;
  // Bandit
  armMeans?: number[];
  armEstimates?: number[];
  armPulls?: number[];
  armUcb?: number[];
  lastArmReward?: number;
  optimalArm?: number;
  cumulativeRegret?: number;
}

export interface EpisodeMetric {
  episode: number;
  reward: number;
  movingAvg: number;
  steps: number;
  epsilon: number;
  lossOrError: number;
  solved: boolean;
  regret?: number;
}

export interface SerializedAgent {
  algoId: AlgoId;
  envId: EnvId;
  state: Record<string, unknown>;
}

export interface Checkpoint {
  id: string;
  name: string;
  envId: EnvId;
  algoId: AlgoId;
  createdAt: string;
  episodesTrained: number;
  movingAvgReward: number;
  bestReward: number;
  solveRate: number;
  hyperparams: Hyperparams;
  serializedAgent: SerializedAgent;
  recentMetrics: EpisodeMetric[];
  gridLayout?: GridLayout;
}

export interface RecordedEpisode {
  seed: number;
  condition: StressConditionId;
  totalReward: number;
  steps: number;
  solved: boolean;
  frames: EnvFrameState[];
}

export interface ConditionEvalSummary {
  condition: StressConditionId;
  label: string;
  description: string;
  meanReward: number;
  stdReward: number;
  medianReward: number;
  minReward: number;
  maxReward: number;
  passRate: number;
  avgSteps: number;
  episodes: RecordedEpisode[];
}

export interface FullEvalReport {
  checkpointId: string;
  checkpointName: string;
  envId: EnvId;
  algoId: AlgoId;
  episodesPerCondition: number;
  baseSeed: number;
  timestamp: string;
  conditions: ConditionEvalSummary[];
  robustnessScore: number; // % of nominal mean retained under stress
}

export interface SweepTrialResult {
  paramValue: number;
  label: string;
  finalMovingAvg: number;
  bestReward: number;
  solveRate: number;
  episodesToSolve: number | null;
  curve: { episode: number; movingAvg: number }[];
}
