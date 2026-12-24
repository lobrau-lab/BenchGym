export type EnvId = 'cartpole' | 'gridworld' | 'lander' | 'bandit' | 'mountaincar' | 'pendulum';

export type AlgoId =
  | 'dqn'
  | 'a2c'
  | 'q_learning'
  | 'sarsa'
  | 'reinforce'
  | 'neuroevo'
  | 'ucb1'
  | 'thompson'
  | 'random'
  | 'heuristic';

export type StressConditionId = 'nominal' | 'noise' | 'physics' | 'adverse';

export type GridPresetId = 'standard' | 'cliff_walk' | 'two_room';
export type GridBrush = 'wall' | 'hazard' | 'start' | 'goal' | 'erase';

export interface EnvPerturbations {
  obsNoise: number; // 0 to 0.35 std dev
  gravityScale: number; // 0.6 to 1.6 (or slip prob for gridworld / drift for bandit)
  windForce: number; // -1.5 to 1.5 (or hazard severity)
  rewardShaping?: boolean; // optional dense reward shaping toggle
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
  replayBatchSize: number; // for DQN
  entropyCoef: number; // for A2C / REINFORCE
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
  supportsShaping?: boolean;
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
  failureReason?: string;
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
  // MountainCar
  carPos?: number;
  carVel?: number;
  carEnergy?: number;
  carTrail?: number[];
  // Pendulum Swing-Up
  pendAngle?: number; // radians, 0 = upright, PI = hanging down
  pendOmega?: number;
  pendTorque?: number;
  uprightStreak?: number;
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
  curriculumLevel?: number;
}

export interface AgentDiagnostics {
  actionProbs: number[];
  qValues?: number[];
  valueEstimate?: number;
  bufferFillPct?: number;
}

export interface SerializedAgent {
  algoId: AlgoId;
  envId: EnvId;
  state: Record<string, unknown>;
}

export interface Checkpoint {
  id: string;
  name: string;
  notes?: string;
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
  outcomeCategory: string;
  frames: EnvFrameState[];
}

export interface ConditionEvalSummary {
  condition: StressConditionId;
  label: string;
  description: string;
  meanReward: number;
  stdReward: number;
  ci95: number;
  cvar10: number; // Mean of worst 10% rollouts (tail risk)
  medianReward: number;
  minReward: number;
  maxReward: number;
  passRate: number;
  avgSteps: number;
  outcomeCounts: Record<string, number>;
  episodes: RecordedEpisode[];
}

export interface DegradationPoint {
  intensity: number; // 0 to 1
  label: string;
  meanReward: number;
  ci95: number;
  passRate: number;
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
  degradationCurve: DegradationPoint[];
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

export interface GridSweepCell {
  xValue: number;
  yValue: number;
  finalMovingAvg: number;
  bestReward: number;
  solveRate: number;
}

export interface GridSweepResult {
  xParam: string;
  yParam: string;
  xValues: number[];
  yValues: number[];
  cells: GridSweepCell[];
  bestCell: GridSweepCell;
}
