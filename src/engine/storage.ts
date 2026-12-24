import { createAgent } from './agents';
import {
  createEnvironment,
  DEFAULT_GRID_LAYOUT,
  DEFAULT_HYPERPARAMS,
  ENV_CATALOG,
} from './environments';
import { AlgoId, Checkpoint, EnvId, EpisodeMetric, Hyperparams } from './types';

const STORAGE_KEY = 'benchgym_checkpoints_v2';

export function trainFastStarterCheckpoint(
  id: string,
  name: string,
  envId: EnvId,
  algoId: AlgoId,
  episodes: number,
  hpOverrides: Partial<Hyperparams>,
  notes?: string
): Checkpoint {
  const hp: Hyperparams = { ...DEFAULT_HYPERPARAMS, ...hpOverrides };
  const env = createEnvironment(envId, DEFAULT_GRID_LAYOUT);
  const agent = createAgent(algoId, envId, hp, DEFAULT_GRID_LAYOUT);
  const maxSteps = ENV_CATALOG[envId].maxSteps;
  const windowRewards: number[] = [];
  const recentMetrics: EpisodeMetric[] = [];
  let bestReward = -Infinity;
  let solvedCount = 0;

  for (let ep = 1; ep <= episodes; ep++) {
    const seed = hp.seed + ep * 17;
    const { obs: initObs } = env.reset(seed);
    agent.startEpisode(seed);
    let obs = initObs;
    let totalReward = 0;
    let steps = 0;
    let solved = false;
    let lossAcc = 0;

    for (let t = 0; t < maxSteps; t++) {
      const action = agent.selectAction(obs, false);
      const res = env.step(action);
      lossAcc += agent.observeStep(obs, action, res.reward, res.obs, res.done);
      obs = res.obs;
      totalReward += res.reward;
      steps = t + 1;
      solved = res.solved;
      if (res.done) break;
    }

    const epLoss = agent.endEpisode(totalReward);
    if (totalReward > bestReward) bestReward = totalReward;
    if (solved) solvedCount += 1;

    windowRewards.push(totalReward);
    if (windowRewards.length > 10) windowRewards.shift();
    const ma = windowRewards.reduce((a, b) => a + b, 0) / windowRewards.length;

    recentMetrics.push({
      episode: ep,
      reward: totalReward,
      movingAvg: ma,
      steps,
      epsilon: agent.getEpsilon(),
      lossOrError: epLoss || lossAcc / Math.max(1, steps),
      solved,
    });
  }

  const finalMa = windowRewards.reduce((a, b) => a + b, 0) / Math.max(1, windowRewards.length);
  return {
    id,
    name,
    notes,
    envId,
    algoId,
    createdAt: new Date().toISOString(),
    episodesTrained: episodes,
    movingAvgReward: finalMa,
    bestReward,
    solveRate: (solvedCount / Math.max(1, episodes)) * 100,
    hyperparams: hp,
    serializedAgent: agent.serialize(),
    recentMetrics: recentMetrics.slice(-120),
    gridLayout: envId === 'gridworld' ? DEFAULT_GRID_LAYOUT : undefined,
  };
}

export function generateStarterCheckpoints(): Checkpoint[] {
  const starter1 = trainFastStarterCheckpoint(
    'starter-cartpole-es',
    'CartPole NeuroEvo Baseline',
    'cartpole',
    'neuroevo',
    48,
    { seed: 42, populationSize: 16, mutationStd: 0.3 },
    '48-episode evolutionary policy trained on nominal physics'
  );

  const starter2 = trainFastStarterCheckpoint(
    'starter-gridworld-q',
    'GridWorld Q-Table Optimal',
    'gridworld',
    'q_learning',
    90,
    { seed: 108, learningRate: 0.25, discountFactor: 0.96, epsilon: 0.5, epsilonDecay: 0.965 },
    'Tabular Q-learning converged on Standard Lab map'
  );

  const starter3 = trainFastStarterCheckpoint(
    'starter-mountaincar-dqn',
    'MountainCar DQN Shaped',
    'mountaincar',
    'dqn',
    55,
    { seed: 77, learningRate: 0.16, discountFactor: 0.98, epsilon: 0.45, epsilonDecay: 0.96 },
    '2-layer DQN with experience replay on energy-shaped valley'
  );

  return [starter1, starter2, starter3];
}

export function loadCheckpoints(): Checkpoint[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY) || localStorage.getItem('benchgym_checkpoints_v1');
    if (raw) {
      const parsed = JSON.parse(raw) as Checkpoint[];
      if (Array.isArray(parsed) && parsed.length > 0) {
        return parsed;
      }
    }
  } catch {
    // Fall through to starter generation
  }

  const starters = generateStarterCheckpoints();
  saveCheckpoints(starters);
  return starters;
}

export function saveCheckpoints(checkpoints: Checkpoint[]): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(checkpoints));
  } catch {
    // Ignore storage quota errors
  }
}

export function downloadFile(filename: string, content: string, mimeType: string): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}
