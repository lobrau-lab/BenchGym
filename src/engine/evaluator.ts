import { createAgent, deserializeAgent, RLAgent } from './agents';
import { createEnvironment, DEFAULT_GRID_LAYOUT, ENV_CATALOG } from './environments';
import {
  AlgoId,
  Checkpoint,
  ConditionEvalSummary,
  EnvId,
  EnvPerturbations,
  FullEvalReport,
  GridLayout,
  Hyperparams,
  RecordedEpisode,
  StressConditionId,
  SweepTrialResult,
} from './types';

export interface StressConditionConfig {
  id: StressConditionId;
  label: string;
  description: string;
  perturbations: EnvPerturbations;
}

export function getStressConditions(envId: EnvId): StressConditionConfig[] {
  if (envId === 'gridworld') {
    return [
      {
        id: 'nominal',
        label: 'Nominal Baseline',
        description: 'Deterministic movement transitions and standard reward structure.',
        perturbations: { obsNoise: 0, gravityScale: 1.0, windForce: 0 },
      },
      {
        id: 'noise',
        label: 'Sensor Noise (+15%)',
        description: 'Additive Gaussian observation jitter on relative goal sensors.',
        perturbations: { obsNoise: 0.15, gravityScale: 1.0, windForce: 0 },
      },
      {
        id: 'physics',
        label: 'Stochastic Slip (18%)',
        description: 'Slippery floor tiles induce lateral action transitions 18% of steps.',
        perturbations: { obsNoise: 0, gravityScale: 1.4, windForce: 0 },
      },
      {
        id: 'adverse',
        label: 'Combined Hazard Stress',
        description: 'Simultaneous 12% floor slip and elevated hazard penalty severity.',
        perturbations: { obsNoise: 0.08, gravityScale: 1.28, windForce: 1.0 },
      },
    ];
  }

  if (envId === 'bandit') {
    return [
      {
        id: 'nominal',
        label: 'Stationary Arms',
        description: 'Fixed arm reward distributions with standard observation variance.',
        perturbations: { obsNoise: 0, gravityScale: 1.0, windForce: 0 },
      },
      {
        id: 'noise',
        label: 'High Reward Variance',
        description: 'Elevated stochastic variance obscures true arm mean separation.',
        perturbations: { obsNoise: 0.16, gravityScale: 1.0, windForce: 0.8 },
      },
      {
        id: 'physics',
        label: 'Non-Stationary Drift',
        description: 'True arm payoff means random-walk continuously every pull.',
        perturbations: { obsNoise: 0, gravityScale: 1.45, windForce: 0 },
      },
      {
        id: 'adverse',
        label: 'Volatile Drift + Noise',
        description: 'Combined non-stationary drift and high payoff observation noise.',
        perturbations: { obsNoise: 0.12, gravityScale: 1.35, windForce: 0.9 },
      },
    ];
  }

  // CartPole & LunarLander continuous physics
  return [
    {
      id: 'nominal',
      label: 'Nominal Baseline',
      description: 'Standard gravity, zero crosswind, and clean state observations.',
      perturbations: { obsNoise: 0, gravityScale: 1.0, windForce: 0 },
    },
    {
      id: 'noise',
      label: 'Sensor Noise (+14%)',
      description: 'Gaussian observation noise injected across position and velocity readings.',
      perturbations: { obsNoise: 0.14, gravityScale: 1.0, windForce: 0 },
    },
    {
      id: 'physics',
      label: 'Heavy Gravity (1.35x)',
      description: 'Gravitational acceleration amplified 35% beyond training dynamics.',
      perturbations: { obsNoise: 0, gravityScale: 1.35, windForce: 0 },
    },
    {
      id: 'adverse',
      label: 'Crosswind + Gravity',
      description: 'Sustained lateral wind force paired with 1.2x gravity disturbance.',
      perturbations: { obsNoise: 0.06, gravityScale: 1.2, windForce: 0.9 },
    },
  ];
}

export function runRecordedEpisode(
  envId: EnvId,
  agent: RLAgent,
  seed: number,
  condition: StressConditionId,
  perturbations: EnvPerturbations,
  gridLayout?: GridLayout
): RecordedEpisode {
  const env = createEnvironment(envId, gridLayout || DEFAULT_GRID_LAYOUT);
  const { obs: initObs, frame: initFrame } = env.reset(seed, perturbations);
  agent.startEpisode(seed);

  const frames = [initFrame];
  let obs = initObs;
  let totalReward = 0;
  let steps = 0;
  let solved = false;
  const maxSteps = ENV_CATALOG[envId].maxSteps;

  for (let t = 0; t < maxSteps; t++) {
    const action = agent.selectAction(obs, true);
    const res = env.step(action);
    // Bandit agents need step feedback within an evaluation episode to learn arms
    if (envId === 'bandit') {
      agent.observeStep(obs, action, res.reward, res.obs, res.done);
    }
    frames.push(res.frame);
    obs = res.obs;
    totalReward += res.reward;
    steps = t + 1;
    solved = res.solved;
    if (res.done) break;
  }

  return {
    seed,
    condition,
    totalReward,
    steps,
    solved,
    frames,
  };
}

function summarizeCondition(
  cfg: StressConditionConfig,
  episodes: RecordedEpisode[]
): ConditionEvalSummary {
  const rewards = episodes.map((e) => e.totalReward);
  const sorted = [...rewards].sort((a, b) => a - b);
  const n = rewards.length || 1;
  const meanReward = rewards.reduce((a, b) => a + b, 0) / n;
  const variance = rewards.reduce((acc, r) => acc + (r - meanReward) ** 2, 0) / n;
  const stdReward = Math.sqrt(variance);
  const medianReward =
    n % 2 === 1 ? sorted[Math.floor(n / 2)] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
  const passRate = (episodes.filter((e) => e.solved).length / n) * 100;
  const avgSteps = episodes.reduce((acc, e) => acc + e.steps, 0) / n;

  return {
    condition: cfg.id,
    label: cfg.label,
    description: cfg.description,
    meanReward,
    stdReward,
    medianReward,
    minReward: sorted[0] ?? 0,
    maxReward: sorted[sorted.length - 1] ?? 0,
    passRate,
    avgSteps,
    episodes,
  };
}

export function runFullEvaluation(
  checkpoint: Checkpoint,
  episodesPerCondition: number,
  baseSeed: number
): FullEvalReport {
  const agent = deserializeAgent(
    checkpoint.serializedAgent,
    checkpoint.hyperparams,
    checkpoint.gridLayout
  );
  const stressConfigs = getStressConditions(checkpoint.envId);

  const conditions: ConditionEvalSummary[] = stressConfigs.map((cfg) => {
    const episodes: RecordedEpisode[] = [];
    for (let i = 0; i < episodesPerCondition; i++) {
      const seed = baseSeed + i * 31;
      episodes.push(
        runRecordedEpisode(
          checkpoint.envId,
          agent,
          seed,
          cfg.id,
          cfg.perturbations,
          checkpoint.gridLayout
        )
      );
    }
    return summarizeCondition(cfg, episodes);
  });

  const nominal = conditions[0];
  const stressed = conditions.slice(1);
  const avgStressedMean =
    stressed.reduce((acc, c) => acc + c.meanReward, 0) / Math.max(1, stressed.length);

  // Robustness score: fraction of nominal reward retained under stress (clamped 0..100%)
  let robustnessScore = 0;
  if (nominal && Math.abs(nominal.meanReward) > 1e-4) {
    if (nominal.meanReward > 0) {
      robustnessScore = Math.max(0, Math.min(100, (avgStressedMean / nominal.meanReward) * 100));
    } else {
      robustnessScore = avgStressedMean >= nominal.meanReward ? 100 : 40;
    }
  }

  return {
    checkpointId: checkpoint.id,
    checkpointName: checkpoint.name,
    envId: checkpoint.envId,
    algoId: checkpoint.algoId,
    episodesPerCondition,
    baseSeed,
    timestamp: new Date().toISOString(),
    conditions,
    robustnessScore,
  };
}

export interface ArenaPolicyMetrics {
  id: string;
  name: string;
  algoId: AlgoId;
  color: string;
  meanReward: number;
  stdReward: number;
  passRate: number;
  avgSteps: number;
  noiseRetention: number;
  // Normalized 0..100 axes for radar chart
  radar: {
    returnScore: number;
    consistency: number;
    passRate: number;
    robustness: number;
    efficiency: number;
  };
}

export function runArenaComparison(
  envId: EnvId,
  policies: { id: string; name: string; algoId: AlgoId; color: string; agent: RLAgent }[],
  episodeCount: number,
  baseSeed: number,
  gridLayout?: GridLayout
): ArenaPolicyMetrics[] {
  const stressConfigs = getStressConditions(envId);
  const nominalCfg = stressConfigs[0];
  const adverseCfg = stressConfigs[3];
  const threshold = ENV_CATALOG[envId].solvedThreshold;
  const maxSteps = ENV_CATALOG[envId].maxSteps;

  const raw = policies.map((p) => {
    const nomEps: RecordedEpisode[] = [];
    const stressEps: RecordedEpisode[] = [];
    for (let i = 0; i < episodeCount; i++) {
      const seed = baseSeed + i * 37;
      nomEps.push(
        runRecordedEpisode(envId, p.agent, seed, 'nominal', nominalCfg.perturbations, gridLayout)
      );
      stressEps.push(
        runRecordedEpisode(envId, p.agent, seed, 'adverse', adverseCfg.perturbations, gridLayout)
      );
    }
    const nomSum = summarizeCondition(nominalCfg, nomEps);
    const stressSum = summarizeCondition(adverseCfg, stressEps);
    const retention =
      nomSum.meanReward > 0
        ? Math.max(0, Math.min(100, (stressSum.meanReward / nomSum.meanReward) * 100))
        : 20;

    return {
      ...p,
      meanReward: nomSum.meanReward,
      stdReward: nomSum.stdReward,
      passRate: nomSum.passRate,
      avgSteps: nomSum.avgSteps,
      noiseRetention: retention,
    };
  });

  const bestMean = Math.max(threshold, ...raw.map((r) => r.meanReward), 1);
  const minMean = Math.min(0, ...raw.map((r) => r.meanReward));
  const span = Math.max(1, bestMean - minMean);

  return raw.map((r) => {
    const returnScore = Math.max(0, Math.min(100, ((r.meanReward - minMean) / span) * 100));
    const cv = r.stdReward / (Math.abs(r.meanReward) + 5);
    const consistency = Math.max(0, Math.min(100, (1 - Math.min(1, cv)) * 100));
    // Efficiency: for CartPole longer is better; for GridWorld/Lander shorter successful path is better
    const efficiency =
      envId === 'cartpole'
        ? Math.min(100, (r.avgSteps / maxSteps) * 100)
        : envId === 'bandit'
        ? returnScore
        : Math.max(10, Math.min(100, (1 - r.avgSteps / maxSteps) * 100 + (r.passRate > 50 ? 25 : 0)));

    return {
      id: r.id,
      name: r.name,
      algoId: r.algoId,
      color: r.color,
      meanReward: r.meanReward,
      stdReward: r.stdReward,
      passRate: r.passRate,
      avgSteps: r.avgSteps,
      noiseRetention: r.noiseRetention,
      radar: {
        returnScore,
        consistency,
        passRate: r.passRate,
        robustness: r.noiseRetention,
        efficiency,
      },
    };
  });
}

export type SweepParamKey = 'learningRate' | 'epsilon' | 'discountFactor' | 'mutationStd' | 'ucbC';

export function runHyperparameterSweep(
  envId: EnvId,
  algoId: AlgoId,
  baseHp: Hyperparams,
  paramKey: SweepParamKey,
  values: number[],
  episodesPerTrial: number,
  gridLayout?: GridLayout
): SweepTrialResult[] {
  const maxSteps = ENV_CATALOG[envId].maxSteps;
  const threshold = ENV_CATALOG[envId].solvedThreshold;

  return values.map((val) => {
    const hp: Hyperparams = { ...baseHp, [paramKey]: val };
    const agent = createAgent(algoId, envId, hp, gridLayout);
    const env = createEnvironment(envId, gridLayout);
    const recent: number[] = [];
    const curve: { episode: number; movingAvg: number }[] = [];
    let bestReward = -Infinity;
    let solvedCount = 0;
    let episodesToSolve: number | null = null;

    for (let ep = 1; ep <= episodesPerTrial; ep++) {
      const seed = baseHp.seed + ep * 19;
      const { obs: initObs } = env.reset(seed);
      agent.startEpisode(seed);
      let obs = initObs;
      let totalReward = 0;
      let solved = false;

      for (let t = 0; t < maxSteps; t++) {
        const action = agent.selectAction(obs, false);
        const res = env.step(action);
        agent.observeStep(obs, action, res.reward, res.obs, res.done);
        obs = res.obs;
        totalReward += res.reward;
        solved = res.solved;
        if (res.done) break;
      }
      agent.endEpisode(totalReward);

      if (totalReward > bestReward) bestReward = totalReward;
      if (solved) solvedCount += 1;
      recent.push(totalReward);
      if (recent.length > 10) recent.shift();
      const ma = recent.reduce((a, b) => a + b, 0) / recent.length;
      if (episodesToSolve === null && ep >= 10 && ma >= threshold) {
        episodesToSolve = ep;
      }
      if (ep === 1 || ep % 2 === 0 || ep === episodesPerTrial) {
        curve.push({ episode: ep, movingAvg: ma });
      }
    }

    const finalMovingAvg = recent.reduce((a, b) => a + b, 0) / Math.max(1, recent.length);
    return {
      paramValue: val,
      label: `${paramKey} = ${val}`,
      finalMovingAvg,
      bestReward,
      solveRate: (solvedCount / episodesPerTrial) * 100,
      episodesToSolve,
      curve,
    };
  });
}
