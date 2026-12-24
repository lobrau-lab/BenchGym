import { createAgent, deserializeAgent, RLAgent } from './agents';
import { createEnvironment, DEFAULT_GRID_LAYOUT, ENV_CATALOG } from './environments';
import {
  AlgoId,
  Checkpoint,
  ConditionEvalSummary,
  DegradationPoint,
  EnvId,
  EnvPerturbations,
  FullEvalReport,
  GridLayout,
  GridSweepCell,
  GridSweepResult,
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

  return [
    {
      id: 'nominal',
      label: 'Nominal Baseline',
      description: 'Standard gravity, zero external disturbance, and clean state observations.',
      perturbations: { obsNoise: 0, gravityScale: 1.0, windForce: 0, rewardShaping: true },
    },
    {
      id: 'noise',
      label: 'Sensor Noise (+14%)',
      description: 'Gaussian observation noise injected across position and velocity readings.',
      perturbations: { obsNoise: 0.14, gravityScale: 1.0, windForce: 0, rewardShaping: true },
    },
    {
      id: 'physics',
      label: 'Heavy Gravity (1.35x)',
      description: 'Gravitational acceleration or slope steepness amplified 35% beyond nominal.',
      perturbations: { obsNoise: 0, gravityScale: 1.35, windForce: 0, rewardShaping: true },
    },
    {
      id: 'adverse',
      label: 'Disturbance + Gravity',
      description: 'Sustained wind/torque disturbance paired with 1.2x gravity and sensor noise.',
      perturbations: { obsNoise: 0.06, gravityScale: 1.2, windForce: 0.9, rewardShaping: true },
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
  let outcomeCategory = 'Completed';
  const maxSteps = ENV_CATALOG[envId].maxSteps;

  for (let t = 0; t < maxSteps; t++) {
    const action = agent.selectAction(obs, true);
    const res = env.step(action);
    if (envId === 'bandit') {
      agent.observeStep(obs, action, res.reward, res.obs, res.done);
    }
    frames.push(res.frame);
    obs = res.obs;
    totalReward += res.reward;
    steps = t + 1;
    solved = res.solved;
    if (res.outcomeCategory) outcomeCategory = res.outcomeCategory;
    if (res.done) break;
  }

  return {
    seed,
    condition,
    totalReward,
    steps,
    solved,
    outcomeCategory,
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
  const ci95 = 1.96 * (stdReward / Math.sqrt(n));

  // CVaR10: mean of worst 10% (at least 1 episode)
  const tailCount = Math.max(1, Math.ceil(n * 0.1));
  const cvar10 = sorted.slice(0, tailCount).reduce((a, b) => a + b, 0) / tailCount;

  const medianReward =
    n % 2 === 1 ? sorted[Math.floor(n / 2)] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
  const passRate = (episodes.filter((e) => e.solved).length / n) * 100;
  const avgSteps = episodes.reduce((acc, e) => acc + e.steps, 0) / n;

  const outcomeCounts: Record<string, number> = {};
  episodes.forEach((e) => {
    const k = e.outcomeCategory || (e.solved ? 'Solved' : 'Failed');
    outcomeCounts[k] = (outcomeCounts[k] || 0) + 1;
  });

  return {
    condition: cfg.id,
    label: cfg.label,
    description: cfg.description,
    meanReward,
    stdReward,
    ci95,
    cvar10,
    medianReward,
    minReward: sorted[0] ?? 0,
    maxReward: sorted[sorted.length - 1] ?? 0,
    passRate,
    avgSteps,
    outcomeCounts,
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

  // Compute continuous stress degradation curve across 6 intensity levels (0% to 100%)
  const degEpisodes = Math.max(8, Math.min(16, episodesPerCondition));
  const intensities = [0, 0.2, 0.4, 0.6, 0.8, 1.0];
  const degradationCurve: DegradationPoint[] = intensities.map((alpha) => {
    const pert: EnvPerturbations = {
      obsNoise: alpha * 0.16,
      gravityScale: 1.0 + alpha * 0.4,
      windForce: alpha * 1.0,
      rewardShaping: true,
    };
    const rewards: number[] = [];
    let solvedCount = 0;
    for (let i = 0; i < degEpisodes; i++) {
      const ep = runRecordedEpisode(
        checkpoint.envId,
        agent,
        baseSeed + 5000 + i * 29,
        alpha === 0 ? 'nominal' : 'adverse',
        pert,
        checkpoint.gridLayout
      );
      rewards.push(ep.totalReward);
      if (ep.solved) solvedCount += 1;
    }
    const mean = rewards.reduce((a, b) => a + b, 0) / rewards.length;
    const std = Math.sqrt(rewards.reduce((acc, r) => acc + (r - mean) ** 2, 0) / rewards.length);
    return {
      intensity: alpha,
      label: `${Math.round(alpha * 100)}%`,
      meanReward: mean,
      ci95: 1.96 * (std / Math.sqrt(rewards.length)),
      passRate: (solvedCount / rewards.length) * 100,
    };
  });

  const nominal = conditions[0];
  const stressed = conditions.slice(1);
  const avgStressedMean =
    stressed.reduce((acc, c) => acc + c.meanReward, 0) / Math.max(1, stressed.length);

  let robustnessScore = 0;
  if (nominal) {
    if (nominal.meanReward > 0) {
      robustnessScore = Math.max(0, Math.min(100, (avgStressedMean / nominal.meanReward) * 100));
    } else if (nominal.meanReward < 0) {
      // For negative-cost envs like MountainCar / Pendulum: closer to 0 is better
      const ratio = nominal.meanReward / Math.min(-1e-4, avgStressedMean);
      robustnessScore = Math.max(0, Math.min(100, ratio * 100));
    } else {
      robustnessScore = avgStressedMean >= 0 ? 100 : 40;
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
    degradationCurve,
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
  ci95: number;
  cvar10: number;
  passRate: number;
  avgSteps: number;
  noiseRetention: number;
  perSeedRewards: number[];
  radar: {
    returnScore: number;
    consistency: number;
    passRate: number;
    robustness: number;
    efficiency: number;
  };
}

export interface PairwiseMatrixRow {
  policyId: string;
  policyName: string;
  vsCells: {
    opponentId: string;
    winRate: number; // % seeds strictly beaten
    meanDelta: number;
  }[];
}

export function runArenaComparison(
  envId: EnvId,
  policies: { id: string; name: string; algoId: AlgoId; color: string; agent: RLAgent }[],
  episodeCount: number,
  baseSeed: number,
  gridLayout?: GridLayout
): { metrics: ArenaPolicyMetrics[]; pairwise: PairwiseMatrixRow[] } {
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
    let retention = 50;
    if (nomSum.meanReward > 0) {
      retention = Math.max(0, Math.min(100, (stressSum.meanReward / nomSum.meanReward) * 100));
    } else if (nomSum.meanReward < 0) {
      retention = Math.max(
        0,
        Math.min(100, (nomSum.meanReward / Math.min(-1e-4, stressSum.meanReward)) * 100)
      );
    }

    return {
      ...p,
      meanReward: nomSum.meanReward,
      stdReward: nomSum.stdReward,
      ci95: nomSum.ci95,
      cvar10: nomSum.cvar10,
      passRate: nomSum.passRate,
      avgSteps: nomSum.avgSteps,
      noiseRetention: retention,
      perSeedRewards: nomEps.map((e) => e.totalReward),
    };
  });

  const bestMean = Math.max(threshold, ...raw.map((r) => r.meanReward));
  const minMean = Math.min(...raw.map((r) => r.meanReward), threshold < 0 ? threshold * 2.2 : 0);
  const span = Math.max(1, bestMean - minMean);

  const metrics: ArenaPolicyMetrics[] = raw.map((r) => {
    const returnScore = Math.max(0, Math.min(100, ((r.meanReward - minMean) / span) * 100));
    const cv = r.stdReward / (Math.abs(r.meanReward) + 8);
    const consistency = Math.max(0, Math.min(100, (1 - Math.min(1, cv)) * 100));
    const efficiency =
      envId === 'cartpole'
        ? Math.min(100, (r.avgSteps / maxSteps) * 100)
        : envId === 'bandit' || envId === 'pendulum'
        ? returnScore
        : Math.max(10, Math.min(100, (1 - r.avgSteps / maxSteps) * 100 + (r.passRate > 50 ? 25 : 0)));

    return {
      id: r.id,
      name: r.name,
      algoId: r.algoId,
      color: r.color,
      meanReward: r.meanReward,
      stdReward: r.stdReward,
      ci95: r.ci95,
      cvar10: r.cvar10,
      passRate: r.passRate,
      avgSteps: r.avgSteps,
      noiseRetention: r.noiseRetention,
      perSeedRewards: r.perSeedRewards,
      radar: {
        returnScore,
        consistency,
        passRate: r.passRate,
        robustness: r.noiseRetention,
        efficiency,
      },
    };
  });

  // Compute seed-matched pairwise win-rate matrix
  const pairwise: PairwiseMatrixRow[] = metrics.map((a) => ({
    policyId: a.id,
    policyName: a.name,
    vsCells: metrics.map((b) => {
      if (a.id === b.id) return { opponentId: b.id, winRate: 50, meanDelta: 0 };
      let wins = 0;
      let deltaSum = 0;
      const n = Math.min(a.perSeedRewards.length, b.perSeedRewards.length) || 1;
      for (let i = 0; i < n; i++) {
        const diff = a.perSeedRewards[i] - b.perSeedRewards[i];
        deltaSum += diff;
        if (diff > 1e-6) wins += 1;
        else if (Math.abs(diff) <= 1e-6) wins += 0.5;
      }
      return {
        opponentId: b.id,
        winRate: (wins / n) * 100,
        meanDelta: deltaSum / n,
      };
    }),
  }));

  return { metrics, pairwise };
}

export type SweepParamKey =
  | 'learningRate'
  | 'epsilon'
  | 'discountFactor'
  | 'mutationStd'
  | 'ucbC'
  | 'entropyCoef';

function runQuickTrainTrial(
  envId: EnvId,
  algoId: AlgoId,
  hp: Hyperparams,
  episodes: number,
  gridLayout?: GridLayout
) {
  const maxSteps = ENV_CATALOG[envId].maxSteps;
  const threshold = ENV_CATALOG[envId].solvedThreshold;
  const agent = createAgent(algoId, envId, hp, gridLayout);
  const env = createEnvironment(envId, gridLayout);
  const recent: number[] = [];
  const curve: { episode: number; movingAvg: number }[] = [];
  let bestReward = -Infinity;
  let solvedCount = 0;
  let episodesToSolve: number | null = null;

  for (let ep = 1; ep <= episodes; ep++) {
    const seed = hp.seed + ep * 19;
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
    if (ep === 1 || ep % 2 === 0 || ep === episodes) {
      curve.push({ episode: ep, movingAvg: ma });
    }
  }

  return {
    agent,
    finalMovingAvg: recent.reduce((a, b) => a + b, 0) / Math.max(1, recent.length),
    bestReward,
    solveRate: (solvedCount / Math.max(1, episodes)) * 100,
    episodesToSolve,
    curve,
  };
}

export function runHyperparameterSweep(
  envId: EnvId,
  algoId: AlgoId,
  baseHp: Hyperparams,
  paramKey: SweepParamKey,
  values: number[],
  episodesPerTrial: number,
  gridLayout?: GridLayout
): SweepTrialResult[] {
  return values.map((val) => {
    const hp: Hyperparams = { ...baseHp, [paramKey]: val };
    const res = runQuickTrainTrial(envId, algoId, hp, episodesPerTrial, gridLayout);
    return {
      paramValue: val,
      label: `${paramKey} = ${val}`,
      finalMovingAvg: res.finalMovingAvg,
      bestReward: res.bestReward,
      solveRate: res.solveRate,
      episodesToSolve: res.episodesToSolve,
      curve: res.curve,
    };
  });
}

export function runGridSweep2D(
  envId: EnvId,
  algoId: AlgoId,
  baseHp: Hyperparams,
  xParam: SweepParamKey,
  xValues: number[],
  yParam: SweepParamKey,
  yValues: number[],
  episodesPerCell: number,
  gridLayout?: GridLayout
): GridSweepResult {
  const cells: GridSweepCell[] = [];
  for (const yv of yValues) {
    for (const xv of xValues) {
      const hp: Hyperparams = { ...baseHp, [xParam]: xv, [yParam]: yv };
      const res = runQuickTrainTrial(envId, algoId, hp, episodesPerCell, gridLayout);
      cells.push({
        xValue: xv,
        yValue: yv,
        finalMovingAvg: res.finalMovingAvg,
        bestReward: res.bestReward,
        solveRate: res.solveRate,
      });
    }
  }
  const bestCell = [...cells].sort((a, b) => b.finalMovingAvg - a.finalMovingAvg)[0];
  return { xParam, yParam, xValues, yValues, cells, bestCell };
}

export function trainQuickBattleAgent(
  envId: EnvId,
  algoId: AlgoId,
  hp: Hyperparams,
  episodes: number,
  gridLayout?: GridLayout
): RLAgent {
  return runQuickTrainTrial(envId, algoId, hp, episodes, gridLayout).agent;
}
