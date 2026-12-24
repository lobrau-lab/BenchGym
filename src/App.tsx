/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { createAgent, deserializeAgent, GridHeatmapCell, RLAgent } from './engine/agents';
import {
  ALGO_CATALOG,
  createEnvironment,
  DEFAULT_GRID_LAYOUT,
  DEFAULT_HYPERPARAMS,
  DEFAULT_PERTURBATIONS,
  ENV_CATALOG,
  GRID_PRESETS,
  GymEnvironment,
} from './engine/environments';
import { generateStarterCheckpoints, loadCheckpoints, saveCheckpoints } from './engine/storage';
import {
  AgentDiagnostics,
  AlgoId,
  Checkpoint,
  EnvFrameState,
  EnvId,
  EnvPerturbations,
  EpisodeMetric,
  FullEvalReport,
  GridBrush,
  GridLayout,
  GridPresetId,
  Hyperparams,
} from './engine/types';
import { ArenaView } from './views/ArenaView';
import { CheckpointsView } from './views/CheckpointsView';
import { EvaluateView } from './views/EvaluateView';
import { TrainSpeed, TrainView } from './views/TrainView';

type WorkspaceTab = 'train' | 'evaluate' | 'arena' | 'checkpoints';

export default function App() {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('train');

  // Active training session configuration
  const [envId, setEnvId] = useState<EnvId>('cartpole');
  const [algoId, setAlgoId] = useState<AlgoId>('neuroevo');
  const [hyperparams, setHyperparams] = useState<Hyperparams>({ ...DEFAULT_HYPERPARAMS });
  const [perturbations, setPerturbations] = useState<EnvPerturbations>({
    ...DEFAULT_PERTURBATIONS,
  });
  const [curriculumEnabled, setCurriculumEnabled] = useState(false);
  const [curriculumLevel, setCurriculumLevel] = useState(0);
  const [gridLayout, setGridLayout] = useState<GridLayout>({ ...DEFAULT_GRID_LAYOUT });
  const [gridBrush, setGridBrush] = useState<GridBrush>('wall');

  // Live training runtime state
  const [isTraining, setIsTraining] = useState(false);
  const [speed, setSpeed] = useState<TrainSpeed>('5x');
  const [manualMode, setManualMode] = useState(false);
  const [metrics, setMetrics] = useState<EpisodeMetric[]>([]);
  const [saveFeedback, setSaveFeedback] = useState<string | null>(null);

  // Persistent checkpoints & evaluation state
  const [checkpoints, setCheckpoints] = useState<Checkpoint[]>(() => loadCheckpoints());
  const [evalTargetId, setEvalTargetId] = useState<string>('live-session');
  const [evalReport, setEvalReport] = useState<FullEvalReport | null>(null);

  // Mutable engine refs for smooth animation & fast synchronous batches
  const envRef = useRef<GymEnvironment>(createEnvironment('cartpole', DEFAULT_GRID_LAYOUT));
  const agentRef = useRef<RLAgent>(createAgent('neuroevo', 'cartpole', DEFAULT_HYPERPARAMS));
  const obsRef = useRef<number[]>([]);
  const epCountRef = useRef(0);
  const epLossAccRef = useRef(0);
  const epStepsRef = useRef(0);
  const epRewardRef = useRef(0);
  const recentWindowRef = useRef<number[]>([]);
  const curriculumLevelRef = useRef(0);

  const [frame, setFrame] = useState<EnvFrameState>(() => {
    const init = envRef.current.reset(DEFAULT_HYPERPARAMS.seed, DEFAULT_PERTURBATIONS);
    obsRef.current = init.obs;
    agentRef.current.startEpisode(DEFAULT_HYPERPARAMS.seed);
    return init.frame;
  });
  const [diagnostics, setDiagnostics] = useState<AgentDiagnostics>(() =>
    agentRef.current.getDiagnostics(obsRef.current)
  );
  const [gridHeatmap, setGridHeatmap] = useState<Record<string, GridHeatmapCell> | undefined>(
    undefined
  );

  useEffect(() => {
    saveCheckpoints(checkpoints);
  }, [checkpoints]);

  const computeEffectivePerturbations = useCallback(
    (base: EnvPerturbations, currEnabled: boolean, currLvl: number): EnvPerturbations => {
      if (!currEnabled) return base;
      return {
        ...base,
        obsNoise: Math.max(base.obsNoise, currLvl * 0.14),
        gravityScale: Math.max(base.gravityScale, 1.0 + currLvl * 0.35),
        windForce: Math.abs(base.windForce) > 0.01 ? base.windForce : currLvl * 0.85,
      };
    },
    []
  );

  const refreshHeatmap = useCallback((layout: GridLayout) => {
    if (agentRef.current.getGridValueMap) {
      setGridHeatmap(agentRef.current.getGridValueMap(layout));
    } else {
      setGridHeatmap(undefined);
    }
  }, []);

  const rebuildSession = useCallback(
    (
      nextEnvId: EnvId,
      nextAlgoId: AlgoId,
      nextHp: Hyperparams,
      nextPert: EnvPerturbations,
      nextGrid: GridLayout,
      existingAgent?: RLAgent,
      existingMetrics?: EpisodeMetric[]
    ) => {
      setIsTraining(false);
      setManualMode(false);
      const env = createEnvironment(nextEnvId, nextGrid);
      const agent = existingAgent || createAgent(nextAlgoId, nextEnvId, nextHp, nextGrid);
      envRef.current = env;
      agentRef.current = agent;

      const restoredMetrics = existingMetrics ? [...existingMetrics] : [];
      epCountRef.current =
        restoredMetrics.length > 0 ? restoredMetrics[restoredMetrics.length - 1].episode : 0;
      recentWindowRef.current = restoredMetrics.slice(-10).map((m) => m.reward);
      epLossAccRef.current = 0;
      epStepsRef.current = 0;
      epRewardRef.current = 0;
      curriculumLevelRef.current = 0;
      setCurriculumLevel(0);

      const seed = nextHp.seed + epCountRef.current * 17;
      const init = env.reset(seed, nextPert);
      obsRef.current = init.obs;
      agent.startEpisode(seed);

      setMetrics(restoredMetrics);
      setFrame(init.frame);
      setDiagnostics(agent.getDiagnostics(init.obs));
      if (nextEnvId === 'gridworld' && agent.getGridValueMap) {
        setGridHeatmap(agent.getGridValueMap(nextGrid));
      } else {
        setGridHeatmap(undefined);
      }
    },
    []
  );

  const finalizeEpisode = useCallback(
    (solved: boolean, lastFrame: EnvFrameState): EpisodeMetric => {
      epCountRef.current += 1;
      const totalReward = epRewardRef.current;
      const steps = epStepsRef.current;
      const endLoss = agentRef.current.endEpisode(totalReward);
      const lossOrError = endLoss || epLossAccRef.current / Math.max(1, steps);

      recentWindowRef.current.push(totalReward);
      if (recentWindowRef.current.length > 10) recentWindowRef.current.shift();
      const ma =
        recentWindowRef.current.reduce((a, b) => a + b, 0) / recentWindowRef.current.length;

      // Adaptive curriculum progression: ramp up when MA nears threshold, ease back slightly if struggling
      if (curriculumEnabled) {
        const thresh = ENV_CATALOG[envId].solvedThreshold;
        const progress = thresh > 0 ? ma / thresh : ma >= thresh ? 1 : 0.4;
        if (progress >= 0.78) {
          curriculumLevelRef.current = Math.min(1, curriculumLevelRef.current + 0.08);
        } else if (progress < 0.45) {
          curriculumLevelRef.current = Math.max(0, curriculumLevelRef.current - 0.04);
        }
      }

      const metric: EpisodeMetric = {
        episode: epCountRef.current,
        reward: totalReward,
        movingAvg: ma,
        steps,
        epsilon: agentRef.current.getEpsilon(),
        lossOrError,
        solved,
        regret: lastFrame.cumulativeRegret,
        curriculumLevel: curriculumEnabled ? curriculumLevelRef.current : 0,
      };

      epLossAccRef.current = 0;
      epStepsRef.current = 0;
      epRewardRef.current = 0;
      const nextSeed = hyperparams.seed + epCountRef.current * 17;
      const effPert = computeEffectivePerturbations(
        perturbations,
        curriculumEnabled,
        curriculumLevelRef.current
      );
      const resetRes = envRef.current.reset(nextSeed, effPert);
      obsRef.current = resetRes.obs;
      agentRef.current.startEpisode(nextSeed);

      return metric;
    },
    [hyperparams.seed, perturbations, curriculumEnabled, envId, computeEffectivePerturbations]
  );

  const runSingleEpisodeSync = useCallback((): {
    metric: EpisodeMetric;
    finalFrame: EnvFrameState;
  } => {
    const maxSteps = ENV_CATALOG[envId].maxSteps;
    let lastFrame = envRef.current.getFrame();
    let solved = false;
    for (let i = 0; i < maxSteps; i++) {
      const action = agentRef.current.selectAction(obsRef.current, false);
      const res = envRef.current.step(action);
      const stepErr = agentRef.current.observeStep(
        obsRef.current,
        action,
        res.reward,
        res.obs,
        res.done
      );
      obsRef.current = res.obs;
      epLossAccRef.current += stepErr;
      epStepsRef.current += 1;
      epRewardRef.current += res.reward;
      lastFrame = res.frame;
      solved = res.solved;
      if (res.done) break;
    }
    const metric = finalizeEpisode(solved, lastFrame);
    return { metric, finalFrame: lastFrame };
  }, [envId, finalizeEpisode]);

  // Fast batch training burst (+50 or +200 episodes instantaneously)
  const handleRunBatchEpisodes = useCallback(
    (count: number) => {
      const batchMetrics: EpisodeMetric[] = [];
      let lastFrame = envRef.current.getFrame();
      for (let i = 0; i < count; i++) {
        const { metric, finalFrame } = runSingleEpisodeSync();
        batchMetrics.push(metric);
        lastFrame = finalFrame;
      }
      setFrame(lastFrame);
      setDiagnostics(agentRef.current.getDiagnostics(obsRef.current));
      setCurriculumLevel(curriculumLevelRef.current);
      setMetrics((prev) => [...prev, ...batchMetrics].slice(-300));
      if (envId === 'gridworld') refreshHeatmap(gridLayout);
    },
    [envId, gridLayout, refreshHeatmap, runSingleEpisodeSync]
  );

  // Live training loop
  useEffect(() => {
    if (!isTraining || manualMode) return;

    const intervalMs = speed === '1x' ? 42 : speed === '5x' ? 28 : 24;
    const timer = window.setInterval(() => {
      const newMetrics: EpisodeMetric[] = [];
      let displayFrame = envRef.current.getFrame();

      if (speed === '1x' || speed === '5x') {
        const stepsPerTick = speed === '1x' ? 1 : 5;
        for (let s = 0; s < stepsPerTick; s++) {
          const action = agentRef.current.selectAction(obsRef.current, false);
          const res = envRef.current.step(action);
          const stepErr = agentRef.current.observeStep(
            obsRef.current,
            action,
            res.reward,
            res.obs,
            res.done
          );
          obsRef.current = res.obs;
          epLossAccRef.current += stepErr;
          epStepsRef.current += 1;
          epRewardRef.current += res.reward;
          displayFrame = res.frame;
          if (res.done) {
            newMetrics.push(finalizeEpisode(res.solved, res.frame));
            break;
          }
        }
      } else {
        const epsPerTick = speed === '25x' ? 1 : 8;
        for (let e = 0; e < epsPerTick; e++) {
          const { metric, finalFrame } = runSingleEpisodeSync();
          newMetrics.push(metric);
          displayFrame = finalFrame;
        }
      }

      setFrame(displayFrame);
      setDiagnostics(agentRef.current.getDiagnostics(obsRef.current));
      if (newMetrics.length > 0) {
        setCurriculumLevel(curriculumLevelRef.current);
        setMetrics((prev) => [...prev, ...newMetrics].slice(-300));
        if (envId === 'gridworld') {
          refreshHeatmap(gridLayout);
        }
      }
    }, intervalMs);

    return () => window.clearInterval(timer);
  }, [
    isTraining,
    manualMode,
    speed,
    envId,
    gridLayout,
    finalizeEpisode,
    runSingleEpisodeSync,
    refreshHeatmap,
  ]);

  const handleManualAction = useCallback(
    (action: number) => {
      const res = envRef.current.step(action);
      obsRef.current = res.obs;
      setFrame(res.frame);
      setDiagnostics(agentRef.current.getDiagnostics(res.obs));
      if (res.done) {
        window.setTimeout(() => {
          const nextSeed = hyperparams.seed + Math.floor(Math.random() * 10000);
          const resetRes = envRef.current.reset(nextSeed, perturbations);
          obsRef.current = resetRes.obs;
          setFrame(resetRes.frame);
        }, 550);
      }
    },
    [hyperparams.seed, perturbations]
  );

  // Full keyboard bindings across all 6 environments when Manual Control is active
  useEffect(() => {
    if (!manualMode || activeTab !== 'train') return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      if (envId === 'cartpole') {
        if (e.key === 'ArrowLeft' || e.key === 'a' || e.key === 'A') {
          e.preventDefault();
          handleManualAction(0);
        } else if (e.key === 'ArrowRight' || e.key === 'd' || e.key === 'D') {
          e.preventDefault();
          handleManualAction(1);
        }
      } else if (envId === 'gridworld') {
        if (e.key === 'ArrowUp' || e.key === 'w' || e.key === 'W') {
          e.preventDefault();
          handleManualAction(0);
        } else if (e.key === 'ArrowRight' || e.key === 'd' || e.key === 'D') {
          e.preventDefault();
          handleManualAction(1);
        } else if (e.key === 'ArrowDown' || e.key === 's' || e.key === 'S') {
          e.preventDefault();
          handleManualAction(2);
        } else if (e.key === 'ArrowLeft' || e.key === 'a' || e.key === 'A') {
          e.preventDefault();
          handleManualAction(3);
        }
      } else if (envId === 'lander') {
        if (e.key === 'ArrowUp' || e.key === 'w' || e.key === 'W') {
          e.preventDefault();
          handleManualAction(2);
        } else if (e.key === 'ArrowLeft' || e.key === 'a' || e.key === 'A') {
          e.preventDefault();
          handleManualAction(1);
        } else if (e.key === 'ArrowRight' || e.key === 'd' || e.key === 'D') {
          e.preventDefault();
          handleManualAction(3);
        } else if (e.key === ' ' || e.key === 'ArrowDown') {
          e.preventDefault();
          handleManualAction(0);
        }
      } else if (envId === 'mountaincar') {
        if (e.key === 'ArrowLeft' || e.key === 'a' || e.key === 'A') {
          e.preventDefault();
          handleManualAction(0);
        } else if (e.key === 'ArrowDown' || e.key === 's' || e.key === 'S' || e.key === ' ') {
          e.preventDefault();
          handleManualAction(1);
        } else if (e.key === 'ArrowRight' || e.key === 'd' || e.key === 'D') {
          e.preventDefault();
          handleManualAction(2);
        }
      } else if (envId === 'pendulum') {
        if (e.key === 'ArrowLeft' || e.key === 'a' || e.key === 'A') {
          e.preventDefault();
          handleManualAction(0);
        } else if (e.key === 'q' || e.key === 'Q') {
          e.preventDefault();
          handleManualAction(1);
        } else if (e.key === ' ' || e.key === 's' || e.key === 'S') {
          e.preventDefault();
          handleManualAction(2);
        } else if (e.key === 'e' || e.key === 'E') {
          e.preventDefault();
          handleManualAction(3);
        } else if (e.key === 'ArrowRight' || e.key === 'd' || e.key === 'D') {
          e.preventDefault();
          handleManualAction(4);
        }
      } else if (envId === 'bandit') {
        const num = parseInt(e.key, 10);
        if (num >= 1 && num <= 8) {
          e.preventDefault();
          handleManualAction(num - 1);
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [manualMode, activeTab, envId, handleManualAction]);

  const handleSelectEnv = (nextEnv: EnvId) => {
    const nextAlgo = ENV_CATALOG[nextEnv].compatibleAlgos.includes(algoId)
      ? algoId
      : ENV_CATALOG[nextEnv].defaultAlgo;
    setEnvId(nextEnv);
    setAlgoId(nextAlgo);
    rebuildSession(nextEnv, nextAlgo, hyperparams, perturbations, gridLayout);
  };

  const handleSelectAlgo = (nextAlgo: AlgoId) => {
    setAlgoId(nextAlgo);
    rebuildSession(envId, nextAlgo, hyperparams, perturbations, gridLayout);
  };

  const handleChangeHyperparams = (patch: Partial<Hyperparams>) => {
    const next = { ...hyperparams, ...patch };
    setHyperparams(next);
    agentRef.current.updateHyperparams(next);
  };

  const handleChangePerturbations = (patch: Partial<EnvPerturbations>) => {
    setPerturbations((prev) => ({ ...prev, ...patch }));
  };

  const handleStepEpisode = () => {
    const { metric, finalFrame } = runSingleEpisodeSync();
    setFrame(finalFrame);
    setDiagnostics(agentRef.current.getDiagnostics(obsRef.current));
    setCurriculumLevel(curriculumLevelRef.current);
    setMetrics((prev) => [...prev, metric].slice(-300));
    if (envId === 'gridworld') refreshHeatmap(gridLayout);
  };

  const handleGridCellClick = (row: number, col: number) => {
    if (envId !== 'gridworld') return;
    const key = `${row},${col}`;
    const isStart = row === gridLayout.start[0] && col === gridLayout.start[1];
    const isGoal = row === gridLayout.goal[0] && col === gridLayout.goal[1];

    let nextStart: [number, number] = [...gridLayout.start];
    let nextGoal: [number, number] = [...gridLayout.goal];
    let nextWalls = gridLayout.walls.filter((k) => k !== key);
    let nextHazards = gridLayout.hazards.filter((k) => k !== key);

    if (gridBrush === 'start' && !isGoal) {
      nextStart = [row, col];
    } else if (gridBrush === 'goal' && !isStart) {
      nextGoal = [row, col];
    } else if (gridBrush === 'wall' && !isStart && !isGoal) {
      if (!gridLayout.walls.includes(key)) nextWalls = [...nextWalls, key];
    } else if (gridBrush === 'hazard' && !isStart && !isGoal) {
      if (!gridLayout.hazards.includes(key)) nextHazards = [...nextHazards, key];
    }

    const nextLayout: GridLayout = {
      ...gridLayout,
      start: nextStart,
      goal: nextGoal,
      walls: nextWalls,
      hazards: nextHazards,
    };
    setGridLayout(nextLayout);
    if (envRef.current.setGridLayout) {
      envRef.current.setGridLayout(nextLayout);
      const resetRes = envRef.current.reset(hyperparams.seed, perturbations);
      obsRef.current = resetRes.obs;
      setFrame(resetRes.frame);
    }
  };

  const handleSelectGridPreset = (presetId: GridPresetId) => {
    const preset = GRID_PRESETS[presetId].layout;
    const cloned: GridLayout = {
      ...preset,
      start: [...preset.start],
      goal: [...preset.goal],
      walls: [...preset.walls],
      hazards: [...preset.hazards],
    };
    setGridLayout(cloned);
    rebuildSession('gridworld', algoId, hyperparams, perturbations, cloned);
  };

  const buildLiveCheckpointSnapshot = useCallback(
    (id = 'live-session', customName?: string, notes?: string): Checkpoint => {
      const epCount = metrics.length > 0 ? metrics[metrics.length - 1].episode : 0;
      const ma = metrics.length > 0 ? metrics[metrics.length - 1].movingAvg : 0;
      const best = metrics.length > 0 ? Math.max(...metrics.map((m) => m.reward)) : 0;
      const recent20 = metrics.slice(-20);
      const sr =
        recent20.length > 0
          ? (recent20.filter((m) => m.solved).length / recent20.length) * 100
          : 0;
      return {
        id,
        name:
          customName ||
          `Live Session (${ENV_CATALOG[envId].shortName} · ${ALGO_CATALOG[algoId].shortName})`,
        notes,
        envId,
        algoId,
        createdAt: new Date().toISOString(),
        episodesTrained: epCount,
        movingAvgReward: ma,
        bestReward: best,
        solveRate: sr,
        hyperparams: { ...hyperparams },
        serializedAgent: agentRef.current.serialize(),
        recentMetrics: metrics.slice(-120),
        gridLayout: envId === 'gridworld' ? gridLayout : undefined,
      };
    },
    [envId, algoId, hyperparams, metrics, gridLayout]
  );

  const activeLiveCheckpoint = useMemo(
    () => buildLiveCheckpointSnapshot('live-session'),
    [buildLiveCheckpointSnapshot]
  );

  const handleSaveCheckpoint = (customName?: string, notes?: string) => {
    const epCount = metrics.length > 0 ? metrics[metrics.length - 1].episode : 0;
    const defaultName = `${ENV_CATALOG[envId].shortName} ${ALGO_CATALOG[algoId].shortName} Ep ${epCount}`;
    const snap = buildLiveCheckpointSnapshot(`cp-${Date.now()}`, customName || defaultName, notes);
    setCheckpoints((prev) => [snap, ...prev]);
    setSaveFeedback(`Saved "${snap.name}"`);
    window.setTimeout(() => setSaveFeedback(null), 2600);
  };

  const handleLoadCheckpoint = (cp: Checkpoint) => {
    const layout = cp.gridLayout || DEFAULT_GRID_LAYOUT;
    const agent = deserializeAgent(cp.serializedAgent, cp.hyperparams, layout);
    setEnvId(cp.envId);
    setAlgoId(cp.algoId);
    setHyperparams({ ...DEFAULT_HYPERPARAMS, ...cp.hyperparams });
    if (cp.gridLayout) setGridLayout(cp.gridLayout);
    rebuildSession(
      cp.envId,
      cp.algoId,
      { ...DEFAULT_HYPERPARAMS, ...cp.hyperparams },
      perturbations,
      layout,
      agent,
      cp.recentMetrics
    );
    setActiveTab('train');
  };

  const handleEvaluateCheckpoint = (cp: Checkpoint) => {
    setEvalTargetId(cp.id);
    setEvalReport(null);
    setActiveTab('evaluate');
  };

  const handleApplySweepWinner = (
    nextEnvId: EnvId,
    nextAlgoId: AlgoId,
    patch: Partial<Hyperparams>
  ) => {
    const nextHp = { ...hyperparams, ...patch };
    setEnvId(nextEnvId);
    setAlgoId(nextAlgoId);
    setHyperparams(nextHp);
    rebuildSession(nextEnvId, nextAlgoId, nextHp, perturbations, gridLayout);
    setActiveTab('train');
  };

  const handleTopBarAction = () => {
    if (activeTab === 'train') {
      if (manualMode) setManualMode(false);
      setIsTraining((t) => !t);
    } else {
      setActiveTab('train');
      setManualMode(false);
      setIsTraining(true);
    }
  };

  const navItems: { id: WorkspaceTab; label: string }[] = [
    { id: 'train', label: 'Train' },
    { id: 'evaluate', label: 'Evaluate' },
    { id: 'arena', label: 'Arena' },
    { id: 'checkpoints', label: 'Checkpoints' },
  ];

  const effectivePerturbations = useMemo(
    () => computeEffectivePerturbations(perturbations, curriculumEnabled, curriculumLevel),
    [perturbations, curriculumEnabled, curriculumLevel, computeEffectivePerturbations]
  );

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-slate-900 flex flex-col">
      {/* Strict 1-Row, 3-Zone Top Bar Contract */}
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white">
        <div className="mx-auto flex h-14 max-w-[1440px] items-center justify-between gap-8 px-4 lg:px-6">
          <button
            type="button"
            onClick={() => setActiveTab('train')}
            className="font-display text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            BenchGym
          </button>

          <nav className="flex items-center gap-6 overflow-x-auto" aria-label="Primary workspaces">
            {navItems.map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`relative py-4 text-sm font-medium transition-colors whitespace-nowrap shrink-0 ${
                    active ? 'text-slate-900' : 'text-slate-500 hover:text-slate-900'
                  }`}
                >
                  {item.label}
                  {active && <span className="absolute right-0 bottom-0 left-0 h-0.5 bg-blue-600" />}
                </button>
              );
            })}
          </nav>

          <div className="shrink-0">
            <button
              type="button"
              onClick={handleTopBarAction}
              className={`rounded-md px-4 py-2 text-xs font-medium text-white transition-colors whitespace-nowrap shrink-0 ${
                activeTab === 'train' && isTraining
                  ? 'bg-amber-600 hover:bg-amber-700'
                  : 'bg-blue-600 hover:bg-blue-700'
              }`}
            >
              {activeTab === 'train' && isTraining ? 'Pause Training' : 'Start Training'}
            </button>
          </div>
        </div>
      </header>

      <div className="flex-1">
        {activeTab === 'train' && (
          <TrainView
            envId={envId}
            algoId={algoId}
            hyperparams={hyperparams}
            perturbations={effectivePerturbations}
            curriculumEnabled={curriculumEnabled}
            curriculumLevel={curriculumLevel}
            isTraining={isTraining}
            speed={speed}
            manualMode={manualMode}
            frame={frame}
            diagnostics={diagnostics}
            metrics={metrics}
            gridHeatmap={gridHeatmap}
            gridBrush={gridBrush}
            onSelectEnv={handleSelectEnv}
            onSelectAlgo={handleSelectAlgo}
            onChangeHyperparams={handleChangeHyperparams}
            onChangePerturbations={handleChangePerturbations}
            onToggleCurriculum={() => {
              setCurriculumEnabled((c) => {
                const next = !c;
                if (!next) {
                  curriculumLevelRef.current = 0;
                  setCurriculumLevel(0);
                }
                return next;
              });
            }}
            onChangeSpeed={setSpeed}
            onToggleManualMode={() => {
              setIsTraining(false);
              setManualMode((m) => !m);
            }}
            onManualAction={handleManualAction}
            onStepEpisode={handleStepEpisode}
            onRunBatchEpisodes={handleRunBatchEpisodes}
            onResetAgent={() =>
              rebuildSession(envId, algoId, hyperparams, perturbations, gridLayout)
            }
            onSelectGridPreset={handleSelectGridPreset}
            onChangeGridBrush={setGridBrush}
            onGridCellClick={handleGridCellClick}
            onSaveCheckpoint={handleSaveCheckpoint}
            saveFeedback={saveFeedback}
          />
        )}

        {activeTab === 'evaluate' && (
          <EvaluateView
            checkpoints={checkpoints}
            activeLiveCheckpoint={activeLiveCheckpoint}
            selectedTargetId={evalTargetId}
            onSelectTargetId={(id) => {
              setEvalTargetId(id);
              setEvalReport(null);
            }}
            report={evalReport}
            onReportGenerated={setEvalReport}
          />
        )}

        {activeTab === 'arena' && (
          <ArenaView
            checkpoints={checkpoints}
            activeLiveCheckpoint={activeLiveCheckpoint}
            onApplySweepWinner={handleApplySweepWinner}
          />
        )}

        {activeTab === 'checkpoints' && (
          <CheckpointsView
            checkpoints={checkpoints}
            onLoadCheckpoint={handleLoadCheckpoint}
            onEvaluateCheckpoint={handleEvaluateCheckpoint}
            onDeleteCheckpoint={(id) =>
              setCheckpoints((prev) => prev.filter((cp) => cp.id !== id))
            }
            onUpdateCheckpointMeta={(id, name, notes) =>
              setCheckpoints((prev) =>
                prev.map((cp) => (cp.id === id ? { ...cp, name, notes } : cp))
              )
            }
            onImportCheckpoint={(cp) => setCheckpoints((prev) => [cp, ...prev])}
            onRestoreStarters={() => {
              const starters = generateStarterCheckpoints();
              setCheckpoints((prev) => {
                const existingIds = new Set(prev.map((p) => p.id));
                const toAdd = starters.filter((s) => !existingIds.has(s.id));
                return [...toAdd, ...prev];
              });
            }}
          />
        )}
      </div>
    </div>
  );
}
