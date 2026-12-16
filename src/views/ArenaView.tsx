import React, { useEffect, useMemo, useState } from 'react';
import { Pause, Play, RefreshCw, Sliders } from 'lucide-react';
import { PolicyRadarChart, SweepCurvesChart } from '../components/Charts';
import { SimulationCanvas } from '../components/SimulationCanvas';
import { createAgent, deserializeAgent, RLAgent } from '../engine/agents';
import {
  ALGO_CATALOG,
  DEFAULT_GRID_LAYOUT,
  DEFAULT_HYPERPARAMS,
  DEFAULT_PERTURBATIONS,
  ENV_CATALOG,
} from '../engine/environments';
import {
  ArenaPolicyMetrics,
  runArenaComparison,
  runHyperparameterSweep,
  runRecordedEpisode,
  SweepParamKey,
} from '../engine/evaluator';
import { AlgoId, Checkpoint, EnvId, Hyperparams, RecordedEpisode, SweepTrialResult } from '../engine/types';

interface ArenaViewProps {
  checkpoints: Checkpoint[];
  activeLiveCheckpoint: Checkpoint;
  onApplySweepWinner: (envId: EnvId, algoId: AlgoId, patch: Partial<Hyperparams>) => void;
}

const ARENA_COLORS = ['#2563EB', '#0891B2', '#D97706', '#16A34A'];

interface CandidatePolicy {
  id: string;
  name: string;
  algoId: AlgoId;
  buildAgent: () => RLAgent;
}

export const ArenaView: React.FC<ArenaViewProps> = ({
  checkpoints,
  activeLiveCheckpoint,
  onApplySweepWinner,
}) => {
  const [mode, setMode] = useState<'arena' | 'sweep'>('arena');
  const [envId, setEnvId] = useState<EnvId>(activeLiveCheckpoint.envId);
  const [benchEpisodes, setBenchEpisodes] = useState(20);
  const [baseSeed, setBaseSeed] = useState(500);

  // Build available policies for chosen environment
  const candidates = useMemo<CandidatePolicy[]>(() => {
    const list: CandidatePolicy[] = [];
    if (activeLiveCheckpoint.envId === envId) {
      list.push({
        id: activeLiveCheckpoint.id,
        name: `Active: ${activeLiveCheckpoint.name}`,
        algoId: activeLiveCheckpoint.algoId,
        buildAgent: () =>
          deserializeAgent(
            activeLiveCheckpoint.serializedAgent,
            activeLiveCheckpoint.hyperparams,
            activeLiveCheckpoint.gridLayout
          ),
      });
    }
    checkpoints
      .filter((c) => c.envId === envId)
      .forEach((cp) => {
        list.push({
          id: cp.id,
          name: cp.name,
          algoId: cp.algoId,
          buildAgent: () =>
            deserializeAgent(cp.serializedAgent, cp.hyperparams, cp.gridLayout),
        });
      });

    list.push({
      id: `heuristic-${envId}`,
      name: `${ENV_CATALOG[envId].shortName} Heuristic`,
      algoId: 'heuristic',
      buildAgent: () => createAgent('heuristic', envId, DEFAULT_HYPERPARAMS, DEFAULT_GRID_LAYOUT),
    });
    list.push({
      id: `random-${envId}`,
      name: `${ENV_CATALOG[envId].shortName} Random Floor`,
      algoId: 'random',
      buildAgent: () => createAgent('random', envId, DEFAULT_HYPERPARAMS, DEFAULT_GRID_LAYOUT),
    });
    return list;
  }, [envId, checkpoints, activeLiveCheckpoint]);

  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [results, setResults] = useState<ArenaPolicyMetrics[]>([]);

  // Live side-by-side race state
  const [raceSeed, setRaceSeed] = useState(777);
  const [raceEpA, setRaceEpA] = useState<RecordedEpisode | null>(null);
  const [raceEpB, setRaceEpB] = useState<RecordedEpisode | null>(null);
  const [raceFrameIdx, setRaceFrameIdx] = useState(0);
  const [isRacing, setIsRacing] = useState(false);

  // Hyperparameter sweep state
  const [sweepEnvId, setSweepEnvId] = useState<EnvId>('cartpole');
  const [sweepAlgoId, setSweepAlgoId] = useState<AlgoId>('neuroevo');
  const [sweepParam, setSweepParam] = useState<SweepParamKey>('mutationStd');
  const [sweepEpisodes, setSweepEpisodes] = useState(40);
  const [sweepResults, setSweepResults] = useState<SweepTrialResult[]>([]);

  // Sync default selected policy IDs when env changes
  useEffect(() => {
    const defaults = candidates.slice(0, Math.min(3, candidates.length)).map((c) => c.id);
    setSelectedIds(defaults);
  }, [envId, candidates.length]);

  const selectedCandidates = useMemo(
    () => candidates.filter((c) => selectedIds.includes(c.id)),
    [candidates, selectedIds]
  );

  const executeBenchmark = () => {
    const active = selectedCandidates.length >= 2 ? selectedCandidates : candidates.slice(0, 2);
    const payload = active.map((c, idx) => ({
      id: c.id,
      name: c.name,
      algoId: c.algoId,
      color: ARENA_COLORS[idx % ARENA_COLORS.length],
      agent: c.buildAgent(),
    }));
    const metrics = runArenaComparison(envId, payload, benchEpisodes, baseSeed, DEFAULT_GRID_LAYOUT);
    setResults(metrics);

    // Also prepare synchronized race for top 2 selected policies
    if (active.length >= 2) {
      const epA = runRecordedEpisode(
        envId,
        active[0].buildAgent(),
        raceSeed,
        'nominal',
        DEFAULT_PERTURBATIONS,
        DEFAULT_GRID_LAYOUT
      );
      const epB = runRecordedEpisode(
        envId,
        active[1].buildAgent(),
        raceSeed,
        'nominal',
        DEFAULT_PERTURBATIONS,
        DEFAULT_GRID_LAYOUT
      );
      setRaceEpA(epA);
      setRaceEpB(epB);
      setRaceFrameIdx(0);
      setIsRacing(false);
    }
  };

  // Auto-run comparison when env changes and candidates are ready
  useEffect(() => {
    if (selectedCandidates.length >= 2) {
      executeBenchmark();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [envId, selectedIds.join(',')]);

  const runNewRaceSeed = (nextSeed: number) => {
    setRaceSeed(nextSeed);
    const active = selectedCandidates.length >= 2 ? selectedCandidates : candidates.slice(0, 2);
    if (active.length < 2) return;
    setRaceEpA(
      runRecordedEpisode(
        envId,
        active[0].buildAgent(),
        nextSeed,
        'nominal',
        DEFAULT_PERTURBATIONS,
        DEFAULT_GRID_LAYOUT
      )
    );
    setRaceEpB(
      runRecordedEpisode(
        envId,
        active[1].buildAgent(),
        nextSeed,
        'nominal',
        DEFAULT_PERTURBATIONS,
        DEFAULT_GRID_LAYOUT
      )
    );
    setRaceFrameIdx(0);
    setIsRacing(true);
  };

  const maxRaceLen = Math.max(raceEpA?.frames.length ?? 1, raceEpB?.frames.length ?? 1);

  useEffect(() => {
    if (!isRacing) return;
    const timer = window.setInterval(() => {
      setRaceFrameIdx((prev) => {
        if (prev >= maxRaceLen - 1) {
          setIsRacing(false);
          return prev;
        }
        return prev + 1;
      });
    }, 45);
    return () => window.clearInterval(timer);
  }, [isRacing, maxRaceLen]);

  const togglePolicySelection = (id: string) => {
    setSelectedIds((prev) => {
      if (prev.includes(id)) {
        return prev.length > 2 ? prev.filter((x) => x !== id) : prev;
      }
      if (prev.length >= 4) return prev;
      return [...prev, id];
    });
  };

  // Sweep helper values per parameter
  const sweepPresetValues: Record<SweepParamKey, number[]> = {
    learningRate: [0.05, 0.15, 0.3, 0.5],
    epsilon: [0.1, 0.25, 0.45, 0.7],
    discountFactor: [0.85, 0.92, 0.96, 0.99],
    mutationStd: [0.12, 0.25, 0.4, 0.6],
    ucbC: [0.5, 1.0, 1.6, 2.4],
  };

  const handleRunSweep = () => {
    const vals = sweepPresetValues[sweepParam];
    const trials = runHyperparameterSweep(
      sweepEnvId,
      sweepAlgoId,
      DEFAULT_HYPERPARAMS,
      sweepParam,
      vals,
      sweepEpisodes,
      DEFAULT_GRID_LAYOUT
    );
    setSweepResults(trials);
  };

  const bestSweepTrial = useMemo(() => {
    if (sweepResults.length === 0) return null;
    return [...sweepResults].sort((a, b) => b.finalMovingAvg - a.finalMovingAvg)[0];
  }, [sweepResults]);

  const SWEEP_COLORS = ['#2563EB', '#0891B2', '#D97706', '#16A34A'];

  return (
    <div className="mx-auto w-full max-w-[1440px] space-y-6 px-4 py-6 lg:px-6">
      {/* Sub-mode Switcher */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900">
            Policy Arena &amp; Hyperparameter Sweeps
          </h1>
          <p className="mt-0.5 text-xs text-slate-500">
            Benchmark policies head-to-head on identical seeds or sweep learning parameters empirically.
          </p>
        </div>

        <div className="flex items-center gap-1 rounded-lg bg-slate-200/70 p-1">
          <button
            type="button"
            onClick={() => setMode('arena')}
            className={`rounded-md px-3.5 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
              mode === 'arena'
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Head-to-Head Arena
          </button>
          <button
            type="button"
            onClick={() => setMode('sweep')}
            className={`rounded-md px-3.5 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
              mode === 'sweep'
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Hyperparameter Sweep
          </button>
        </div>
      </div>

      {mode === 'arena' ? (
        <>
          {/* Arena Configuration Panel */}
          <section className="rounded-lg border border-slate-200 bg-white p-5 space-y-4">
            <div className="flex flex-wrap items-end justify-between gap-4">
              <div className="flex flex-wrap items-end gap-4">
                <div>
                  <span className="block text-xs font-medium text-slate-600 mb-1.5">
                    Environment
                  </span>
                  <div className="flex flex-wrap items-center gap-1 rounded-md bg-slate-100 p-1">
                    {(Object.keys(ENV_CATALOG) as EnvId[]).map((id) => (
                      <button
                        key={id}
                        type="button"
                        onClick={() => setEnvId(id)}
                        className={`rounded px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                          envId === id
                            ? 'bg-white text-slate-900 shadow-xs'
                            : 'text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        {ENV_CATALOG[id].shortName}
                      </button>
                    ))}
                  </div>
                </div>

                <div>
                  <label htmlFor="arena-eps" className="block text-xs font-medium text-slate-600 mb-1.5">
                    Episodes / Policy
                  </label>
                  <select
                    id="arena-eps"
                    value={benchEpisodes}
                    onChange={(e) => setBenchEpisodes(Number(e.target.value))}
                    className="rounded-md border border-slate-200 bg-white px-3 py-1.5 font-mono text-xs text-slate-900"
                  >
                    <option value={10}>10</option>
                    <option value={20}>20</option>
                    <option value={40}>40</option>
                  </select>
                </div>

                <div>
                  <label htmlFor="arena-seed" className="block text-xs font-medium text-slate-600 mb-1.5">
                    Seed
                  </label>
                  <input
                    id="arena-seed"
                    type="number"
                    value={baseSeed}
                    onChange={(e) => setBaseSeed(Math.max(1, Number(e.target.value) || 1))}
                    className="w-24 rounded-md border border-slate-200 px-2.5 py-1.5 font-mono text-xs tabular-nums text-slate-900"
                  />
                </div>
              </div>

              <button
                type="button"
                onClick={executeBenchmark}
                className="rounded-md bg-blue-600 px-4 py-2 text-xs font-medium text-white hover:bg-blue-700 transition-colors whitespace-nowrap"
              >
                Run Arena Benchmark
              </button>
            </div>

            {/* Policy Selection Checkboxes */}
            <div className="border-t border-slate-200 pt-3">
              <div className="mb-2 text-xs font-medium text-slate-600">
                Select 2 to 4 Policies to Compare ({selectedIds.length} selected)
              </div>
              <div className="flex flex-wrap gap-2">
                {candidates.map((cand) => {
                  const selIdx = selectedIds.indexOf(cand.id);
                  const active = selIdx !== -1;
                  return (
                    <button
                      key={cand.id}
                      type="button"
                      onClick={() => togglePolicySelection(cand.id)}
                      className={`flex items-center gap-2 rounded-md border px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                        active
                          ? 'border-slate-900 bg-slate-900 text-white'
                          : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                      }`}
                    >
                      {active && (
                        <span
                          className="inline-block h-2 w-2 rounded-full"
                          style={{ backgroundColor: ARENA_COLORS[selIdx % ARENA_COLORS.length] }}
                        />
                      )}
                      {cand.name}
                    </button>
                  );
                })}
              </div>
            </div>
          </section>

          {/* Radar Chart + Comparative Benchmark Table */}
          {results.length > 0 && (
            <section className="grid grid-cols-1 gap-6 lg:grid-cols-12">
              <div className="rounded-lg border border-slate-200 bg-white p-5 lg:col-span-5">
                <h2 className="text-sm font-semibold text-slate-900">
                  Multi-Axis Policy Profile
                </h2>
                <p className="text-xs text-slate-500 mb-3">
                  Normalized 0–100 benchmark across return, pass rate, stability, stress retention, and efficiency
                </p>
                <PolicyRadarChart policies={results} />
                <div className="mt-3 flex flex-wrap justify-center gap-x-4 gap-y-1.5 text-xs text-slate-700">
                  {results.map((r) => (
                    <span key={r.id} className="flex items-center gap-1.5">
                      <span
                        className="inline-block h-2.5 w-2.5 rounded-xs"
                        style={{ backgroundColor: r.color }}
                      />
                      {r.name}
                    </span>
                  ))}
                </div>
              </div>

              <div className="rounded-lg border border-slate-200 bg-white lg:col-span-7 flex flex-col">
                <div className="border-b border-slate-200 px-5 py-4">
                  <h2 className="text-sm font-semibold text-slate-900">
                    Head-to-Head Leaderboard
                  </h2>
                  <p className="text-xs text-slate-500">
                    Evaluated on identical deterministic seed sets ({benchEpisodes} nominal + {benchEpisodes} adverse trials each)
                  </p>
                </div>
                <div className="overflow-x-auto flex-1">
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr className="border-b border-slate-200 bg-slate-50/70 text-[11px] font-medium text-slate-500">
                        <th className="px-5 py-2.5">Policy</th>
                        <th className="px-4 py-2.5 text-right">Mean ± Std</th>
                        <th className="px-4 py-2.5 text-right">Pass Rate</th>
                        <th className="px-4 py-2.5 text-right">Stress Retention</th>
                        <th className="px-5 py-2.5 text-right">Avg Steps</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200">
                      {[...results]
                        .sort((a, b) => b.meanReward - a.meanReward)
                        .map((row) => (
                          <tr key={row.id} className="hover:bg-slate-50">
                            <td className="px-5 py-3">
                              <div className="flex items-center gap-2">
                                <span
                                  className="inline-block h-2.5 w-2.5 shrink-0 rounded-xs"
                                  style={{ backgroundColor: row.color }}
                                />
                                <div>
                                  <div className="font-medium text-slate-900">{row.name}</div>
                                  <div className="text-[11px] text-slate-500">
                                    {ALGO_CATALOG[row.algoId].name}
                                  </div>
                                </div>
                              </div>
                            </td>
                            <td className="px-4 py-3 text-right font-mono font-medium tabular-nums text-slate-900">
                              {row.meanReward.toFixed(1)}{' '}
                              <span className="font-normal text-slate-400">
                                ± {row.stdReward.toFixed(1)}
                              </span>
                            </td>
                            <td className="px-4 py-3 text-right font-mono tabular-nums text-slate-800">
                              {row.passRate.toFixed(0)}%
                            </td>
                            <td className="px-4 py-3 text-right font-mono tabular-nums text-slate-800">
                              {row.noiseRetention.toFixed(0)}%
                            </td>
                            <td className="px-5 py-3 text-right font-mono tabular-nums text-slate-600">
                              {row.avgSteps.toFixed(1)}
                            </td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </section>
          )}

          {/* Synchronized Side-by-Side Live Race */}
          {raceEpA && raceEpB && selectedCandidates.length >= 2 && (
            <section className="rounded-lg border border-slate-200 bg-white p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h2 className="text-sm font-semibold text-slate-900">
                    Synchronized Side-by-Side Rollout
                  </h2>
                  <p className="text-xs text-slate-500 font-mono tabular-nums">
                    Identical Seed #{raceSeed} · Frame {raceFrameIdx} / {Math.max(0, maxRaceLen - 1)}
                  </p>
                </div>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => {
                      if (raceFrameIdx >= maxRaceLen - 1) setRaceFrameIdx(0);
                      setIsRacing((r) => !r);
                    }}
                    className="flex items-center gap-1.5 rounded-md bg-slate-900 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-slate-800 whitespace-nowrap"
                  >
                    {isRacing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                    {isRacing ? 'Pause Race' : 'Play Race'}
                  </button>
                  <button
                    type="button"
                    onClick={() => runNewRaceSeed(raceSeed + 17)}
                    className="flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap"
                  >
                    <RefreshCw className="h-3.5 w-3.5" />
                    New Seed
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                <SimulationCanvas
                  frame={raceEpA.frames[Math.min(raceFrameIdx, raceEpA.frames.length - 1)]}
                  compact
                  label={selectedCandidates[0].name}
                />
                <SimulationCanvas
                  frame={raceEpB.frames[Math.min(raceFrameIdx, raceEpB.frames.length - 1)]}
                  compact
                  label={selectedCandidates[1].name}
                />
              </div>

              <input
                type="range"
                min={0}
                max={Math.max(0, maxRaceLen - 1)}
                value={Math.min(raceFrameIdx, Math.max(0, maxRaceLen - 1))}
                onChange={(e) => {
                  setIsRacing(false);
                  setRaceFrameIdx(Number(e.target.value));
                }}
                className="w-full"
              />
            </section>
          )}
        </>
      ) : (
        /* Hyperparameter Sweep Workspace */
        <section className="space-y-6">
          <div className="rounded-lg border border-slate-200 bg-white p-5">
            <div className="flex flex-wrap items-end justify-between gap-4">
              <div className="flex flex-wrap items-end gap-4">
                <div>
                  <label htmlFor="sw-env" className="block text-xs font-medium text-slate-600 mb-1.5">
                    Environment
                  </label>
                  <select
                    id="sw-env"
                    value={sweepEnvId}
                    onChange={(e) => {
                      const nextEnv = e.target.value as EnvId;
                      setSweepEnvId(nextEnv);
                      setSweepAlgoId(ENV_CATALOG[nextEnv].defaultAlgo);
                      setSweepResults([]);
                    }}
                    className="rounded-md border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-900"
                  >
                    {(Object.keys(ENV_CATALOG) as EnvId[]).map((id) => (
                      <option key={id} value={id}>
                        {ENV_CATALOG[id].name}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label htmlFor="sw-algo" className="block text-xs font-medium text-slate-600 mb-1.5">
                    Algorithm
                  </label>
                  <select
                    id="sw-algo"
                    value={sweepAlgoId}
                    onChange={(e) => {
                      setSweepAlgoId(e.target.value as AlgoId);
                      setSweepResults([]);
                    }}
                    className="rounded-md border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-900"
                  >
                    {ENV_CATALOG[sweepEnvId].compatibleAlgos
                      .filter((a) => !ALGO_CATALOG[a].isBaseline)
                      .map((a) => (
                        <option key={a} value={a}>
                          {ALGO_CATALOG[a].name}
                        </option>
                      ))}
                  </select>
                </div>

                <div>
                  <label htmlFor="sw-param" className="block text-xs font-medium text-slate-600 mb-1.5">
                    Parameter to Sweep
                  </label>
                  <select
                    id="sw-param"
                    value={sweepParam}
                    onChange={(e) => setSweepParam(e.target.value as SweepParamKey)}
                    className="rounded-md border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-900"
                  >
                    <option value="learningRate">Learning Rate (α)</option>
                    <option value="epsilon">Initial Epsilon (ε)</option>
                    <option value="discountFactor">Discount Factor (γ)</option>
                    <option value="mutationStd">Mutation Noise (σ)</option>
                    <option value="ucbC">UCB Constant (c)</option>
                  </select>
                </div>

                <div>
                  <label htmlFor="sw-eps" className="block text-xs font-medium text-slate-600 mb-1.5">
                    Episodes / Trial
                  </label>
                  <select
                    id="sw-eps"
                    value={sweepEpisodes}
                    onChange={(e) => setSweepEpisodes(Number(e.target.value))}
                    className="rounded-md border border-slate-200 bg-white px-3 py-2 font-mono text-xs text-slate-900"
                  >
                    <option value={30}>30</option>
                    <option value={50}>50</option>
                    <option value={80}>80</option>
                  </select>
                </div>
              </div>

              <button
                type="button"
                onClick={handleRunSweep}
                className="flex items-center gap-1.5 rounded-md bg-blue-600 px-4 py-2 text-xs font-medium text-white hover:bg-blue-700 transition-colors whitespace-nowrap"
              >
                <Sliders className="h-3.5 w-3.5" />
                Run 4-Point Sweep
              </button>
            </div>
          </div>

          {sweepResults.length === 0 ? (
            <div className="rounded-lg border border-dashed border-slate-300 bg-white px-6 py-12 text-center">
              <p className="text-sm font-medium text-slate-800">No sweep trials executed yet</p>
              <p className="mt-1 text-xs text-slate-500">
                Select an environment, algorithm, and parameter above, then run a 4-point empirical sweep.
              </p>
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
              <div className="rounded-lg border border-slate-200 bg-white p-5 lg:col-span-7">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-900">
                      Sweep Learning Curves (10-Ep Moving Average)
                    </h2>
                    <p className="text-xs text-slate-500">
                      {ENV_CATALOG[sweepEnvId].name} · {ALGO_CATALOG[sweepAlgoId].name}
                    </p>
                  </div>
                  <div className="flex flex-wrap gap-3 text-[11px] font-mono text-slate-600">
                    {sweepResults.map((tr, idx) => (
                      <span key={tr.label} className="flex items-center gap-1.5">
                        <span
                          className="inline-block h-2 w-2 rounded-xs"
                          style={{ backgroundColor: SWEEP_COLORS[idx % SWEEP_COLORS.length] }}
                        />
                        {tr.paramValue}
                      </span>
                    ))}
                  </div>
                </div>
                <SweepCurvesChart
                  trials={sweepResults}
                  solvedThreshold={ENV_CATALOG[sweepEnvId].solvedThreshold}
                />
              </div>

              <div className="rounded-lg border border-slate-200 bg-white lg:col-span-5 flex flex-col">
                <div className="flex items-center justify-between border-b border-slate-200 px-5 py-4">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-900">Trial Ranking</h2>
                    <p className="text-xs text-slate-500">Sorted by final 10-episode return</p>
                  </div>
                  {bestSweepTrial && (
                    <button
                      type="button"
                      onClick={() =>
                        onApplySweepWinner(sweepEnvId, sweepAlgoId, {
                          [sweepParam]: bestSweepTrial.paramValue,
                        })
                      }
                      className="rounded-md bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800 whitespace-nowrap"
                    >
                      Apply Best ({bestSweepTrial.paramValue})
                    </button>
                  )}
                </div>
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50/70 text-[11px] font-medium text-slate-500">
                      <th className="px-5 py-2.5">Value</th>
                      <th className="px-4 py-2.5 text-right">Final MA10</th>
                      <th className="px-4 py-2.5 text-right">Best</th>
                      <th className="px-5 py-2.5 text-right">Solve Ep</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200">
                    {[...sweepResults]
                      .sort((a, b) => b.finalMovingAvg - a.finalMovingAvg)
                      .map((tr) => (
                        <tr key={tr.label} className="hover:bg-slate-50">
                          <td className="px-5 py-3 font-mono font-medium tabular-nums text-slate-900">
                            {tr.paramValue}
                          </td>
                          <td className="px-4 py-3 text-right font-mono font-medium tabular-nums text-slate-900">
                            {tr.finalMovingAvg.toFixed(1)}
                          </td>
                          <td className="px-4 py-3 text-right font-mono tabular-nums text-slate-600">
                            {tr.bestReward.toFixed(1)}
                          </td>
                          <td className="px-5 py-3 text-right font-mono tabular-nums text-slate-600">
                            {tr.episodesToSolve !== null ? `Ep ${tr.episodesToSolve}` : '—'}
                          </td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </section>
      )}
    </div>
  );
};
