import React, { useEffect, useMemo, useState } from 'react';
import { Download, Pause, Play, SkipBack, SkipForward } from 'lucide-react';
import { DegradationCurveChart, RewardHistogram } from '../components/Charts';
import { SimulationCanvas } from '../components/SimulationCanvas';
import {
  ALGO_CATALOG,
  DEFAULT_GRID_LAYOUT,
  DEFAULT_HYPERPARAMS,
  ENV_CATALOG,
} from '../engine/environments';
import { getStressConditions, runFullEvaluation } from '../engine/evaluator';
import { downloadFile } from '../engine/storage';
import {
  Checkpoint,
  FullEvalReport,
  RecordedEpisode,
  StressConditionId,
} from '../engine/types';

interface EvaluateViewProps {
  checkpoints: Checkpoint[];
  activeLiveCheckpoint: Checkpoint;
  selectedTargetId: string;
  onSelectTargetId: (id: string) => void;
  report: FullEvalReport | null;
  onReportGenerated: (report: FullEvalReport) => void;
}

export const EvaluateView: React.FC<EvaluateViewProps> = ({
  checkpoints,
  activeLiveCheckpoint,
  selectedTargetId,
  onSelectTargetId,
  report,
  onReportGenerated,
}) => {
  const [episodesPerCond, setEpisodesPerCond] = useState(20);
  const [baseSeed, setBaseSeed] = useState(1000);
  const [activeCondition, setActiveCondition] = useState<StressConditionId>('nominal');
  const [outcomeFilter, setOutcomeFilter] = useState<'all' | 'pass' | 'fail'>('all');

  // Replay state
  const [selectedEpIdx, setSelectedEpIdx] = useState(0);
  const [replayFrameIdx, setReplayFrameIdx] = useState(0);
  const [isReplaying, setIsReplaying] = useState(false);
  const [replayRate, setReplayRate] = useState<0.5 | 1 | 2>(1);

  const selectableTargets = useMemo(() => {
    const list: Checkpoint[] = [activeLiveCheckpoint, ...checkpoints];
    const heuristicBaseline: Checkpoint = {
      id: `baseline-heuristic-${activeLiveCheckpoint.envId}`,
      name: `${ENV_CATALOG[activeLiveCheckpoint.envId].shortName} Heuristic Reference`,
      envId: activeLiveCheckpoint.envId,
      algoId: 'heuristic',
      createdAt: new Date().toISOString(),
      episodesTrained: 0,
      movingAvgReward: 0,
      bestReward: 0,
      solveRate: 0,
      hyperparams: DEFAULT_HYPERPARAMS,
      serializedAgent: { algoId: 'heuristic', envId: activeLiveCheckpoint.envId, state: {} },
      recentMetrics: [],
      gridLayout: activeLiveCheckpoint.gridLayout || DEFAULT_GRID_LAYOUT,
    };
    const randomBaseline: Checkpoint = {
      id: `baseline-random-${activeLiveCheckpoint.envId}`,
      name: `${ENV_CATALOG[activeLiveCheckpoint.envId].shortName} Random Floor`,
      envId: activeLiveCheckpoint.envId,
      algoId: 'random',
      createdAt: new Date().toISOString(),
      episodesTrained: 0,
      movingAvgReward: 0,
      bestReward: 0,
      solveRate: 0,
      hyperparams: DEFAULT_HYPERPARAMS,
      serializedAgent: { algoId: 'random', envId: activeLiveCheckpoint.envId, state: {} },
      recentMetrics: [],
      gridLayout: activeLiveCheckpoint.gridLayout || DEFAULT_GRID_LAYOUT,
    };
    return [...list, heuristicBaseline, randomBaseline];
  }, [activeLiveCheckpoint, checkpoints]);

  const targetCheckpoint =
    selectableTargets.find((c) => c.id === selectedTargetId) || selectableTargets[0];

  const handleRunSuite = () => {
    const nextReport = runFullEvaluation(targetCheckpoint, episodesPerCond, baseSeed);
    onReportGenerated(nextReport);
    setActiveCondition('nominal');
    setSelectedEpIdx(0);
    setReplayFrameIdx(0);
    setIsReplaying(false);
  };

  useEffect(() => {
    if (!report && targetCheckpoint) {
      const initial = runFullEvaluation(targetCheckpoint, 20, 1000);
      onReportGenerated(initial);
    }
  }, [report, targetCheckpoint, onReportGenerated]);

  const activeConditionSummary = report?.conditions.find((c) => c.condition === activeCondition);
  const filteredEpisodes = useMemo(() => {
    if (!activeConditionSummary) return [];
    return activeConditionSummary.episodes.filter((ep) => {
      if (outcomeFilter === 'pass') return ep.solved;
      if (outcomeFilter === 'fail') return !ep.solved;
      return true;
    });
  }, [activeConditionSummary, outcomeFilter]);

  const selectedEpisode: RecordedEpisode | null =
    filteredEpisodes[selectedEpIdx] || activeConditionSummary?.episodes[0] || null;

  const activePerturbations = useMemo(() => {
    if (!report) return undefined;
    return getStressConditions(report.envId).find((c) => c.id === activeCondition)?.perturbations;
  }, [report, activeCondition]);

  useEffect(() => {
    if (!isReplaying || !selectedEpisode) return;
    const delay = Math.round(46 / replayRate);
    const timer = window.setInterval(() => {
      setReplayFrameIdx((prev) => {
        if (prev >= selectedEpisode.frames.length - 1) {
          setIsReplaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, delay);
    return () => window.clearInterval(timer);
  }, [isReplaying, selectedEpisode, replayRate]);

  const handleExportCsv = () => {
    if (!report) return;
    const rows = [
      ['condition', 'seed', 'total_reward', 'steps', 'solved', 'outcome_category'].join(','),
      ...report.conditions.flatMap((c) =>
        c.episodes.map((e) =>
          [
            c.condition,
            e.seed,
            e.totalReward.toFixed(3),
            e.steps,
            e.solved,
            `"${e.outcomeCategory}"`,
          ].join(',')
        )
      ),
    ];
    downloadFile(
      `benchgym-eval-${report.envId}-${report.baseSeed}.csv`,
      rows.join('\n'),
      'text/csv'
    );
  };

  const handleExportJson = () => {
    if (!report) return;
    const slim = {
      ...report,
      conditions: report.conditions.map(({ episodes, ...summary }) => ({
        ...summary,
        episodeCount: episodes.length,
        seeds: episodes.map((e) => ({
          seed: e.seed,
          totalReward: e.totalReward,
          steps: e.steps,
          solved: e.solved,
          outcomeCategory: e.outcomeCategory,
        })),
      })),
    };
    downloadFile(
      `benchgym-eval-${report.envId}-${report.baseSeed}.json`,
      JSON.stringify(slim, null, 2),
      'application/json'
    );
  };

  return (
    <div className="mx-auto w-full max-w-[1440px] space-y-6 px-4 py-6 lg:px-6">
      {/* Evaluation Harness Configuration Bar */}
      <section className="rounded-lg border border-slate-200 bg-white p-5">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="flex flex-wrap items-end gap-4">
            <div className="min-w-[260px]">
              <label
                htmlFor="eval-policy"
                className="block text-xs font-medium text-slate-600 mb-1.5"
              >
                Policy Under Evaluation
              </label>
              <select
                id="eval-policy"
                value={targetCheckpoint.id}
                onChange={(e) => onSelectTargetId(e.target.value)}
                className="w-full rounded-md border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-900 focus:border-blue-600 focus:outline-none"
              >
                {selectableTargets.map((cp) => (
                  <option key={cp.id} value={cp.id}>
                    {cp.name} ({ENV_CATALOG[cp.envId].shortName} · {ALGO_CATALOG[cp.algoId].shortName})
                  </option>
                ))}
              </select>
            </div>

            <div>
              <span className="block text-xs font-medium text-slate-600 mb-1.5">
                Episodes / Condition
              </span>
              <div className="flex items-center gap-1 rounded-md bg-slate-100 p-1">
                {[10, 20, 40].map((n) => (
                  <button
                    key={n}
                    type="button"
                    onClick={() => setEpisodesPerCond(n)}
                    className={`rounded px-3 py-1 text-xs font-mono font-medium transition-colors ${
                      episodesPerCond === n
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {n}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <label htmlFor="eval-seed" className="block text-xs font-medium text-slate-600 mb-1.5">
                Base Seed
              </label>
              <input
                id="eval-seed"
                type="number"
                value={baseSeed}
                onChange={(e) => setBaseSeed(Math.max(1, Number(e.target.value) || 1))}
                className="w-28 rounded-md border border-slate-200 px-3 py-1.5 font-mono text-xs tabular-nums text-slate-900 focus:border-blue-600 focus:outline-none"
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleRunSuite}
              className="rounded-md bg-blue-600 px-4 py-2 text-xs font-medium text-white hover:bg-blue-700 transition-colors whitespace-nowrap"
            >
              Run Stress &amp; CI Suite
            </button>
            <button
              type="button"
              onClick={handleExportCsv}
              disabled={!report}
              className="flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40 whitespace-nowrap"
            >
              <Download className="h-3.5 w-3.5" />
              Export CSV
            </button>
            <button
              type="button"
              onClick={handleExportJson}
              disabled={!report}
              className="flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40 whitespace-nowrap"
            >
              <Download className="h-3.5 w-3.5" />
              JSON
            </button>
          </div>
        </div>
      </section>

      {report && (
        <>
          {/* Stress-Test Matrix Summary Table with 95% CI & CVaR10 */}
          <section className="rounded-lg border border-slate-200 bg-white">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-5 py-4">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  Stress-Test Robustness Matrix
                </h2>
                <div className="mt-0.5 flex flex-wrap items-center gap-2 text-xs text-slate-500">
                  <span>{report.checkpointName}</span>
                  <span aria-hidden="true">·</span>
                  <span>{ENV_CATALOG[report.envId].name}</span>
                  <span aria-hidden="true">·</span>
                  <span className="font-mono tabular-nums">
                    {report.episodesPerCondition * 4} deterministic rollouts (seed {report.baseSeed})
                  </span>
                </div>
              </div>
              <div className="text-right">
                <div className="text-[11px] font-medium text-slate-500">Stress Retention</div>
                <div className="font-mono text-xl font-semibold tabular-nums text-slate-900">
                  {report.robustnessScore.toFixed(1)}%
                </div>
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50/70 text-[11px] font-medium text-slate-500">
                    <th className="px-5 py-2.5">Condition</th>
                    <th className="px-4 py-2.5 text-right">Mean ± 95% CI</th>
                    <th className="px-4 py-2.5 text-right">CVaR 10%</th>
                    <th className="px-4 py-2.5 text-right">Median</th>
                    <th className="px-4 py-2.5 text-right">Min / Max</th>
                    <th className="px-4 py-2.5 text-right">Pass Rate</th>
                    <th className="px-4 py-2.5 text-right">Avg Steps</th>
                    <th className="px-5 py-2.5 text-right">Verdict</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {report.conditions.map((cond) => {
                    const isSelected = cond.condition === activeCondition;
                    const verdict =
                      cond.passRate >= 80
                        ? { text: 'Pass', cls: 'text-emerald-700' }
                        : cond.passRate >= 40
                        ? { text: 'Degraded', cls: 'text-amber-700' }
                        : { text: 'Fail', cls: 'text-red-700' };
                    return (
                      <tr
                        key={cond.condition}
                        onClick={() => {
                          setActiveCondition(cond.condition);
                          setSelectedEpIdx(0);
                          setReplayFrameIdx(0);
                          setIsReplaying(false);
                        }}
                        className={`cursor-pointer transition-colors ${
                          isSelected ? 'bg-blue-50/60' : 'hover:bg-slate-50'
                        }`}
                      >
                        <td className="px-5 py-3">
                          <div className="font-medium text-slate-900">{cond.label}</div>
                          <div className="text-[11px] text-slate-500">{cond.description}</div>
                        </td>
                        <td className="px-4 py-3 text-right font-mono tabular-nums text-slate-900">
                          {cond.meanReward.toFixed(1)}{' '}
                          <span className="text-slate-400">± {cond.ci95.toFixed(1)}</span>
                        </td>
                        <td className="px-4 py-3 text-right font-mono tabular-nums text-slate-700">
                          {cond.cvar10.toFixed(1)}
                        </td>
                        <td className="px-4 py-3 text-right font-mono tabular-nums text-slate-700">
                          {cond.medianReward.toFixed(1)}
                        </td>
                        <td className="px-4 py-3 text-right font-mono tabular-nums text-slate-600">
                          {cond.minReward.toFixed(1)} / {cond.maxReward.toFixed(1)}
                        </td>
                        <td className="px-4 py-3 text-right font-mono font-medium tabular-nums text-slate-900">
                          {cond.passRate.toFixed(0)}%
                        </td>
                        <td className="px-4 py-3 text-right font-mono tabular-nums text-slate-600">
                          {cond.avgSteps.toFixed(1)}
                        </td>
                        <td className={`px-5 py-3 text-right font-medium ${verdict.cls}`}>
                          {verdict.text}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          {/* Continuous Stress Degradation Curve + Failure Mode Breakdown */}
          <section className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="rounded-lg border border-slate-200 bg-white p-5 lg:col-span-7">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">
                    Continuous Stress Degradation Curve
                  </h3>
                  <p className="text-xs text-slate-500">
                    Mean return with 95% confidence band across 0% to 100% combined perturbation intensity
                  </p>
                </div>
              </div>
              <DegradationCurveChart
                points={report.degradationCurve}
                solvedThreshold={ENV_CATALOG[report.envId].solvedThreshold}
              />
            </div>

            <div className="rounded-lg border border-slate-200 bg-white p-5 lg:col-span-5 space-y-3">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  Outcome &amp; Failure Mode Breakdown
                </h3>
                <p className="text-xs text-slate-500">
                  Categorized terminal reasons under {activeConditionSummary?.label}
                </p>
              </div>
              {activeConditionSummary && (
                <div className="space-y-2.5 pt-1">
                  {Object.entries(activeConditionSummary.outcomeCounts)
                    .sort((a, b) => b[1] - a[1])
                    .map(([category, count]) => {
                      const pct = (count / activeConditionSummary.episodes.length) * 100;
                      const isPositive =
                        category.includes('Balanced') ||
                        category.includes('Reached') ||
                        category.includes('Soft') ||
                        category.includes('Stabilized') ||
                        category.includes('Converged');
                      return (
                        <div key={category} className="space-y-1">
                          <div className="flex items-center justify-between text-xs">
                            <span className="font-medium text-slate-800">{category}</span>
                            <span className="font-mono tabular-nums text-slate-600">
                              {count} ({pct.toFixed(0)}%)
                            </span>
                          </div>
                          <div className="h-2 w-full overflow-hidden rounded-xs bg-slate-100">
                            <div
                              className={`h-full ${isPositive ? 'bg-emerald-600' : 'bg-slate-500'}`}
                              style={{ width: `${pct}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                </div>
              )}
            </div>
          </section>

          {/* Lower Split: Histogram & Episode Inspector (Left) + Replay Theatre (Right) */}
          <section className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="rounded-lg border border-slate-200 bg-white lg:col-span-6 flex flex-col">
              <div className="border-b border-slate-200 p-5">
                <div className="mb-3">
                  <h3 className="text-sm font-semibold text-slate-900">
                    Return Distribution — {activeConditionSummary?.label}
                  </h3>
                  <p className="text-xs text-slate-500">
                    Blue bars meet or exceed target threshold ({ENV_CATALOG[report.envId].solvedThreshold})
                  </p>
                </div>
                {activeConditionSummary && (
                  <RewardHistogram
                    rewards={activeConditionSummary.episodes.map((e) => e.totalReward)}
                    solvedThreshold={ENV_CATALOG[report.envId].solvedThreshold}
                    mean={activeConditionSummary.meanReward}
                  />
                )}
              </div>

              <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3">
                <span className="text-xs font-semibold text-slate-900">
                  Evaluated Episodes ({filteredEpisodes.length})
                </span>
                <div className="flex items-center gap-1 rounded-md bg-slate-100 p-0.5">
                  {(['all', 'pass', 'fail'] as const).map((f) => (
                    <button
                      key={f}
                      type="button"
                      onClick={() => {
                        setOutcomeFilter(f);
                        setSelectedEpIdx(0);
                        setReplayFrameIdx(0);
                        setIsReplaying(false);
                      }}
                      className={`rounded px-2.5 py-1 text-[11px] font-medium capitalize transition-colors ${
                        outcomeFilter === f
                          ? 'bg-white text-slate-900 shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {f}
                    </button>
                  ))}
                </div>
              </div>

              <div className="max-h-[260px] overflow-y-auto">
                {filteredEpisodes.length === 0 ? (
                  <div className="px-5 py-8 text-center text-xs text-slate-500">
                    No episodes match the selected filter under this condition.
                  </div>
                ) : (
                  <table className="w-full text-left text-xs">
                    <thead className="sticky top-0 bg-slate-50 text-[11px] text-slate-500 border-b border-slate-200">
                      <tr>
                        <th className="px-5 py-2">Seed</th>
                        <th className="px-4 py-2 text-right">Return</th>
                        <th className="px-4 py-2 text-right">Steps</th>
                        <th className="px-5 py-2 text-right">Outcome</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {filteredEpisodes.map((ep, idx) => {
                        const active = selectedEpisode?.seed === ep.seed;
                        return (
                          <tr
                            key={ep.seed}
                            onClick={() => {
                              setSelectedEpIdx(idx);
                              setReplayFrameIdx(0);
                              setIsReplaying(false);
                            }}
                            className={`cursor-pointer transition-colors ${
                              active ? 'bg-blue-50/70' : 'hover:bg-slate-50'
                            }`}
                          >
                            <td className="px-5 py-2 font-mono tabular-nums text-slate-700">
                              #{ep.seed}
                            </td>
                            <td className="px-4 py-2 text-right font-mono font-medium tabular-nums text-slate-900">
                              {ep.totalReward.toFixed(2)}
                            </td>
                            <td className="px-4 py-2 text-right font-mono tabular-nums text-slate-600">
                              {ep.steps}
                            </td>
                            <td
                              className={`px-5 py-2 text-right font-medium ${
                                ep.solved ? 'text-emerald-700' : 'text-red-600'
                              }`}
                            >
                              {ep.outcomeCategory}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                )}
              </div>
            </div>

            {/* Right 6 cols: Interactive Trajectory Replay Theatre */}
            <div className="rounded-lg border border-slate-200 bg-white p-5 lg:col-span-6 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">Episode Trajectory Replay</h3>
                  <div className="mt-0.5 flex items-center gap-2 text-xs text-slate-500 font-mono tabular-nums">
                    {selectedEpisode ? (
                      <>
                        <span>Seed #{selectedEpisode.seed}</span>
                        <span>·</span>
                        <span>Return {selectedEpisode.totalReward.toFixed(2)}</span>
                        <span>·</span>
                        <span>
                          Frame {replayFrameIdx} / {Math.max(0, selectedEpisode.frames.length - 1)}
                        </span>
                      </>
                    ) : (
                      <span>Select an episode row to inspect its rollout</span>
                    )}
                  </div>
                </div>

                <div className="flex items-center gap-1 rounded-md bg-slate-100 p-0.5">
                  {([0.5, 1, 2] as const).map((r) => (
                    <button
                      key={r}
                      type="button"
                      onClick={() => setReplayRate(r)}
                      className={`rounded px-2 py-1 font-mono text-[11px] font-medium transition-colors ${
                        replayRate === r
                          ? 'bg-white text-slate-900 shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {r}x
                    </button>
                  ))}
                </div>
              </div>

              {selectedEpisode && (
                <>
                  <SimulationCanvas
                    frame={
                      selectedEpisode.frames[
                        Math.min(replayFrameIdx, selectedEpisode.frames.length - 1)
                      ]
                    }
                    perturbations={activePerturbations}
                    showOverlay={true}
                  />

                  <div className="space-y-3 pt-1">
                    <input
                      type="range"
                      min={0}
                      max={Math.max(0, selectedEpisode.frames.length - 1)}
                      value={Math.min(replayFrameIdx, selectedEpisode.frames.length - 1)}
                      onChange={(e) => {
                        setIsReplaying(false);
                        setReplayFrameIdx(Number(e.target.value));
                      }}
                      className="w-full"
                    />

                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() => {
                            setIsReplaying(false);
                            setReplayFrameIdx((f) => Math.max(0, f - 1));
                          }}
                          className="rounded-md border border-slate-200 p-2 text-slate-700 hover:bg-slate-50"
                          aria-label="Previous step"
                        >
                          <SkipBack className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            if (replayFrameIdx >= selectedEpisode.frames.length - 1) {
                              setReplayFrameIdx(0);
                            }
                            setIsReplaying((p) => !p);
                          }}
                          className="flex items-center gap-1.5 rounded-md bg-slate-900 px-3.5 py-2 text-xs font-medium text-white hover:bg-slate-800 whitespace-nowrap"
                        >
                          {isReplaying ? (
                            <>
                              <Pause className="h-3.5 w-3.5" />
                              Pause
                            </>
                          ) : (
                            <>
                              <Play className="h-3.5 w-3.5" />
                              Replay
                            </>
                          )}
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            setIsReplaying(false);
                            setReplayFrameIdx((f) =>
                              Math.min(selectedEpisode.frames.length - 1, f + 1)
                            );
                          }}
                          className="rounded-md border border-slate-200 p-2 text-slate-700 hover:bg-slate-50"
                          aria-label="Next step"
                        >
                          <SkipForward className="h-3.5 w-3.5" />
                        </button>
                      </div>

                      <span className="font-mono text-xs tabular-nums text-slate-500">
                        Action:{' '}
                        {ENV_CATALOG[report.envId].actionNames[
                          selectedEpisode.frames[
                            Math.min(replayFrameIdx, selectedEpisode.frames.length - 1)
                          ].lastAction
                        ] ?? 'Init'}
                      </span>
                    </div>
                  </div>
                </>
              )}
            </div>
          </section>
        </>
      )}
    </div>
  );
};
