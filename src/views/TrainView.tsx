import React, { useState } from 'react';
import {
  BookmarkPlus,
  Eye,
  EyeOff,
  FastForward,
  Gamepad2,
  RotateCcw,
  SkipForward,
  SlidersHorizontal,
} from 'lucide-react';
import { SecondaryMetricChart, TrainingLineChart } from '../components/Charts';
import { SimulationCanvas } from '../components/SimulationCanvas';
import { GridHeatmapCell } from '../engine/agents';
import { ALGO_CATALOG, ENV_CATALOG, GRID_PRESETS } from '../engine/environments';
import {
  AgentDiagnostics,
  AlgoId,
  EnvFrameState,
  EnvId,
  EnvPerturbations,
  EpisodeMetric,
  GridBrush,
  GridPresetId,
  Hyperparams,
} from '../engine/types';

export type TrainSpeed = '1x' | '5x' | '25x' | 'turbo';

interface TrainViewProps {
  envId: EnvId;
  algoId: AlgoId;
  hyperparams: Hyperparams;
  perturbations: EnvPerturbations;
  curriculumEnabled: boolean;
  curriculumLevel: number;
  isTraining: boolean;
  speed: TrainSpeed;
  manualMode: boolean;
  frame: EnvFrameState;
  diagnostics: AgentDiagnostics;
  metrics: EpisodeMetric[];
  gridHeatmap?: Record<string, GridHeatmapCell>;
  gridBrush: GridBrush;
  onSelectEnv: (envId: EnvId) => void;
  onSelectAlgo: (algoId: AlgoId) => void;
  onChangeHyperparams: (patch: Partial<Hyperparams>) => void;
  onChangePerturbations: (patch: Partial<EnvPerturbations>) => void;
  onToggleCurriculum: () => void;
  onChangeSpeed: (speed: TrainSpeed) => void;
  onToggleManualMode: () => void;
  onManualAction: (action: number) => void;
  onStepEpisode: () => void;
  onRunBatchEpisodes: (count: number) => void;
  onResetAgent: () => void;
  onSelectGridPreset: (preset: GridPresetId) => void;
  onChangeGridBrush: (brush: GridBrush) => void;
  onGridCellClick: (row: number, col: number) => void;
  onSaveCheckpoint: (customName?: string, notes?: string) => void;
  saveFeedback: string | null;
}

export const TrainView: React.FC<TrainViewProps> = ({
  envId,
  algoId,
  hyperparams,
  perturbations,
  curriculumEnabled,
  curriculumLevel,
  isTraining,
  speed,
  manualMode,
  frame,
  diagnostics,
  metrics,
  gridHeatmap,
  gridBrush,
  onSelectEnv,
  onSelectAlgo,
  onChangeHyperparams,
  onChangePerturbations,
  onToggleCurriculum,
  onChangeSpeed,
  onToggleManualMode,
  onManualAction,
  onStepEpisode,
  onRunBatchEpisodes,
  onResetAgent,
  onSelectGridPreset,
  onChangeGridBrush,
  onGridCellClick,
  onSaveCheckpoint,
  saveFeedback,
}) => {
  const [showOverlay, setShowOverlay] = useState(true);
  const [secondaryChannel, setSecondaryChannel] = useState<'loss' | 'epsilon' | 'steps'>('loss');
  const [showPerturbations, setShowPerturbations] = useState(false);
  const [checkpointName, setCheckpointName] = useState('');
  const [checkpointNotes, setCheckpointNotes] = useState('');

  const envMeta = ENV_CATALOG[envId];
  const algoMeta = ALGO_CATALOG[algoId];

  const totalEpisodes = metrics.length > 0 ? metrics[metrics.length - 1].episode : 0;
  const latestMovingAvg = metrics.length > 0 ? metrics[metrics.length - 1].movingAvg : 0;
  const bestReturn =
    metrics.length > 0 ? Math.max(...metrics.map((m) => m.reward)) : frame.totalReward;
  const recent20 = metrics.slice(-20);
  const solveRate =
    recent20.length > 0
      ? (recent20.filter((m) => m.solved).length / recent20.length) * 100
      : 0;
  const currentEps = metrics.length > 0 ? metrics[metrics.length - 1].epsilon : hyperparams.epsilon;

  const isSolved = totalEpisodes >= 10 && latestMovingAvg >= envMeta.solvedThreshold;

  const handleSave = (e: React.FormEvent) => {
    e.preventDefault();
    onSaveCheckpoint(checkpointName.trim() || undefined, checkpointNotes.trim() || undefined);
    setCheckpointName('');
    setCheckpointNotes('');
  };

  return (
    <div className="mx-auto flex w-full max-w-[1440px] flex-col gap-6 px-4 py-6 lg:flex-row lg:px-6">
      {/* Left Control & Hyperparameter Column */}
      <aside className="w-full shrink-0 lg:w-[320px]">
        <div className="rounded-lg border border-slate-200 bg-white">
          {/* Environment & Algorithm Selection */}
          <div className="p-4 space-y-4">
            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1.5">
                Environment (6 Domains)
              </label>
              <div className="grid grid-cols-2 gap-1.5">
                {(Object.keys(ENV_CATALOG) as EnvId[]).map((id) => {
                  const active = id === envId;
                  return (
                    <button
                      key={id}
                      type="button"
                      onClick={() => onSelectEnv(id)}
                      className={`px-2.5 py-2 text-left text-xs font-medium rounded-md border transition-colors whitespace-nowrap truncate ${
                        active
                          ? 'border-blue-600 bg-blue-50/70 text-blue-700'
                          : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                      }`}
                    >
                      {ENV_CATALOG[id].shortName}
                    </button>
                  );
                })}
              </div>
              <p className="mt-2 text-xs leading-relaxed text-slate-500">{envMeta.description}</p>
            </div>

            <div>
              <label
                htmlFor="algo-select"
                className="block text-xs font-medium text-slate-600 mb-1.5"
              >
                Training Algorithm
              </label>
              <select
                id="algo-select"
                value={algoId}
                onChange={(e) => onSelectAlgo(e.target.value as AlgoId)}
                className="w-full rounded-md border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-900 focus:border-blue-600 focus:outline-none focus:ring-2 focus:ring-blue-600/20"
              >
                {envMeta.compatibleAlgos.map((aId) => (
                  <option key={aId} value={aId}>
                    {ALGO_CATALOG[aId].name}
                  </option>
                ))}
              </select>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-500">
                {algoMeta.description}
              </p>
            </div>

            {/* Simulation Speed */}
            <div>
              <span className="block text-xs font-medium text-slate-600 mb-1.5">
                Execution Pace
              </span>
              <div className="grid grid-cols-4 gap-1 rounded-md bg-slate-100 p-1">
                {(['1x', '5x', '25x', 'turbo'] as TrainSpeed[]).map((sp) => (
                  <button
                    key={sp}
                    type="button"
                    onClick={() => onChangeSpeed(sp)}
                    className={`rounded py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                      speed === sp
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {sp === 'turbo' ? 'Turbo' : sp}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Hyperparameters */}
          <div className="border-t border-slate-200 p-4 space-y-3.5">
            <h2 className="text-xs font-semibold text-slate-900">Hyperparameters</h2>

            {(algoId === 'dqn' ||
              algoId === 'a2c' ||
              algoId === 'q_learning' ||
              algoId === 'sarsa' ||
              algoId === 'reinforce') && (
              <SliderControl
                label="Learning Rate (α)"
                value={hyperparams.learningRate}
                min={0.01}
                max={0.6}
                step={0.01}
                format={(v) => v.toFixed(2)}
                onChange={(v) => onChangeHyperparams({ learningRate: v })}
              />
            )}

            {(algoId === 'dqn' ||
              algoId === 'a2c' ||
              algoId === 'q_learning' ||
              algoId === 'sarsa' ||
              algoId === 'reinforce') &&
              envId !== 'bandit' && (
                <SliderControl
                  label="Discount Factor (γ)"
                  value={hyperparams.discountFactor}
                  min={0.8}
                  max={0.99}
                  step={0.01}
                  format={(v) => v.toFixed(2)}
                  onChange={(v) => onChangeHyperparams({ discountFactor: v })}
                />
              )}

            {(algoId === 'dqn' || algoId === 'q_learning' || algoId === 'sarsa') && (
              <>
                <SliderControl
                  label="Initial Epsilon (ε)"
                  value={hyperparams.epsilon}
                  min={0.05}
                  max={0.9}
                  step={0.05}
                  format={(v) => v.toFixed(2)}
                  onChange={(v) => onChangeHyperparams({ epsilon: v })}
                />
                <SliderControl
                  label="Epsilon Decay"
                  value={hyperparams.epsilonDecay}
                  min={0.92}
                  max={0.998}
                  step={0.002}
                  format={(v) => v.toFixed(3)}
                  onChange={(v) => onChangeHyperparams({ epsilonDecay: v })}
                />
              </>
            )}

            {algoId === 'dqn' && (
              <SliderControl
                label="Replay Batch Size"
                value={hyperparams.replayBatchSize}
                min={8}
                max={48}
                step={4}
                format={(v) => v.toFixed(0)}
                onChange={(v) => onChangeHyperparams({ replayBatchSize: v })}
              />
            )}

            {algoId === 'a2c' && (
              <SliderControl
                label="Entropy Regularization (β)"
                value={hyperparams.entropyCoef}
                min={0.0}
                max={0.12}
                step={0.005}
                format={(v) => v.toFixed(3)}
                onChange={(v) => onChangeHyperparams({ entropyCoef: v })}
              />
            )}

            {algoId === 'neuroevo' && (
              <>
                <SliderControl
                  label="Population Size"
                  value={hyperparams.populationSize}
                  min={8}
                  max={32}
                  step={2}
                  format={(v) => v.toFixed(0)}
                  onChange={(v) => onChangeHyperparams({ populationSize: v })}
                />
                <SliderControl
                  label="Mutation Noise (σ)"
                  value={hyperparams.mutationStd}
                  min={0.08}
                  max={0.75}
                  step={0.02}
                  format={(v) => v.toFixed(2)}
                  onChange={(v) => onChangeHyperparams({ mutationStd: v })}
                />
              </>
            )}

            {algoId === 'ucb1' && (
              <SliderControl
                label="Exploration Constant (c)"
                value={hyperparams.ucbC}
                min={0.2}
                max={3.5}
                step={0.1}
                format={(v) => v.toFixed(1)}
                onChange={(v) => onChangeHyperparams({ ucbC: v })}
              />
            )}

            <div className="flex items-center justify-between gap-3 pt-1">
              <label htmlFor="seed-input" className="text-xs text-slate-600">
                Random Seed
              </label>
              <input
                id="seed-input"
                type="number"
                value={hyperparams.seed}
                onChange={(e) =>
                  onChangeHyperparams({ seed: Math.max(1, Number(e.target.value) || 1) })
                }
                className="w-24 rounded-md border border-slate-200 px-2.5 py-1 text-right font-mono text-xs tabular-nums text-slate-900 focus:border-blue-600 focus:outline-none"
              />
            </div>
          </div>

          {/* Curriculum & Environment Perturbations */}
          <div className="border-t border-slate-200 p-4 space-y-3">
            <div className="flex items-center justify-between">
              <div>
                <div className="text-xs font-semibold text-slate-900">Adaptive Curriculum</div>
                <div className="text-[11px] text-slate-500">
                  {curriculumEnabled
                    ? `Active · Stress ${(curriculumLevel * 100).toFixed(0)}%`
                    : 'Auto-ramp difficulty with skill'}
                </div>
              </div>
              <button
                type="button"
                onClick={onToggleCurriculum}
                className={`rounded-md border px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap ${
                  curriculumEnabled
                    ? 'border-blue-600 bg-blue-600 text-white'
                    : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                }`}
              >
                {curriculumEnabled ? 'On' : 'Off'}
              </button>
            </div>

            {envMeta.supportsShaping && (
              <div className="flex items-center justify-between pt-2 border-t border-slate-100">
                <div>
                  <div className="text-xs font-semibold text-slate-900">Dense Reward Shaping</div>
                  <div className="text-[11px] text-slate-500">
                    {perturbations.rewardShaping !== false ? 'Energy / distance guidance' : 'Sparse terminal reward'}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() =>
                    onChangePerturbations({
                      rewardShaping: perturbations.rewardShaping === false,
                    })
                  }
                  className={`rounded-md border px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap ${
                    perturbations.rewardShaping !== false
                      ? 'border-blue-600 bg-blue-50 text-blue-700'
                      : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                  }`}
                >
                  {perturbations.rewardShaping !== false ? 'Dense' : 'Sparse'}
                </button>
              </div>
            )}

            <div className="pt-2 border-t border-slate-100">
              <button
                type="button"
                onClick={() => setShowPerturbations((s) => !s)}
                className="flex w-full items-center justify-between text-xs font-semibold text-slate-900"
              >
                <span className="flex items-center gap-1.5">
                  <SlidersHorizontal className="h-3.5 w-3.5 text-slate-500" />
                  Manual Perturbations
                </span>
                <span className="font-mono text-[11px] font-normal text-slate-500">
                  {showPerturbations ? 'Hide' : 'Adjust'}
                </span>
              </button>

              {showPerturbations && (
                <div className="mt-3.5 space-y-3">
                  <SliderControl
                    label="Observation Noise"
                    value={perturbations.obsNoise}
                    min={0}
                    max={0.3}
                    step={0.02}
                    format={(v) => `${(v * 100).toFixed(0)}%`}
                    onChange={(v) => onChangePerturbations({ obsNoise: v })}
                  />
                  <SliderControl
                    label={envMeta.perturbationLabels.gravity}
                    value={perturbations.gravityScale}
                    min={0.6}
                    max={1.6}
                    step={0.05}
                    format={(v) => `${v.toFixed(2)}x`}
                    onChange={(v) => onChangePerturbations({ gravityScale: v })}
                  />
                  <SliderControl
                    label={envMeta.perturbationLabels.wind}
                    value={perturbations.windForce}
                    min={-1.2}
                    max={1.2}
                    step={0.1}
                    format={(v) => v.toFixed(1)}
                    onChange={(v) => onChangePerturbations({ windForce: v })}
                  />
                  <button
                    type="button"
                    onClick={() =>
                      onChangePerturbations({ obsNoise: 0, gravityScale: 1.0, windForce: 0 })
                    }
                    className="text-xs font-medium text-blue-600 hover:text-blue-700"
                  >
                    Restore nominal physics
                  </button>
                </div>
              )}
            </div>
          </div>

          {/* Fast Batch Training, Manual Control & Checkpoint Save */}
          <div className="border-t border-slate-200 p-4 space-y-2.5">
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => onRunBatchEpisodes(50)}
                disabled={isTraining}
                className="flex items-center justify-center gap-1.5 rounded-md border border-blue-200 bg-blue-50/70 px-3 py-2 text-xs font-medium text-blue-700 hover:bg-blue-100 disabled:opacity-45 whitespace-nowrap"
              >
                <FastForward className="h-3.5 w-3.5" />
                Run +50 Eps
              </button>
              <button
                type="button"
                onClick={() => onRunBatchEpisodes(200)}
                disabled={isTraining}
                className="flex items-center justify-center gap-1.5 rounded-md border border-blue-200 bg-blue-50/70 px-3 py-2 text-xs font-medium text-blue-700 hover:bg-blue-100 disabled:opacity-45 whitespace-nowrap"
              >
                <FastForward className="h-3.5 w-3.5" />
                Run +200 Eps
              </button>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={onStepEpisode}
                disabled={isTraining}
                className="flex items-center justify-center gap-1.5 rounded-md border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-45 whitespace-nowrap"
              >
                <SkipForward className="h-3.5 w-3.5" />
                Step 1 Ep
              </button>
              <button
                type="button"
                onClick={onResetAgent}
                className="flex items-center justify-center gap-1.5 rounded-md border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Reset Weights
              </button>
            </div>

            <button
              type="button"
              onClick={onToggleManualMode}
              className={`flex w-full items-center justify-center gap-1.5 rounded-md border px-3 py-2 text-xs font-medium transition-colors whitespace-nowrap ${
                manualMode
                  ? 'border-blue-600 bg-blue-600 text-white'
                  : 'border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100'
              }`}
            >
              <Gamepad2 className="h-3.5 w-3.5" />
              {manualMode ? 'Exit Manual Control' : 'Take Manual Control'}
            </button>

            <form onSubmit={handleSave} className="pt-2.5 border-t border-slate-100 space-y-2">
              <input
                type="text"
                value={checkpointName}
                onChange={(e) => setCheckpointName(e.target.value)}
                placeholder={`${envMeta.shortName} ${algoMeta.shortName} Ep ${totalEpisodes}`}
                className="w-full rounded-md border border-slate-200 px-3 py-1.5 text-xs text-slate-900 placeholder:text-slate-400 focus:border-blue-600 focus:outline-none"
              />
              <input
                type="text"
                value={checkpointNotes}
                onChange={(e) => setCheckpointNotes(e.target.value)}
                placeholder="Optional experiment note..."
                className="w-full rounded-md border border-slate-200 px-3 py-1.5 text-xs text-slate-900 placeholder:text-slate-400 focus:border-blue-600 focus:outline-none"
              />
              <button
                type="submit"
                className="flex w-full items-center justify-center gap-1.5 rounded-md bg-slate-900 px-3 py-2 text-xs font-medium text-white hover:bg-slate-800 transition-colors whitespace-nowrap"
              >
                <BookmarkPlus className="h-3.5 w-3.5" />
                Save Checkpoint
              </button>
              {saveFeedback && (
                <p className="text-xs font-medium text-emerald-700">{saveFeedback}</p>
              )}
            </form>
          </div>
        </div>
      </aside>

      {/* Main Viewport & Telemetry Column */}
      <main className="min-w-0 flex-1 space-y-5">
        {/* Contextual Stage Header & KPI Strip */}
        <section className="rounded-lg border border-slate-200 bg-white">
          <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-4 border-b border-slate-200">
            <div className="min-w-0">
              <h1 className="text-lg font-semibold tracking-tight text-slate-900">
                {envMeta.name}
              </h1>
              <div className="mt-0.5 flex flex-wrap items-center gap-2 text-xs text-slate-500">
                <span>{envMeta.domain}</span>
                <span aria-hidden="true">·</span>
                <span>{algoMeta.name}</span>
                <span aria-hidden="true">·</span>
                <span className="font-mono tabular-nums">Target ≥ {envMeta.solvedThreshold}</span>
                <span aria-hidden="true">·</span>
                <span
                  className={
                    isSolved
                      ? 'font-medium text-emerald-700'
                      : isTraining
                      ? 'font-medium text-blue-700'
                      : 'text-slate-500'
                  }
                >
                  {isSolved ? 'Solved Threshold Met' : isTraining ? 'Training Active' : 'Ready'}
                </span>
              </div>
            </div>

            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => setShowOverlay((s) => !s)}
                className="flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap"
              >
                {showOverlay ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
                {showOverlay ? 'Overlays On' : 'Overlays Off'}
              </button>
            </div>
          </div>

          {/* 5-Column Tabular KPI Strip */}
          <div className="grid grid-cols-2 divide-y divide-slate-200 sm:grid-cols-5 sm:divide-x sm:divide-y-0">
            <KpiCell label="Episodes" value={totalEpisodes.toString()} unit="ep" />
            <KpiCell
              label="10-Ep Moving Avg"
              value={totalEpisodes > 0 ? latestMovingAvg.toFixed(1) : '—'}
              accent={isSolved ? 'emerald' : undefined}
            />
            <KpiCell
              label="Best Return"
              value={totalEpisodes > 0 ? bestReturn.toFixed(1) : '—'}
            />
            <KpiCell
              label="Solve Rate (20)"
              value={totalEpisodes > 0 ? `${solveRate.toFixed(0)}%` : '—'}
              accent={solveRate >= 75 ? 'emerald' : undefined}
            />
            <KpiCell
              label={
                algoId === 'neuroevo'
                  ? 'Mutation σ'
                  : algoId === 'a2c'
                  ? 'Entropy β'
                  : 'Exploration ε'
              }
              value={currentEps.toFixed(3)}
            />
          </div>
        </section>

        {/* GridWorld Map Editor & Preset Bar */}
        {envId === 'gridworld' && (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-200 bg-white px-4 py-2.5">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs font-medium text-slate-600">Map Brush:</span>
              <div className="flex items-center gap-1 rounded-md bg-slate-100 p-0.5">
                {(
                  [
                    ['wall', 'Wall'],
                    ['hazard', 'Hazard'],
                    ['start', 'Start'],
                    ['goal', 'Goal'],
                    ['erase', 'Erase'],
                  ] as const
                ).map(([b, lbl]) => (
                  <button
                    key={b}
                    type="button"
                    onClick={() => onChangeGridBrush(b)}
                    className={`rounded px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap ${
                      gridBrush === b
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs font-medium text-slate-600">Preset:</span>
              {(Object.keys(GRID_PRESETS) as GridPresetId[]).map((pid) => (
                <button
                  key={pid}
                  type="button"
                  onClick={() => onSelectGridPreset(pid)}
                  className="rounded-md border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap"
                >
                  {GRID_PRESETS[pid].label}
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Live Simulation Viewport */}
        <section className="space-y-3">
          <SimulationCanvas
            frame={frame}
            perturbations={perturbations}
            gridHeatmap={gridHeatmap}
            showOverlay={showOverlay}
            interactiveGrid={envId === 'gridworld'}
            onGridCellClick={onGridCellClick}
            onBanditArmClick={envId === 'bandit' && manualMode ? onManualAction : undefined}
          />

          {/* Live Policy Action & Critic Value Inspector */}
          <div className="rounded-lg border border-slate-200 bg-white px-4 py-3">
            <div className="flex flex-wrap items-center justify-between gap-3 mb-2.5">
              <span className="text-xs font-semibold text-slate-900">
                Live Policy Inspector
              </span>
              <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] tabular-nums text-slate-600">
                {diagnostics.valueEstimate !== undefined && (
                  <span>
                    Est. V(s):{' '}
                    <strong className="font-semibold text-slate-900">
                      {diagnostics.valueEstimate.toFixed(2)}
                    </strong>
                  </span>
                )}
                {diagnostics.bufferFillPct !== undefined && (
                  <>
                    <span className="text-slate-300">·</span>
                    <span>
                      Replay Buffer:{' '}
                      <strong className="font-semibold text-slate-900">
                        {diagnostics.bufferFillPct.toFixed(0)}%
                      </strong>
                    </span>
                  </>
                )}
                <span className="text-slate-300">·</span>
                <span>
                  Selected:{' '}
                  <strong className="font-semibold text-blue-700">
                    {envMeta.actionNames[frame.lastAction] ?? 'Init'}
                  </strong>
                </span>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
              {envMeta.actionNames.map((actName, idx) => {
                const prob = diagnostics.actionProbs[idx] ?? 0;
                const qVal = diagnostics.qValues?.[idx];
                const isSelected = frame.lastAction === idx && frame.step > 0;
                return (
                  <div key={actName} className="space-y-1">
                    <div className="flex items-center justify-between text-[11px]">
                      <span
                        className={`truncate font-medium ${
                          isSelected ? 'text-blue-700' : 'text-slate-600'
                        }`}
                      >
                        {actName}
                      </span>
                      <span className="font-mono tabular-nums text-slate-500">
                        {qVal !== undefined
                          ? `Q ${qVal.toFixed(2)}`
                          : `${(prob * 100).toFixed(0)}%`}
                      </span>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-xs bg-slate-100">
                      <div
                        className={`h-full transition-all duration-150 ${
                          isSelected ? 'bg-blue-600' : 'bg-slate-400'
                        }`}
                        style={{ width: `${Math.max(2, Math.min(100, prob * 100))}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Manual Control Bar when active */}
          {manualMode && (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-blue-200 bg-blue-50/60 px-4 py-3">
              <div className="text-xs text-slate-700">
                <span className="font-semibold text-blue-800">Manual Control Active</span>
                <span className="mx-2 text-slate-400">·</span>
                <span>{envMeta.manualHint}</span>
              </div>
              <div className="flex flex-wrap items-center gap-1.5">
                {envMeta.actionNames.map((actName, idx) => (
                  <button
                    key={actName}
                    type="button"
                    onClick={() => onManualAction(idx)}
                    className="rounded-md border border-blue-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 hover:bg-blue-600 hover:text-white transition-colors whitespace-nowrap"
                  >
                    {actName}
                  </button>
                ))}
              </div>
            </div>
          )}
        </section>

        {/* Dual-Channel Live Training Telemetry Charts */}
        <section className="grid grid-cols-1 gap-6 xl:grid-cols-12">
          <div className="rounded-lg border border-slate-200 bg-white p-5 xl:col-span-7">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-sm font-semibold text-slate-900">Episode Return Curve</h2>
                <p className="text-xs text-slate-500">
                  Raw episode return with 10-episode moving average and solved target
                </p>
              </div>
              <div className="flex items-center gap-3 text-[11px] font-mono text-slate-500">
                <span className="flex items-center gap-1.5">
                  <span className="inline-block h-0.5 w-3 bg-blue-600" />
                  MA10
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="inline-block h-0.5 w-3 bg-blue-300" />
                  Raw
                </span>
              </div>
            </div>
            <TrainingLineChart metrics={metrics} solvedThreshold={envMeta.solvedThreshold} />
          </div>

          <div className="rounded-lg border border-slate-200 bg-white p-5 xl:col-span-5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-sm font-semibold text-slate-900">Training Diagnostics</h2>
                <p className="text-xs text-slate-500">
                  {secondaryChannel === 'loss'
                    ? 'Mean Bellman TD error, critic advantage, or fitness spread'
                    : secondaryChannel === 'epsilon'
                    ? 'Exploration rate or mutation decay schedule'
                    : 'Episode duration in environment steps'}
                </p>
              </div>
              <div className="flex items-center gap-1 rounded-md bg-slate-100 p-0.5">
                {(
                  [
                    ['loss', 'Loss'],
                    ['epsilon', 'Explore'],
                    ['steps', 'Steps'],
                  ] as const
                ).map(([ch, label]) => (
                  <button
                    key={ch}
                    type="button"
                    onClick={() => setSecondaryChannel(ch)}
                    className={`rounded px-2 py-1 text-[11px] font-medium transition-colors whitespace-nowrap ${
                      secondaryChannel === ch
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>
            <SecondaryMetricChart metrics={metrics} channel={secondaryChannel} />
          </div>
        </section>
      </main>
    </div>
  );
};

const KpiCell: React.FC<{
  label: string;
  value: string;
  unit?: string;
  accent?: 'emerald';
}> = ({ label, value, unit, accent }) => (
  <div className="px-4 py-3.5">
    <div className="text-[11px] font-medium text-slate-500">{label}</div>
    <div className="mt-1 flex items-baseline gap-1">
      <span
        className={`font-mono text-xl font-semibold tabular-nums ${
          accent === 'emerald' ? 'text-emerald-700' : 'text-slate-900'
        }`}
      >
        {value}
      </span>
      {unit && <span className="font-mono text-[11px] text-slate-400">{unit}</span>}
    </div>
  </div>
);

interface SliderControlProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  format: (v: number) => string;
  onChange: (v: number) => void;
}

const SliderControl: React.FC<SliderControlProps> = ({
  label,
  value,
  min,
  max,
  step,
  format,
  onChange,
}) => (
  <div>
    <div className="mb-1 flex items-center justify-between text-xs">
      <span className="text-slate-600">{label}</span>
      <span className="font-mono font-medium tabular-nums text-slate-900">{format(value)}</span>
    </div>
    <input
      type="range"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(parseFloat(e.target.value))}
      className="w-full"
    />
  </div>
);
