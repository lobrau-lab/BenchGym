import React, { useState } from 'react';
import { ArenaPolicyMetrics } from '../engine/evaluator';
import {
  Checkpoint,
  DegradationPoint,
  EpisodeMetric,
  GridSweepCell,
  GridSweepResult,
  SweepTrialResult,
} from '../engine/types';

interface TrainingLineChartProps {
  metrics: EpisodeMetric[];
  solvedThreshold: number;
  height?: number;
}

export const TrainingLineChart: React.FC<TrainingLineChartProps> = ({
  metrics,
  solvedThreshold,
  height = 196,
}) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const w = 640;
  const h = height;
  const pad = { top: 14, right: 16, bottom: 26, left: 48 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  if (metrics.length === 0) {
    return (
      <div className="flex h-[196px] items-center justify-center rounded-md border border-dashed border-slate-200 bg-slate-50/70 text-xs text-slate-500">
        Start training, step an episode, or run a fast batch to plot learning curves.
      </div>
    );
  }

  const allVals = metrics.flatMap((m) => [m.reward, m.movingAvg]);
  allVals.push(solvedThreshold);
  const rawMin = Math.min(...allVals);
  const rawMax = Math.max(...allVals);
  const span = Math.max(1, rawMax - rawMin);
  const minY = rawMin - span * 0.08;
  const maxY = rawMax + span * 0.08;

  const toX = (i: number) =>
    pad.left + (metrics.length === 1 ? plotW / 2 : (i / (metrics.length - 1)) * plotW);
  const toY = (v: number) => pad.top + plotH - ((v - minY) / (maxY - minY)) * plotH;

  const rawPath = metrics
    .map((m, i) => `${i === 0 ? 'M' : 'L'} ${toX(i).toFixed(1)} ${toY(m.reward).toFixed(1)}`)
    .join(' ');
  const maPath = metrics
    .map((m, i) => `${i === 0 ? 'M' : 'L'} ${toX(i).toFixed(1)} ${toY(m.movingAvg).toFixed(1)}`)
    .join(' ');

  const threshY = toY(solvedThreshold);
  const yTicks = [minY, (minY + maxY) / 2, maxY];

  const hovered = hoverIdx !== null ? metrics[hoverIdx] : null;

  return (
    <div className="relative w-full select-none">
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="w-full h-auto overflow-visible"
        onMouseLeave={() => setHoverIdx(null)}
        onMouseMove={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const relX = ((e.clientX - rect.left) / rect.width) * w - pad.left;
          const idx = Math.round((relX / plotW) * (metrics.length - 1));
          if (idx >= 0 && idx < metrics.length) setHoverIdx(idx);
        }}
      >
        {yTicks.map((tick, idx) => {
          const y = toY(tick);
          return (
            <g key={idx}>
              <line
                x1={pad.left}
                x2={w - pad.right}
                y1={y}
                y2={y}
                stroke="#E2E8F0"
                strokeWidth="1"
              />
              <text
                x={pad.left - 8}
                y={y + 3}
                textAnchor="end"
                className="fill-slate-400 font-mono text-[10px]"
              >
                {tick.toFixed(Math.abs(tick) < 20 ? 1 : 0)}
              </text>
            </g>
          );
        })}

        <line
          x1={pad.left}
          x2={w - pad.right}
          y1={threshY}
          y2={threshY}
          stroke="#16A34A"
          strokeWidth="1.2"
          strokeDasharray="4 4"
        />
        <text
          x={w - pad.right}
          y={Math.max(pad.top + 10, threshY - 4)}
          textAnchor="end"
          className="fill-emerald-600 font-mono text-[10px]"
        >
          Target {solvedThreshold}
        </text>

        <path d={rawPath} fill="none" stroke="#93C5FD" strokeWidth="1.25" strokeOpacity="0.65" />
        <path d={maPath} fill="none" stroke="#2563EB" strokeWidth="2.2" />

        <text x={pad.left} y={h - 6} className="fill-slate-400 font-mono text-[10px]">
          Ep {metrics[0].episode}
        </text>
        <text
          x={w - pad.right}
          y={h - 6}
          textAnchor="end"
          className="fill-slate-400 font-mono text-[10px]"
        >
          Ep {metrics[metrics.length - 1].episode}
        </text>

        {hovered && hoverIdx !== null && (
          <g>
            <line
              x1={toX(hoverIdx)}
              x2={toX(hoverIdx)}
              y1={pad.top}
              y2={pad.top + plotH}
              stroke="#64748B"
              strokeWidth="1"
              strokeDasharray="2 2"
            />
            <circle cx={toX(hoverIdx)} cy={toY(hovered.movingAvg)} r="3.5" fill="#2563EB" />
            <circle cx={toX(hoverIdx)} cy={toY(hovered.reward)} r="2.5" fill="#60A5FA" />
          </g>
        )}
      </svg>

      {hovered && (
        <div className="pointer-events-none absolute top-2 right-2 rounded border border-slate-200 bg-white/95 px-2.5 py-1.5 text-[11px] font-mono tabular-nums text-slate-700 shadow-sm">
          Ep {hovered.episode} · Return {hovered.reward.toFixed(1)} · MA10{' '}
          {hovered.movingAvg.toFixed(1)} · {hovered.steps} steps
        </div>
      )}
    </div>
  );
};

interface SecondaryMetricChartProps {
  metrics: EpisodeMetric[];
  channel: 'loss' | 'epsilon' | 'steps';
  height?: number;
}

export const SecondaryMetricChart: React.FC<SecondaryMetricChartProps> = ({
  metrics,
  channel,
  height = 196,
}) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const w = 420;
  const h = height;
  const pad = { top: 14, right: 14, bottom: 26, left: 44 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  if (metrics.length === 0) {
    return (
      <div className="flex h-[196px] items-center justify-center rounded-md border border-dashed border-slate-200 bg-slate-50/70 text-xs text-slate-500">
        No diagnostic data recorded yet.
      </div>
    );
  }

  const getVal = (m: EpisodeMetric) =>
    channel === 'loss' ? m.lossOrError : channel === 'epsilon' ? m.epsilon : m.steps;

  const vals = metrics.map(getVal);
  const rawMin = Math.min(0, ...vals);
  const rawMax = Math.max(0.01, ...vals);
  const span = Math.max(0.01, rawMax - rawMin);
  const minY = rawMin;
  const maxY = rawMax + span * 0.1;

  const toX = (i: number) =>
    pad.left + (metrics.length === 1 ? plotW / 2 : (i / (metrics.length - 1)) * plotW);
  const toY = (v: number) => pad.top + plotH - ((v - minY) / (maxY - minY)) * plotH;

  const path = metrics
    .map((m, i) => `${i === 0 ? 'M' : 'L'} ${toX(i).toFixed(1)} ${toY(getVal(m)).toFixed(1)}`)
    .join(' ');

  const strokeColor =
    channel === 'loss' ? '#D97706' : channel === 'epsilon' ? '#0891B2' : '#475569';
  const hovered = hoverIdx !== null ? metrics[hoverIdx] : null;

  return (
    <div className="relative w-full select-none">
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="w-full h-auto overflow-visible"
        onMouseLeave={() => setHoverIdx(null)}
        onMouseMove={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const relX = ((e.clientX - rect.left) / rect.width) * w - pad.left;
          const idx = Math.round((relX / plotW) * (metrics.length - 1));
          if (idx >= 0 && idx < metrics.length) setHoverIdx(idx);
        }}
      >
        {[minY, (minY + maxY) / 2, maxY].map((tick, i) => {
          const y = toY(tick);
          return (
            <g key={i}>
              <line x1={pad.left} x2={w - pad.right} y1={y} y2={y} stroke="#E2E8F0" />
              <text
                x={pad.left - 8}
                y={y + 3}
                textAnchor="end"
                className="fill-slate-400 font-mono text-[10px]"
              >
                {tick < 10 ? tick.toFixed(2) : tick.toFixed(0)}
              </text>
            </g>
          );
        })}

        <path d={path} fill="none" stroke={strokeColor} strokeWidth="2" />

        <text x={pad.left} y={h - 6} className="fill-slate-400 font-mono text-[10px]">
          Ep {metrics[0].episode}
        </text>
        <text
          x={w - pad.right}
          y={h - 6}
          textAnchor="end"
          className="fill-slate-400 font-mono text-[10px]"
        >
          Ep {metrics[metrics.length - 1].episode}
        </text>

        {hovered && hoverIdx !== null && (
          <g>
            <line
              x1={toX(hoverIdx)}
              x2={toX(hoverIdx)}
              y1={pad.top}
              y2={pad.top + plotH}
              stroke="#64748B"
              strokeDasharray="2 2"
            />
            <circle cx={toX(hoverIdx)} cy={toY(getVal(hovered))} r="3.5" fill={strokeColor} />
          </g>
        )}
      </svg>

      {hovered && (
        <div className="pointer-events-none absolute top-2 right-2 rounded border border-slate-200 bg-white/95 px-2 py-1 text-[11px] font-mono tabular-nums text-slate-700 shadow-sm">
          Ep {hovered.episode} · {getVal(hovered).toFixed(channel === 'steps' ? 0 : 3)}
        </div>
      )}
    </div>
  );
};

interface RewardHistogramProps {
  rewards: number[];
  solvedThreshold: number;
  mean: number;
}

export const RewardHistogram: React.FC<RewardHistogramProps> = ({
  rewards,
  solvedThreshold,
  mean,
}) => {
  const w = 520;
  const h = 165;
  const pad = { top: 18, right: 16, bottom: 26, left: 36 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  if (rewards.length === 0) return null;

  const minVal = Math.min(...rewards, solvedThreshold);
  const maxVal = Math.max(...rewards, solvedThreshold);
  const binCount = 10;
  const span = Math.max(1, maxVal - minVal);
  const binW = span / binCount;
  const counts = new Array<number>(binCount).fill(0);

  rewards.forEach((r) => {
    const idx = Math.max(0, Math.min(binCount - 1, Math.floor((r - minVal) / binW)));
    counts[idx] += 1;
  });

  const maxCount = Math.max(1, ...counts);
  const toX = (v: number) => pad.left + ((v - minVal) / span) * plotW;

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto">
      <line
        x1={pad.left}
        x2={w - pad.right}
        y1={pad.top + plotH}
        y2={pad.top + plotH}
        stroke="#CBD5E1"
      />

      {counts.map((c, i) => {
        const barH = (c / maxCount) * plotH;
        const bx = pad.left + (i / binCount) * plotW + 2;
        const bw = plotW / binCount - 4;
        const binMid = minVal + (i + 0.5) * binW;
        const passed = binMid >= solvedThreshold;
        return (
          <g key={i}>
            <rect
              x={bx}
              y={pad.top + plotH - barH}
              width={Math.max(4, bw)}
              height={barH}
              rx="2"
              fill={passed ? '#2563EB' : '#94A3B8'}
              fillOpacity="0.85"
            />
            {c > 0 && (
              <text
                x={bx + bw / 2}
                y={pad.top + plotH - barH - 4}
                textAnchor="middle"
                className="fill-slate-500 font-mono text-[9px]"
              >
                {c}
              </text>
            )}
          </g>
        );
      })}

      <line
        x1={toX(mean)}
        x2={toX(mean)}
        y1={pad.top}
        y2={pad.top + plotH}
        stroke="#0F172A"
        strokeWidth="1.5"
        strokeDasharray="3 2"
      />
      <text
        x={Math.min(w - pad.right - 34, Math.max(pad.left + 34, toX(mean)))}
        y={pad.top - 4}
        textAnchor="middle"
        className="fill-slate-800 font-mono text-[10px]"
      >
        Mean {mean.toFixed(1)}
      </text>

      <text x={pad.left} y={h - 6} className="fill-slate-400 font-mono text-[10px]">
        {minVal.toFixed(1)}
      </text>
      <text x={w - pad.right} y={h - 6} textAnchor="end" className="fill-slate-400 font-mono text-[10px]">
        {maxVal.toFixed(1)}
      </text>
    </svg>
  );
};

interface DegradationCurveChartProps {
  points: DegradationPoint[];
  solvedThreshold: number;
}

export const DegradationCurveChart: React.FC<DegradationCurveChartProps> = ({
  points,
  solvedThreshold,
}) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  if (points.length === 0) return null;

  const w = 540;
  const h = 185;
  const pad = { top: 16, right: 18, bottom: 28, left: 48 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  const allVals = points.flatMap((p) => [p.meanReward - p.ci95, p.meanReward + p.ci95]);
  allVals.push(solvedThreshold);
  const rawMin = Math.min(...allVals);
  const rawMax = Math.max(...allVals);
  const span = Math.max(1, rawMax - rawMin);
  const minY = rawMin - span * 0.08;
  const maxY = rawMax + span * 0.08;

  const toX = (i: number) => pad.left + (i / Math.max(1, points.length - 1)) * plotW;
  const toY = (v: number) => pad.top + plotH - ((v - minY) / (maxY - minY)) * plotH;

  const upperPts = points.map((p, i) => `${toX(i).toFixed(1)},${toY(p.meanReward + p.ci95).toFixed(1)}`);
  const lowerPts = [...points]
    .reverse()
    .map((p, revI) => {
      const i = points.length - 1 - revI;
      return `${toX(i).toFixed(1)},${toY(p.meanReward - p.ci95).toFixed(1)}`;
    });
  const bandPoly = [...upperPts, ...lowerPts].join(' ');
  const meanLine = points
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${toX(i).toFixed(1)} ${toY(p.meanReward).toFixed(1)}`)
    .join(' ');

  const hovered = hoverIdx !== null ? points[hoverIdx] : null;

  return (
    <div className="relative w-full select-none">
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="w-full h-auto overflow-visible"
        onMouseLeave={() => setHoverIdx(null)}
      >
        {[minY, (minY + maxY) / 2, maxY].map((tick, idx) => (
          <g key={idx}>
            <line x1={pad.left} x2={w - pad.right} y1={toY(tick)} y2={toY(tick)} stroke="#E2E8F0" />
            <text
              x={pad.left - 8}
              y={toY(tick) + 3}
              textAnchor="end"
              className="fill-slate-400 font-mono text-[10px]"
            >
              {tick.toFixed(Math.abs(tick) < 20 ? 1 : 0)}
            </text>
          </g>
        ))}

        {/* Solved threshold */}
        <line
          x1={pad.left}
          x2={w - pad.right}
          y1={toY(solvedThreshold)}
          y2={toY(solvedThreshold)}
          stroke="#16A34A"
          strokeDasharray="4 4"
        />

        {/* Shaded 95% CI band */}
        <polygon points={bandPoly} fill="#2563EB" fillOpacity="0.14" />

        {/* Mean return curve */}
        <path d={meanLine} fill="none" stroke="#2563EB" strokeWidth="2.2" />

        {/* Interactive nodes & X labels */}
        {points.map((pt, i) => (
          <g key={pt.label} onMouseEnter={() => setHoverIdx(i)} className="cursor-pointer">
            <circle
              cx={toX(i)}
              cy={toY(pt.meanReward)}
              r={hoverIdx === i ? 5 : 3.5}
              fill={hoverIdx === i ? '#1D4ED8' : '#2563EB'}
              stroke="#FFFFFF"
              strokeWidth="1.5"
            />
            <text
              x={toX(i)}
              y={h - 8}
              textAnchor="middle"
              className="fill-slate-500 font-mono text-[10px]"
            >
              {pt.label}
            </text>
          </g>
        ))}
      </svg>

      {hovered && (
        <div className="pointer-events-none absolute top-2 right-2 rounded border border-slate-200 bg-white/95 px-2.5 py-1.5 text-[11px] font-mono tabular-nums text-slate-700 shadow-sm">
          Stress {hovered.label} · Mean {hovered.meanReward.toFixed(1)} ± {hovered.ci95.toFixed(1)} · Pass{' '}
          {hovered.passRate.toFixed(0)}%
        </div>
      )}
    </div>
  );
};

interface PolicyRadarChartProps {
  policies: ArenaPolicyMetrics[];
}

export const PolicyRadarChart: React.FC<PolicyRadarChartProps> = ({ policies }) => {
  const size = 280;
  const cx = size / 2;
  const cy = size / 2;
  const radius = 92;

  const axes: { key: keyof ArenaPolicyMetrics['radar']; label: string }[] = [
    { key: 'returnScore', label: 'RETURN' },
    { key: 'passRate', label: 'PASS RATE' },
    { key: 'consistency', label: 'STABILITY' },
    { key: 'robustness', label: 'ROBUSTNESS' },
    { key: 'efficiency', label: 'EFFICIENCY' },
  ];

  const getPoint = (axisIdx: number, pct: number) => {
    const angle = -Math.PI / 2 + (axisIdx * 2 * Math.PI) / axes.length;
    const r = (Math.max(0, Math.min(100, pct)) / 100) * radius;
    return [cx + Math.cos(angle) * r, cy + Math.sin(angle) * r] as const;
  };

  return (
    <svg viewBox={`0 0 ${size} ${size}`} className="mx-auto w-full max-w-[300px] h-auto">
      {[25, 50, 75, 100].map((level) => {
        const pts = axes.map((_, i) => getPoint(i, level).join(',')).join(' ');
        return (
          <polygon
            key={level}
            points={pts}
            fill="none"
            stroke="#CBD5E1"
            strokeWidth={level === 100 ? 1.2 : 0.75}
            strokeDasharray={level === 100 ? undefined : '2 2'}
          />
        );
      })}

      {axes.map((axis, i) => {
        const [x2, y2] = getPoint(i, 100);
        const [lx, ly] = getPoint(i, 122);
        return (
          <g key={axis.key}>
            <line x1={cx} y1={cy} x2={x2} y2={y2} stroke="#CBD5E1" strokeWidth="0.8" />
            <text
              x={lx}
              y={ly + 3}
              textAnchor="middle"
              className="fill-slate-500 font-mono text-[9px] tracking-wider"
            >
              {axis.label}
            </text>
          </g>
        );
      })}

      {policies.map((p) => {
        const pts = axes.map((a, i) => getPoint(i, p.radar[a.key]).join(',')).join(' ');
        return (
          <g key={p.id}>
            <polygon
              points={pts}
              fill={p.color}
              fillOpacity="0.16"
              stroke={p.color}
              strokeWidth="2"
            />
            {axes.map((a, i) => {
              const [px, py] = getPoint(i, p.radar[a.key]);
              return <circle key={a.key} cx={px} cy={py} r="2.8" fill={p.color} />;
            })}
          </g>
        );
      })}
    </svg>
  );
};

interface SweepCurvesChartProps {
  trials: SweepTrialResult[];
  solvedThreshold: number;
}

const SWEEP_COLORS = ['#2563EB', '#0891B2', '#D97706', '#16A34A', '#7C3AED'];

export const SweepCurvesChart: React.FC<SweepCurvesChartProps> = ({
  trials,
  solvedThreshold,
}) => {
  if (trials.length === 0) return null;
  const w = 600;
  const h = 210;
  const pad = { top: 14, right: 16, bottom: 26, left: 48 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  const allY = trials.flatMap((t) => t.curve.map((p) => p.movingAvg));
  allY.push(solvedThreshold);
  const minY = Math.min(...allY) - 1;
  const maxY = Math.max(...allY) + 1;
  const maxEp = Math.max(...trials.flatMap((t) => t.curve.map((p) => p.episode)), 1);

  const toX = (ep: number) => pad.left + ((ep - 1) / Math.max(1, maxEp - 1)) * plotW;
  const toY = (v: number) => pad.top + plotH - ((v - minY) / Math.max(1, maxY - minY)) * plotH;

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto">
      {[minY, (minY + maxY) / 2, maxY].map((tick, idx) => (
        <g key={idx}>
          <line x1={pad.left} x2={w - pad.right} y1={toY(tick)} y2={toY(tick)} stroke="#E2E8F0" />
          <text
            x={pad.left - 8}
            y={toY(tick) + 3}
            textAnchor="end"
            className="fill-slate-400 font-mono text-[10px]"
          >
            {tick.toFixed(1)}
          </text>
        </g>
      ))}

      <line
        x1={pad.left}
        x2={w - pad.right}
        y1={toY(solvedThreshold)}
        y2={toY(solvedThreshold)}
        stroke="#16A34A"
        strokeDasharray="4 4"
      />

      {trials.map((trial, idx) => {
        const d = trial.curve
          .map(
            (pt, i) =>
              `${i === 0 ? 'M' : 'L'} ${toX(pt.episode).toFixed(1)} ${toY(pt.movingAvg).toFixed(1)}`
          )
          .join(' ');
        return (
          <path
            key={trial.label}
            d={d}
            fill="none"
            stroke={SWEEP_COLORS[idx % SWEEP_COLORS.length]}
            strokeWidth="2"
          />
        );
      })}

      <text x={pad.left} y={h - 6} className="fill-slate-400 font-mono text-[10px]">
        Ep 1
      </text>
      <text x={w - pad.right} y={h - 6} textAnchor="end" className="fill-slate-400 font-mono text-[10px]">
        Ep {maxEp}
      </text>
    </svg>
  );
};

interface GridHeatmap2DProps {
  result: GridSweepResult;
  onSelectCell?: (cell: GridSweepCell) => void;
}

export const GridHeatmap2D: React.FC<GridHeatmap2DProps> = ({ result, onSelectCell }) => {
  const vals = result.cells.map((c) => c.finalMovingAvg);
  const minV = Math.min(...vals);
  const maxV = Math.max(...vals);
  const span = Math.max(0.01, maxV - minV);

  const colorFor = (v: number) => {
    const t = (v - minV) / span; // 0..1
    // Calibrated Cool Slate -> Cobalt -> Emerald scale
    if (t < 0.5) {
      const u = t * 2;
      const r = Math.round(241 - u * (241 - 147));
      const g = Math.round(245 - u * (245 - 197));
      const b = Math.round(249 - u * (249 - 253));
      return { bg: `rgb(${r},${g},${b})`, darkText: true };
    }
    const u = (t - 0.5) * 2;
    const r = Math.round(59 - u * (59 - 22));
    const g = Math.round(130 + u * (163 - 130));
    const b = Math.round(246 - u * (246 - 74));
    return { bg: `rgb(${r},${g},${b})`, darkText: false };
  };

  return (
    <div className="space-y-3">
      <div className="overflow-x-auto">
        <div className="inline-grid gap-1" style={{ gridTemplateColumns: `88px repeat(${result.xValues.length}, minmax(84px, 1fr))` }}>
          <div className="flex items-end justify-end pr-2 pb-1 font-mono text-[10px] text-slate-400">
            {result.yParam} \ {result.xParam}
          </div>
          {result.xValues.map((xv) => (
            <div
              key={xv}
              className="pb-1 text-center font-mono text-[11px] font-medium tabular-nums text-slate-600"
            >
              {xv}
            </div>
          ))}

          {result.yValues.map((yv) => (
            <React.Fragment key={yv}>
              <div className="flex items-center justify-end pr-2 font-mono text-[11px] font-medium tabular-nums text-slate-600">
                {yv}
              </div>
              {result.xValues.map((xv) => {
                const cell = result.cells.find((c) => c.xValue === xv && c.yValue === yv)!;
                const isBest =
                  cell.xValue === result.bestCell.xValue && cell.yValue === result.bestCell.yValue;
                const { bg, darkText } = colorFor(cell.finalMovingAvg);
                return (
                  <button
                    key={`${xv}-${yv}`}
                    type="button"
                    onClick={() => onSelectCell?.(cell)}
                    style={{ backgroundColor: bg }}
                    className={`rounded-md px-2 py-3 text-center transition-transform hover:scale-[1.02] ${
                      isBest ? 'ring-2 ring-slate-900 ring-offset-1' : 'border border-slate-200/70'
                    } ${darkText ? 'text-slate-900' : 'text-white'}`}
                  >
                    <div className="font-mono text-xs font-semibold tabular-nums">
                      {cell.finalMovingAvg.toFixed(1)}
                    </div>
                    <div
                      className={`mt-0.5 font-mono text-[10px] tabular-nums ${
                        darkText ? 'text-slate-600' : 'text-white/85'
                      }`}
                    >
                      {cell.solveRate.toFixed(0)}% pass
                    </div>
                  </button>
                );
              })}
            </React.Fragment>
          ))}
        </div>
      </div>

      {/* Calibrated legend */}
      <div className="flex items-center justify-between text-[11px] font-mono tabular-nums text-slate-500">
        <span>Min {minV.toFixed(1)}</span>
        <div
          className="mx-3 h-2 flex-1 rounded"
          style={{ background: 'linear-gradient(90deg, #F1F5F9 0%, #93C5FD 50%, #16A34A 100%)' }}
        />
        <span>Peak {maxV.toFixed(1)}</span>
      </div>
    </div>
  );
};

interface CheckpointCompareChartProps {
  checkpoints: Checkpoint[];
}

export const CheckpointCompareChart: React.FC<CheckpointCompareChartProps> = ({ checkpoints }) => {
  const valid = checkpoints.filter((c) => c.recentMetrics && c.recentMetrics.length > 0);
  if (valid.length === 0) return null;

  const w = 640;
  const h = 190;
  const pad = { top: 14, right: 16, bottom: 26, left: 48 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  const allY = valid.flatMap((c) => c.recentMetrics.map((m) => m.movingAvg));
  const minY = Math.min(...allY) - 1;
  const maxY = Math.max(...allY) + 1;
  const maxEp = Math.max(...valid.flatMap((c) => c.recentMetrics.map((m) => m.episode)), 2);

  const toX = (ep: number) => pad.left + ((ep - 1) / Math.max(1, maxEp - 1)) * plotW;
  const toY = (v: number) => pad.top + plotH - ((v - minY) / Math.max(1, maxY - minY)) * plotH;

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto">
      {[minY, (minY + maxY) / 2, maxY].map((tick, idx) => (
        <g key={idx}>
          <line x1={pad.left} x2={w - pad.right} y1={toY(tick)} y2={toY(tick)} stroke="#E2E8F0" />
          <text
            x={pad.left - 8}
            y={toY(tick) + 3}
            textAnchor="end"
            className="fill-slate-400 font-mono text-[10px]"
          >
            {tick.toFixed(1)}
          </text>
        </g>
      ))}

      {valid.map((cp, idx) => {
        const d = cp.recentMetrics
          .map(
            (m, i) =>
              `${i === 0 ? 'M' : 'L'} ${toX(m.episode).toFixed(1)} ${toY(m.movingAvg).toFixed(1)}`
          )
          .join(' ');
        return (
          <path
            key={cp.id}
            d={d}
            fill="none"
            stroke={SWEEP_COLORS[idx % SWEEP_COLORS.length]}
            strokeWidth="2"
          />
        );
      })}

      <text x={pad.left} y={h - 6} className="fill-slate-400 font-mono text-[10px]">
        Ep 1
      </text>
      <text x={w - pad.right} y={h - 6} textAnchor="end" className="fill-slate-400 font-mono text-[10px]">
        Ep {maxEp}
      </text>
    </svg>
  );
};
