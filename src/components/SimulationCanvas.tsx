import React, { useEffect, useRef, useState } from 'react';
import { GridHeatmapCell } from '../engine/agents';
import { EnvFrameState, EnvPerturbations } from '../engine/types';

interface SimulationCanvasProps {
  frame: EnvFrameState;
  perturbations?: EnvPerturbations;
  gridHeatmap?: Record<string, GridHeatmapCell>;
  showOverlay?: boolean;
  interactiveGrid?: boolean;
  onGridCellClick?: (row: number, col: number) => void;
  onBanditArmClick?: (arm: number) => void;
  compact?: boolean;
  label?: string;
}

export const SimulationCanvas: React.FC<SimulationCanvasProps> = ({
  frame,
  perturbations,
  gridHeatmap,
  showOverlay = true,
  interactiveGrid = false,
  onGridCellClick,
  onBanditArmClick,
  compact = false,
  label,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [hoverInfo, setHoverInfo] = useState<string | null>(null);
  const [size, setSize] = useState({ width: 640, height: compact ? 240 : 340 });

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.max(260, Math.floor(entry.contentRect.width));
        const h = compact ? 236 : Math.max(300, Math.min(370, Math.floor(w * 0.48)));
        setSize({ width: w, height: h });
      }
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, [compact]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = size.width * dpr;
    canvas.height = size.height * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);

    // Background obsidian calibration field
    ctx.fillStyle = '#0B0F17';
    ctx.fillRect(0, 0, size.width, size.height);

    // Subtle scientific grid
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.07)';
    ctx.lineWidth = 1;
    const gridStep = 32;
    for (let x = gridStep; x < size.width; x += gridStep) {
      ctx.beginPath();
      ctx.moveTo(x + 0.5, 0);
      ctx.lineTo(x + 0.5, size.height);
      ctx.stroke();
    }
    for (let y = gridStep; y < size.height; y += gridStep) {
      ctx.beginPath();
      ctx.moveTo(0, y + 0.5);
      ctx.lineTo(size.width, y + 0.5);
      ctx.stroke();
    }

    if (frame.envId === 'cartpole') {
      drawCartPole(ctx, size.width, size.height, frame, perturbations, showOverlay);
    } else if (frame.envId === 'gridworld') {
      drawGridWorld(ctx, size.width, size.height, frame, gridHeatmap, showOverlay);
    } else if (frame.envId === 'lander') {
      drawLunarLander(ctx, size.width, size.height, frame, perturbations, showOverlay);
    } else if (frame.envId === 'bandit') {
      drawBandit(ctx, size.width, size.height, frame, showOverlay);
    }

    ctx.restore();
  }, [frame, size, perturbations, gridHeatmap, showOverlay]);

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    if (frame.envId === 'gridworld' && interactiveGrid && onGridCellClick && frame.grid) {
      const { rows, cols } = frame.grid;
      const pad = 24;
      const boardSize = Math.min(size.width - pad * 2, size.height - pad * 2);
      const cell = boardSize / Math.max(rows, cols);
      const ox = (size.width - cell * cols) / 2;
      const oy = (size.height - cell * rows) / 2;
      const c = Math.floor((mx - ox) / cell);
      const r = Math.floor((my - oy) / cell);
      if (r >= 0 && r < rows && c >= 0 && c < cols) {
        onGridCellClick(r, c);
      }
    } else if (frame.envId === 'bandit' && onBanditArmClick) {
      const padX = 40;
      const plotW = size.width - padX * 2;
      const idx = Math.floor(((mx - padX) / plotW) * 8);
      if (idx >= 0 && idx < 8) {
        onBanditArmClick(idx);
      }
    }
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    if (frame.envId === 'gridworld' && frame.grid) {
      const { rows, cols } = frame.grid;
      const pad = 24;
      const boardSize = Math.min(size.width - pad * 2, size.height - pad * 2);
      const cell = boardSize / Math.max(rows, cols);
      const ox = (size.width - cell * cols) / 2;
      const oy = (size.height - cell * rows) / 2;
      const c = Math.floor((mx - ox) / cell);
      const r = Math.floor((my - oy) / cell);
      if (r >= 0 && r < rows && c >= 0 && c < cols) {
        const hm = gridHeatmap?.[`${r},${c}`];
        setHoverInfo(
          hm
            ? `Cell (${r}, ${c}) · V = ${hm.value.toFixed(2)}`
            : `Cell (${r}, ${c})`
        );
        return;
      }
    } else if (frame.envId === 'cartpole') {
      const worldX = ((mx - size.width / 2) / (size.width * 0.36)) * 2.4;
      setHoverInfo(`Track x = ${worldX.toFixed(2)} m`);
      return;
    } else if (frame.envId === 'lander') {
      const lx = ((mx - size.width / 2) / (size.width * 0.42)).toFixed(2);
      const ly = Math.max(0, (size.height - 34 - my) / (size.height - 64)).toFixed(2);
      setHoverInfo(`Pos (${lx}, ${ly})`);
      return;
    } else if (frame.envId === 'bandit') {
      const padX = 40;
      const plotW = size.width - padX * 2;
      const idx = Math.floor(((mx - padX) / plotW) * 8);
      if (idx >= 0 && idx < 8 && frame.armEstimates && frame.armPulls) {
        setHoverInfo(
          `Arm ${idx + 1} · Est ${frame.armEstimates[idx].toFixed(3)} · Pulls ${frame.armPulls[idx]}`
        );
        return;
      }
    }
    setHoverInfo(null);
  };

  return (
    <div
      ref={containerRef}
      className="relative w-full overflow-hidden rounded-lg border border-slate-200 bg-[#0B0F17]"
    >
      <canvas
        ref={canvasRef}
        style={{ width: size.width, height: size.height }}
        className={`block w-full ${
          interactiveGrid || onBanditArmClick ? 'cursor-pointer' : 'cursor-crosshair'
        }`}
        onClick={handleCanvasClick}
        onMouseMove={handleMouseMove}
        onMouseLeave={() => setHoverInfo(null)}
      />

      {/* Top-left compact HUD */}
      <div className="pointer-events-none absolute top-3 left-3 flex items-center gap-3 text-xs font-mono tabular-nums text-slate-300">
        {label && <span className="font-sans font-medium text-white">{label}</span>}
        {label && <span className="text-slate-600">·</span>}
        <span>Step {frame.step}</span>
        <span className="text-slate-600">·</span>
        <span>Return {frame.totalReward.toFixed(1)}</span>
      </div>

      {/* Top-right live hover coordinate probe */}
      {hoverInfo && (
        <div className="pointer-events-none absolute top-3 right-3 rounded bg-slate-900/90 px-2 py-0.5 text-[11px] font-mono tabular-nums text-slate-200 border border-slate-700/80">
          {hoverInfo}
        </div>
      )}

      {/* Bottom-left live telemetry strip inside viewport */}
      {!compact && (
        <div className="pointer-events-none absolute bottom-2.5 left-3 right-3 flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono tabular-nums text-slate-400">
          <StateTelemetryText frame={frame} />
          {perturbations &&
            (perturbations.obsNoise > 0 ||
              Math.abs(perturbations.gravityScale - 1) > 0.01 ||
              Math.abs(perturbations.windForce) > 0.01) && (
              <span className="text-amber-400">
                Perturbed: Noise {(perturbations.obsNoise * 100).toFixed(0)}% · Scale{' '}
                {perturbations.gravityScale.toFixed(2)}x · Bias {perturbations.windForce.toFixed(1)}
              </span>
            )}
        </div>
      )}
    </div>
  );
};

const StateTelemetryText: React.FC<{ frame: EnvFrameState }> = ({ frame }) => {
  if (frame.envId === 'cartpole') {
    const deg = ((frame.theta ?? 0) * 180) / Math.PI;
    return (
      <span>
        x = {(frame.x ?? 0).toFixed(2)} m · v = {(frame.xDot ?? 0).toFixed(2)} m/s · θ ={' '}
        {deg.toFixed(1)}° · ω = {(frame.thetaDot ?? 0).toFixed(2)} rad/s
      </span>
    );
  }
  if (frame.envId === 'gridworld') {
    return (
      <span>
        Agent ({frame.agentRow ?? 0}, {frame.agentCol ?? 0}) · Last Reward{' '}
        {frame.lastReward >= 0 ? '+' : ''}
        {frame.lastReward.toFixed(2)}
      </span>
    );
  }
  if (frame.envId === 'lander') {
    const deg = ((frame.landerAngle ?? 0) * 180) / Math.PI;
    return (
      <span>
        Alt {(frame.landerY ?? 0).toFixed(2)} · Vx {(frame.landerVx ?? 0).toFixed(2)} · Vy{' '}
        {(frame.landerVy ?? 0).toFixed(2)} · Tilt {deg.toFixed(1)}° · Fuel{' '}
        {(frame.fuel ?? 0).toFixed(0)}%
      </span>
    );
  }
  return (
    <span>
      Last Arm {frame.lastAction >= 0 ? frame.lastAction + 1 : '—'} · Reward{' '}
      {(frame.lastArmReward ?? 0).toFixed(2)} · Cumulative Regret{' '}
      {(frame.cumulativeRegret ?? 0).toFixed(2)}
    </span>
  );
};

function drawCartPole(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  frame: EnvFrameState,
  pert: EnvPerturbations | undefined,
  showOverlay: boolean
) {
  const x = frame.x ?? 0;
  const theta = frame.theta ?? 0;
  const trackY = h * 0.72;
  const scale = (w * 0.36) / 2.4;
  const cx = w / 2 + x * scale;

  // Track boundaries (-2.4 to +2.4)
  const leftBound = w / 2 - 2.4 * scale;
  const rightBound = w / 2 + 2.4 * scale;

  ctx.strokeStyle = '#334155';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(leftBound, trackY);
  ctx.lineTo(rightBound, trackY);
  ctx.stroke();

  // Boundary stop posts
  ctx.strokeStyle = '#EF4444';
  ctx.lineWidth = 2;
  [leftBound, rightBound].forEach((bx) => {
    ctx.beginPath();
    ctx.moveTo(bx, trackY - 12);
    ctx.lineTo(bx, trackY + 12);
    ctx.stroke();
  });

  // Center tick
  ctx.strokeStyle = '#475569';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(w / 2, trackY - 6);
  ctx.lineTo(w / 2, trackY + 6);
  ctx.stroke();

  // 12-degree safe envelope cone
  const poleLen = Math.min(132, h * 0.42);
  if (showOverlay) {
    const limitRad = (12 * Math.PI) / 180;
    ctx.save();
    ctx.translate(cx, trackY - 14);
    ctx.fillStyle = 'rgba(37, 99, 235, 0.08)';
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.arc(0, 0, poleLen, -Math.PI / 2 - limitRad, -Math.PI / 2 + limitRad);
    ctx.closePath();
    ctx.fill();

    ctx.strokeStyle = 'rgba(59, 130, 246, 0.35)';
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(Math.sin(-limitRad) * poleLen, -Math.cos(-limitRad) * poleLen);
    ctx.moveTo(0, 0);
    ctx.lineTo(Math.sin(limitRad) * poleLen, -Math.cos(limitRad) * poleLen);
    ctx.stroke();
    ctx.restore();
  }

  // Wind indicator arrows if active
  if (pert && Math.abs(pert.windForce) > 0.05) {
    ctx.strokeStyle = 'rgba(245, 158, 11, 0.6)';
    ctx.lineWidth = 1.5;
    const dir = Math.sign(pert.windForce);
    for (let i = 0; i < 3; i++) {
      const wy = h * 0.28 + i * 24;
      const wx = w * 0.5 - dir * 60;
      ctx.beginPath();
      ctx.moveTo(wx, wy);
      ctx.lineTo(wx + dir * 48, wy);
      ctx.lineTo(wx + dir * 40, wy - 4);
      ctx.moveTo(wx + dir * 48, wy);
      ctx.lineTo(wx + dir * 40, wy + 4);
      ctx.stroke();
    }
  }

  // Cart chassis
  const cartW = 58;
  const cartH = 26;
  ctx.fillStyle = '#1E293B';
  ctx.strokeStyle = '#60A5FA';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.roundRect(cx - cartW / 2, trackY - cartH, cartW, cartH, 4);
  ctx.fill();
  ctx.stroke();

  // Force impulse arrow
  if (showOverlay && frame.step > 0) {
    const dir = frame.lastAction === 1 ? 1 : -1;
    const fxStart = cx + dir * (cartW / 2 + 4);
    const fxEnd = fxStart + dir * 24;
    const fy = trackY - cartH / 2;
    ctx.strokeStyle = '#38BDF8';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(fxStart, fy);
    ctx.lineTo(fxEnd, fy);
    ctx.lineTo(fxEnd - dir * 6, fy - 4);
    ctx.moveTo(fxEnd, fy);
    ctx.lineTo(fxEnd - dir * 6, fy + 4);
    ctx.stroke();
  }

  // Pole
  const pivotX = cx;
  const pivotY = trackY - cartH + 4;
  const tipX = pivotX + Math.sin(theta) * poleLen;
  const tipY = pivotY - Math.cos(theta) * poleLen;

  const angleRatio = Math.min(1, Math.abs(theta) / ((12 * Math.PI) / 180));
  ctx.strokeStyle = angleRatio > 0.78 ? '#EF4444' : angleRatio > 0.45 ? '#F59E0B' : '#E2E8F0';
  ctx.lineWidth = 7;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(pivotX, pivotY);
  ctx.lineTo(tipX, tipY);
  ctx.stroke();

  // Pivot joint
  ctx.fillStyle = '#3B82F6';
  ctx.beginPath();
  ctx.arc(pivotX, pivotY, 5, 0, Math.PI * 2);
  ctx.fill();

  // Tip mass bob
  ctx.fillStyle = '#F8FAFC';
  ctx.beginPath();
  ctx.arc(tipX, tipY, 4.5, 0, Math.PI * 2);
  ctx.fill();
}

function drawGridWorld(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  frame: EnvFrameState,
  heatmap: Record<string, GridHeatmapCell> | undefined,
  showOverlay: boolean
) {
  const grid = frame.grid;
  if (!grid) return;
  const { rows, cols, goal, start, walls, hazards } = grid;
  const wallSet = new Set(walls);
  const hazardSet = new Set(hazards);

  const pad = 28;
  const boardSize = Math.min(w - pad * 2, h - pad * 2);
  const cell = boardSize / Math.max(rows, cols);
  const ox = (w - cell * cols) / 2;
  const oy = (h - cell * rows) / 2;

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const key = `${r},${c}`;
      const x = ox + c * cell;
      const y = oy + r * cell;
      const isGoal = r === goal[0] && c === goal[1];
      const isStart = r === start[0] && c === start[1];
      const isWall = wallSet.has(key);
      const isHazard = hazardSet.has(key);

      if (isWall) {
        ctx.fillStyle = '#334155';
      } else if (isHazard) {
        ctx.fillStyle = 'rgba(220, 38, 38, 0.34)';
      } else if (isGoal) {
        ctx.fillStyle = 'rgba(22, 163, 74, 0.35)';
      } else if (showOverlay && heatmap && heatmap[key]) {
        const v = Math.max(-8, Math.min(10, heatmap[key].value));
        if (v >= 0) {
          const alpha = 0.08 + (v / 10) * 0.42;
          ctx.fillStyle = `rgba(37, 99, 235, ${alpha.toFixed(2)})`;
        } else {
          const alpha = 0.08 + (Math.abs(v) / 8) * 0.32;
          ctx.fillStyle = `rgba(239, 68, 68, ${alpha.toFixed(2)})`;
        }
      } else {
        ctx.fillStyle = '#111827';
      }

      ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
      ctx.lineWidth = 1;
      ctx.strokeRect(x + 0.5, y + 0.5, cell - 1, cell - 1);

      if (isGoal) {
        ctx.fillStyle = '#4ADE80';
        ctx.font = `600 ${Math.max(10, Math.floor(cell * 0.32))}px "JetBrains Mono", monospace`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('G', x + cell / 2, y + cell / 2);
      } else if (isHazard) {
        ctx.strokeStyle = '#F87171';
        ctx.lineWidth = 1.5;
        const m = cell * 0.28;
        ctx.beginPath();
        ctx.moveTo(x + m, y + m);
        ctx.lineTo(x + cell - m, y + cell - m);
        ctx.moveTo(x + cell - m, y + m);
        ctx.lineTo(x + m, y + cell - m);
        ctx.stroke();
      } else if (showOverlay && !isWall && heatmap && heatmap[key] && Math.abs(heatmap[key].value) > 0.05) {
        // Policy direction arrow
        const dir = heatmap[key].bestAction;
        const cx = x + cell / 2;
        const cy = y + cell / 2;
        const len = cell * 0.22;
        const dx = dir === 1 ? len : dir === 3 ? -len : 0;
        const dy = dir === 2 ? len : dir === 0 ? -len : 0;
        ctx.strokeStyle = 'rgba(226, 232, 240, 0.72)';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(cx - dx * 0.6, cy - dy * 0.6);
        ctx.lineTo(cx + dx, cy + dy);
        ctx.stroke();

        // Tiny arrowhead dot
        ctx.fillStyle = '#93C5FD';
        ctx.beginPath();
        ctx.arc(cx + dx, cy + dy, 2.2, 0, Math.PI * 2);
        ctx.fill();
      } else if (isStart) {
        ctx.fillStyle = 'rgba(148, 163, 184, 0.5)';
        ctx.font = `500 ${Math.max(9, Math.floor(cell * 0.28))}px "JetBrains Mono", monospace`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('S', x + cell / 2, y + cell / 2);
      }
    }
  }

  // Recent path trail
  if (frame.pathHistory && frame.pathHistory.length > 1) {
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.65)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    frame.pathHistory.forEach(([pr, pc], idx) => {
      const px = ox + pc * cell + cell / 2;
      const py = oy + pr * cell + cell / 2;
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
  }

  // Agent marker
  const ar = frame.agentRow ?? start[0];
  const ac = frame.agentCol ?? start[1];
  const ax = ox + ac * cell + cell / 2;
  const ay = oy + ar * cell + cell / 2;

  ctx.fillStyle = '#3B82F6';
  ctx.strokeStyle = '#FFFFFF';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(ax, ay, cell * 0.28, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
}

function drawLunarLander(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  frame: EnvFrameState,
  pert: EnvPerturbations | undefined,
  showOverlay: boolean
) {
  const groundY = h - 36;
  const skyTop = 28;
  const usableH = groundY - skyTop;
  const lx = frame.landerX ?? 0;
  const ly = frame.landerY ?? 0.85;
  const padX = frame.padX ?? 0;
  const padWidth = frame.padWidth ?? 0.32;
  const angle = frame.landerAngle ?? 0;

  const toScreenX = (worldX: number) => w / 2 + worldX * (w * 0.42);
  const toScreenY = (worldY: number) => groundY - worldY * usableH;

  // Terrain silhouette
  const padLeft = toScreenX(padX - padWidth / 2);
  const padRight = toScreenX(padX + padWidth / 2);

  ctx.fillStyle = '#1E293B';
  ctx.beginPath();
  ctx.moveTo(0, h);
  ctx.lineTo(0, groundY - 12);
  ctx.lineTo(padLeft - 36, groundY - 22);
  ctx.lineTo(padLeft, groundY);
  ctx.lineTo(padRight, groundY);
  ctx.lineTo(padRight + 40, groundY - 18);
  ctx.lineTo(w, groundY - 8);
  ctx.lineTo(w, h);
  ctx.closePath();
  ctx.fill();

  // Illuminated landing pad
  ctx.strokeStyle = frame.landed ? '#22C55E' : '#38BDF8';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(padLeft, groundY);
  ctx.lineTo(padRight, groundY);
  ctx.stroke();

  // Pad boundary beacons
  [padLeft, padRight].forEach((bx) => {
    ctx.strokeStyle = '#94A3B8';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(bx, groundY);
    ctx.lineTo(bx, groundY - 14);
    ctx.stroke();
    ctx.fillStyle = '#F59E0B';
    ctx.beginPath();
    ctx.arc(bx, groundY - 16, 3, 0, Math.PI * 2);
    ctx.fill();
  });

  const sx = toScreenX(lx);
  const sy = toScreenY(ly);

  // Altitude & pad guidance line
  if (showOverlay) {
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.25)';
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.lineTo(toScreenX(padX), groundY);
    ctx.stroke();
    ctx.setLineDash([]);

    // Velocity vector
    const vx = frame.landerVx ?? 0;
    const vy = frame.landerVy ?? 0;
    ctx.strokeStyle = '#F59E0B';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.lineTo(sx + vx * 90, sy - vy * 90);
    ctx.stroke();
  }

  // Wind indicator
  if (pert && Math.abs(pert.windForce) > 0.05) {
    ctx.fillStyle = 'rgba(245, 158, 11, 0.75)';
    ctx.font = '11px "JetBrains Mono", monospace';
    ctx.textAlign = 'left';
    ctx.fillText(
      `WIND ${pert.windForce > 0 ? '→' : '←'} ${Math.abs(pert.windForce).toFixed(1)}`,
      14,
      54
    );
  }

  // Draw spacecraft module
  ctx.save();
  ctx.translate(sx, sy);
  ctx.rotate(angle);

  // Main thruster plume
  if (frame.thrustMain) {
    ctx.fillStyle = '#F59E0B';
    ctx.beginPath();
    ctx.moveTo(-6, 10);
    ctx.lineTo(6, 10);
    ctx.lineTo(0, 30);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = '#FEF08A';
    ctx.beginPath();
    ctx.moveTo(-3, 10);
    ctx.lineTo(3, 10);
    ctx.lineTo(0, 21);
    ctx.closePath();
    ctx.fill();
  }

  // Side RCS jets
  if (frame.thrustLeft) {
    ctx.fillStyle = '#38BDF8';
    ctx.beginPath();
    ctx.moveTo(10, -4);
    ctx.lineTo(22, -7);
    ctx.lineTo(22, -1);
    ctx.closePath();
    ctx.fill();
  }
  if (frame.thrustRight) {
    ctx.fillStyle = '#38BDF8';
    ctx.beginPath();
    ctx.moveTo(-10, -4);
    ctx.lineTo(-22, -7);
    ctx.lineTo(-22, -1);
    ctx.closePath();
    ctx.fill();
  }

  // Landing legs
  ctx.strokeStyle = '#94A3B8';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(-8, 7);
  ctx.lineTo(-14, 15);
  ctx.moveTo(8, 7);
  ctx.lineTo(14, 15);
  ctx.stroke();

  // Body capsule
  ctx.fillStyle = frame.crashed ? '#DC2626' : frame.landed ? '#16A34A' : '#E2E8F0';
  ctx.strokeStyle = '#0F172A';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(-9, 8);
  ctx.lineTo(-11, -4);
  ctx.lineTo(-5, -12);
  ctx.lineTo(5, -12);
  ctx.lineTo(11, -4);
  ctx.lineTo(9, 8);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  // Viewport window
  ctx.fillStyle = '#2563EB';
  ctx.fillRect(-4, -7, 8, 4);

  ctx.restore();
}

function drawBandit(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  frame: EnvFrameState,
  showOverlay: boolean
) {
  const means = frame.armMeans ?? new Array(8).fill(0.5);
  const ests = frame.armEstimates ?? new Array(8).fill(0);
  const pulls = frame.armPulls ?? new Array(8).fill(0);
  const ucbs = frame.armUcb ?? new Array(8).fill(1);
  const opt = frame.optimalArm ?? 0;

  const padX = 40;
  const padTop = 44;
  const padBottom = 48;
  const plotW = w - padX * 2;
  const plotH = h - padTop - padBottom;
  const colW = plotW / 8;

  // Baseline axis
  ctx.strokeStyle = '#334155';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padX, padTop + plotH);
  ctx.lineTo(w - padX, padTop + plotH);
  ctx.stroke();

  // Y grid labels (0.0, 0.5, 1.0)
  ctx.fillStyle = '#64748B';
  ctx.font = '10px "JetBrains Mono", monospace';
  ctx.textAlign = 'right';
  [0, 0.5, 1.0].forEach((val) => {
    const y = padTop + plotH - val * plotH * 0.85;
    ctx.fillText(val.toFixed(1), padX - 8, y + 3);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.1)';
    ctx.beginPath();
    ctx.moveTo(padX, y);
    ctx.lineTo(w - padX, y);
    ctx.stroke();
  });

  for (let i = 0; i < 8; i++) {
    const cx = padX + i * colW + colW / 2;
    const barW = Math.min(34, colW * 0.54);
    const estH = Math.max(0, Math.min(1.15, ests[i])) * plotH * 0.85;
    const isLast = frame.lastAction === i;
    const isOpt = i === opt;

    // Empirical mean bar
    ctx.fillStyle = isLast ? '#38BDF8' : isOpt && showOverlay ? '#2563EB' : '#334155';
    ctx.fillRect(cx - barW / 2, padTop + plotH - estH, barW, estH);

    // UCB upper bound whisker
    if (showOverlay && pulls[i] > 0) {
      const ucbY = padTop + plotH - Math.min(1.18, ucbs[i]) * plotH * 0.85;
      const estY = padTop + plotH - estH;
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.65)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(cx, estY);
      ctx.lineTo(cx, ucbY);
      ctx.moveTo(cx - 5, ucbY);
      ctx.lineTo(cx + 5, ucbY);
      ctx.stroke();
    }

    // True latent mean marker (when overlay enabled)
    if (showOverlay) {
      const trueY = padTop + plotH - Math.min(1.1, means[i]) * plotH * 0.85;
      ctx.strokeStyle = isOpt ? '#4ADE80' : '#F59E0B';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cx - barW / 2 - 4, trueY);
      ctx.lineTo(cx + barW / 2 + 4, trueY);
      ctx.stroke();
    }

    // Arm label & pull count
    ctx.fillStyle = isLast ? '#F8FAFC' : '#94A3B8';
    ctx.font = '11px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.fillText(`A${i + 1}`, cx, padTop + plotH + 16);
    ctx.fillStyle = '#64748B';
    ctx.font = '10px "JetBrains Mono", monospace';
    ctx.fillText(`n=${pulls[i]}`, cx, padTop + plotH + 30);
  }
}
