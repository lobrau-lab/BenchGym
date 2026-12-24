import React, { useMemo, useRef, useState } from 'react';
import {
  Check,
  Download,
  Pencil,
  PlayCircle,
  RotateCcw,
  Search,
  Trash2,
  Upload,
} from 'lucide-react';
import { CheckpointCompareChart } from '../components/Charts';
import { ALGO_CATALOG, ENV_CATALOG } from '../engine/environments';
import { downloadFile } from '../engine/storage';
import { Checkpoint, EnvId } from '../engine/types';

interface CheckpointsViewProps {
  checkpoints: Checkpoint[];
  onLoadCheckpoint: (cp: Checkpoint) => void;
  onEvaluateCheckpoint: (cp: Checkpoint) => void;
  onDeleteCheckpoint: (id: string) => void;
  onUpdateCheckpointMeta: (id: string, name: string, notes: string) => void;
  onImportCheckpoint: (cp: Checkpoint) => void;
  onRestoreStarters: () => void;
}

const COMPARE_COLORS = ['#2563EB', '#0891B2', '#D97706', '#16A34A'];

export const CheckpointsView: React.FC<CheckpointsViewProps> = ({
  checkpoints,
  onLoadCheckpoint,
  onEvaluateCheckpoint,
  onDeleteCheckpoint,
  onUpdateCheckpointMeta,
  onImportCheckpoint,
  onRestoreStarters,
}) => {
  const [query, setQuery] = useState('');
  const [envFilter, setEnvFilter] = useState<EnvId | 'all'>('all');
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editName, setEditName] = useState('');
  const [editNotes, setEditNotes] = useState('');
  const [importError, setImportError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return checkpoints.filter((cp) => {
      if (envFilter !== 'all' && cp.envId !== envFilter) return false;
      if (!q) return true;
      return (
        cp.name.toLowerCase().includes(q) ||
        (cp.notes || '').toLowerCase().includes(q) ||
        ENV_CATALOG[cp.envId].name.toLowerCase().includes(q) ||
        ALGO_CATALOG[cp.algoId].name.toLowerCase().includes(q)
      );
    });
  }, [checkpoints, query, envFilter]);

  const comparedCheckpoints = useMemo(
    () => checkpoints.filter((c) => compareIds.includes(c.id)),
    [checkpoints, compareIds]
  );

  const toggleCompare = (id: string) => {
    setCompareIds((prev) => {
      if (prev.includes(id)) return prev.filter((x) => x !== id);
      if (prev.length >= 4) return prev;
      return [...prev, id];
    });
  };

  const startEdit = (cp: Checkpoint) => {
    setEditingId(cp.id);
    setEditName(cp.name);
    setEditNotes(cp.notes || '');
  };

  const commitEdit = (id: string) => {
    if (editName.trim()) {
      onUpdateCheckpointMeta(id, editName.trim(), editNotes.trim());
    }
    setEditingId(null);
  };

  const handleExport = (cp: Checkpoint) => {
    downloadFile(
      `benchgym-checkpoint-${cp.envId}-${cp.algoId}.json`,
      JSON.stringify(cp, null, 2),
      'application/json'
    );
  };

  const handleExportAll = () => {
    downloadFile(
      `benchgym-registry-export-${new Date().toISOString().slice(0, 10)}.json`,
      JSON.stringify(checkpoints, null, 2),
      'application/json'
    );
  };

  const handleImportFile = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = JSON.parse(String(reader.result)) as Checkpoint | Checkpoint[];
        const items = Array.isArray(parsed) ? parsed : [parsed];
        let imported = 0;
        items.forEach((item, idx) => {
          if (item && item.envId && item.algoId && item.serializedAgent) {
            onImportCheckpoint({
              ...item,
              id: `imp-${Date.now()}-${idx}`,
              createdAt: new Date().toISOString(),
            });
            imported += 1;
          }
        });
        if (imported === 0) {
          setImportError('Invalid checkpoint JSON structure.');
        } else {
          setImportError(null);
        }
      } catch {
        setImportError('Could not parse JSON file.');
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  return (
    <div className="mx-auto w-full max-w-[1440px] space-y-6 px-4 py-6 lg:px-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900">
            Saved Model Checkpoints
          </h1>
          <p className="mt-0.5 text-xs text-slate-500">
            Archive, compare learning curves, edit annotations, or export serialized neural networks and Q-tables.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={onRestoreStarters}
            className="flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Restore Starters
          </button>
          <button
            type="button"
            onClick={handleExportAll}
            disabled={checkpoints.length === 0}
            className="flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-45 whitespace-nowrap"
          >
            <Download className="h-3.5 w-3.5" />
            Export All
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept=".json"
            onChange={handleImportFile}
            className="hidden"
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="flex items-center gap-1.5 rounded-md bg-slate-900 px-3.5 py-2 text-xs font-medium text-white hover:bg-slate-800 whitespace-nowrap"
          >
            <Upload className="h-3.5 w-3.5" />
            Import JSON
          </button>
        </div>
      </div>

      {importError && (
        <div className="rounded-md border border-red-200 bg-red-50 px-4 py-2.5 text-xs font-medium text-red-700">
          {importError}
        </div>
      )}

      {/* Multi-Checkpoint Learning Curve Comparison Panel */}
      {comparedCheckpoints.length >= 2 && (
        <section className="rounded-lg border border-slate-200 bg-white p-5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Training Curve Overlay ({comparedCheckpoints.length} Runs)
              </h2>
              <p className="text-xs text-slate-500">
                Comparing recorded 10-episode moving average curves across selected checkpoints
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-4">
              {comparedCheckpoints.map((cp, idx) => (
                <span key={cp.id} className="flex items-center gap-1.5 text-xs text-slate-700">
                  <span
                    className="inline-block h-2.5 w-2.5 rounded-xs"
                    style={{ backgroundColor: COMPARE_COLORS[idx % COMPARE_COLORS.length] }}
                  />
                  {cp.name}
                </span>
              ))}
              <button
                type="button"
                onClick={() => setCompareIds([])}
                className="text-xs font-medium text-blue-600 hover:text-blue-700"
              >
                Clear
              </button>
            </div>
          </div>
          <CheckpointCompareChart checkpoints={comparedCheckpoints} />
        </section>
      )}

      {/* Search & Environment Filter Bar */}
      <section className="rounded-lg border border-slate-200 bg-white">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-5 py-3.5">
          <div className="relative w-full sm:w-72">
            <Search className="pointer-events-none absolute top-1/2 left-3 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Filter by name, note, environment, or algo..."
              className="w-full rounded-md border border-slate-200 bg-slate-50/50 py-1.5 pr-3 pl-8 text-xs text-slate-900 placeholder:text-slate-400 focus:border-blue-600 focus:bg-white focus:outline-none"
            />
          </div>

          <div className="flex flex-wrap items-center gap-1 rounded-md bg-slate-100 p-1">
            <button
              type="button"
              onClick={() => setEnvFilter('all')}
              className={`rounded px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap ${
                envFilter === 'all'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              All ({checkpoints.length})
            </button>
            {(Object.keys(ENV_CATALOG) as EnvId[]).map((id) => (
              <button
                key={id}
                type="button"
                onClick={() => setEnvFilter(id)}
                className={`rounded px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap ${
                  envFilter === id
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {ENV_CATALOG[id].shortName}
              </button>
            ))}
          </div>
        </div>

        {filtered.length === 0 ? (
          <div className="px-6 py-12 text-center">
            <p className="text-sm font-medium text-slate-800">No checkpoints found</p>
            <p className="mt-1 text-xs text-slate-500">
              Train an agent in the Train workspace and click Save Checkpoint to archive its weights here.
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50/70 text-[11px] font-medium text-slate-500">
                  <th className="w-10 px-4 py-2.5 text-center">Plot</th>
                  <th className="px-4 py-2.5">Checkpoint</th>
                  <th className="px-4 py-2.5">Environment</th>
                  <th className="px-4 py-2.5">Algorithm</th>
                  <th className="px-4 py-2.5 text-right">Episodes</th>
                  <th className="px-4 py-2.5 text-right">MA10 Return</th>
                  <th className="px-4 py-2.5 text-right">Best</th>
                  <th className="px-4 py-2.5 text-right">Solve Rate</th>
                  <th className="px-5 py-2.5 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200">
                {filtered.map((cp) => {
                  const isEditing = editingId === cp.id;
                  const isChecked = compareIds.includes(cp.id);
                  return (
                    <tr key={cp.id} className="hover:bg-slate-50 transition-colors">
                      <td className="px-4 py-3 text-center">
                        <input
                          type="checkbox"
                          checked={isChecked}
                          onChange={() => toggleCompare(cp.id)}
                          aria-label={`Compare ${cp.name}`}
                          className="h-3.5 w-3.5 rounded border-slate-300 text-blue-600 focus:ring-blue-600"
                        />
                      </td>
                      <td className="px-4 py-3">
                        {isEditing ? (
                          <div className="space-y-1.5 max-w-[260px]">
                            <input
                              type="text"
                              value={editName}
                              onChange={(e) => setEditName(e.target.value)}
                              className="w-full rounded border border-blue-400 px-2 py-1 text-xs font-medium text-slate-900 focus:outline-none"
                            />
                            <input
                              type="text"
                              value={editNotes}
                              onChange={(e) => setEditNotes(e.target.value)}
                              placeholder="Notes..."
                              className="w-full rounded border border-slate-200 px-2 py-1 text-[11px] text-slate-600 focus:outline-none"
                            />
                          </div>
                        ) : (
                          <>
                            <div className="font-medium text-slate-900">{cp.name}</div>
                            {cp.notes && (
                              <div className="text-[11px] text-slate-500 mt-0.5">{cp.notes}</div>
                            )}
                            <div className="font-mono text-[11px] text-slate-400 mt-0.5">
                              {new Date(cp.createdAt).toLocaleString(undefined, {
                                month: 'short',
                                day: 'numeric',
                                hour: '2-digit',
                                minute: '2-digit',
                              })}{' '}
                              · Seed {cp.hyperparams.seed}
                            </div>
                          </>
                        )}
                      </td>
                      <td className="px-4 py-3 text-slate-700">{ENV_CATALOG[cp.envId].shortName}</td>
                      <td className="px-4 py-3 text-slate-600">{ALGO_CATALOG[cp.algoId].shortName}</td>
                      <td className="px-4 py-3 text-right font-mono tabular-nums text-slate-700">
                        {cp.episodesTrained}
                      </td>
                      <td className="px-4 py-3 text-right font-mono font-medium tabular-nums text-slate-900">
                        {cp.movingAvgReward.toFixed(1)}
                      </td>
                      <td className="px-4 py-3 text-right font-mono tabular-nums text-slate-700">
                        {cp.bestReward.toFixed(1)}
                      </td>
                      <td className="px-4 py-3 text-right font-mono tabular-nums text-slate-700">
                        {cp.solveRate.toFixed(0)}%
                      </td>
                      <td className="px-5 py-3 text-right">
                        <div className="inline-flex items-center gap-1.5">
                          {isEditing ? (
                            <button
                              type="button"
                              onClick={() => commitEdit(cp.id)}
                              className="flex items-center gap-1 rounded bg-emerald-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-emerald-700"
                            >
                              <Check className="h-3 w-3" />
                              Save
                            </button>
                          ) : (
                            <button
                              type="button"
                              onClick={() => startEdit(cp)}
                              className="rounded border border-slate-200 p-1 text-slate-500 hover:bg-slate-100 hover:text-slate-900"
                              aria-label="Edit checkpoint metadata"
                            >
                              <Pencil className="h-3.5 w-3.5" />
                            </button>
                          )}
                          <button
                            type="button"
                            onClick={() => onLoadCheckpoint(cp)}
                            className="rounded border border-slate-200 bg-white px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-100 whitespace-nowrap"
                          >
                            Load
                          </button>
                          <button
                            type="button"
                            onClick={() => onEvaluateCheckpoint(cp)}
                            className="flex items-center gap-1 rounded border border-blue-200 bg-blue-50/70 px-2.5 py-1 text-[11px] font-medium text-blue-700 hover:bg-blue-100 whitespace-nowrap"
                          >
                            <PlayCircle className="h-3 w-3" />
                            Evaluate
                          </button>
                          <button
                            type="button"
                            onClick={() => handleExport(cp)}
                            className="rounded border border-slate-200 p-1 text-slate-500 hover:bg-slate-100 hover:text-slate-900"
                            aria-label="Export checkpoint JSON"
                          >
                            <Download className="h-3.5 w-3.5" />
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              setCompareIds((prev) => prev.filter((x) => x !== cp.id));
                              onDeleteCheckpoint(cp.id);
                            }}
                            className="rounded border border-slate-200 p-1 text-slate-500 hover:border-red-200 hover:bg-red-50 hover:text-red-600"
                            aria-label="Delete checkpoint"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
};
