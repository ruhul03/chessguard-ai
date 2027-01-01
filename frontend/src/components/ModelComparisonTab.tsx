import React, { useEffect, useMemo, useState } from 'react';
import { ArrowUpDown, BarChart3, RefreshCw, X, ZoomIn } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { EvaluationSummary, ModelMetricRow } from '../types';

type SortField = 'accuracy' | 'precision' | 'recall' | 'f1_score' | 'roc_auc' | 'test_infer_ms';

const SortHeader: React.FC<{
  label: string;
  field: SortField;
  activeField: SortField;
  onSort: (field: SortField) => void;
}> = ({ label, field, activeField, onSort }) => (
  <th className="py-2 px-2">
    <button
      onClick={() => onSort(field)}
      className={`inline-flex items-center gap-1 hover:text-stone-200 cursor-pointer ${
        activeField === field ? 'text-emerald-300 font-semibold' : ''
      }`}
    >
      {label}
      <ArrowUpDown className="w-3 h-3" />
    </button>
  </th>
);

export const ModelComparisonTab: React.FC = () => {
  const [summary, setSummary] = useState<EvaluationSummary | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [sortField, setSortField] = useState<SortField>('f1_score');
  const [sortDesc, setSortDesc] = useState<boolean>(true);
  const [zoomPlot, setZoomPlot] = useState<string | null>(null);

  const loadMetrics = async () => {
    setLoading(true);
    setError(null);
    try {
      const resp = await fetch('/api/model-metrics');
      if (!resp.ok) {
        const err = await resp.json();
        throw new Error(err.detail || 'Evaluation summary not ready');
      }
      setSummary(await resp.json());
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to load metrics');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    let cancelled = false;
    fetch('/api/model-metrics')
      .then(async (resp) => {
        if (!resp.ok) {
          const err = await resp.json();
          throw new Error(err.detail || 'Evaluation summary not ready');
        }
        return resp.json();
      })
      .then((data) => {
        if (!cancelled) setSummary(data);
      })
      .catch((e) => {
        if (!cancelled) {
          setError(e instanceof Error ? e.message : 'Failed to load metrics');
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!zoomPlot) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setZoomPlot(null);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [zoomPlot]);

  const sortedModels = useMemo(() => {
    if (!summary) return [];
    return [...summary.models].sort((a: ModelMetricRow, b: ModelMetricRow) => {
      const diff = Number(a[sortField]) - Number(b[sortField]);
      return sortDesc ? -diff : diff;
    });
  }, [summary, sortField, sortDesc]);

  const handleSort = (field: SortField) => {
    if (sortField === field) {
      setSortDesc((d) => !d);
    } else {
      setSortField(field);
      setSortDesc(field !== 'test_infer_ms');
    }
  };

  if (loading) {
    return (
      <div className="space-y-4">
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
          {[1, 2, 3, 4, 5].map((i) => (
            <div key={i} className="h-20 rounded-xl bg-[#211f1c] border border-stone-800 animate-pulse" />
          ))}
        </div>
        <div className="h-64 rounded-xl bg-[#211f1c] border border-stone-800 animate-pulse flex items-center justify-center text-xs text-stone-400">
          Loading ML evaluation benchmarks...
        </div>
      </div>
    );
  }

  if (error || !summary) {
    return (
      <div className="rounded-xl bg-[#211f1c] border border-amber-500/40 p-6 text-center space-y-3">
        <p className="text-sm text-amber-300">{error}</p>
        <button
          onClick={loadMetrics}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-stone-800 hover:bg-stone-700 text-xs font-medium cursor-pointer"
        >
          <RefreshCw className="w-3.5 h-3.5" /> Retry
        </button>
      </div>
    );
  }

  const chartData = summary.models.map((m) => ({
    name: m.name,
    Accuracy: Number((m.accuracy * 100).toFixed(1)),
    Precision: Number((m.precision * 100).toFixed(1)),
    Recall: Number((m.recall * 100).toFixed(1)),
    F1: Number((m.f1_score * 100).toFixed(1)),
  }));

  const eloSliceChartData = summary.models.map((m) => {
    const e = m.slices?.elo_brackets ?? {};
    return {
      name: m.name,
      '<1400': e['<1400'] ? Number((e['<1400'].accuracy * 100).toFixed(1)) : 0,
      '1400-1800': e['1400-1800'] ? Number((e['1400-1800'].accuracy * 100).toFixed(1)) : 0,
      '1800+': e['1800+'] ? Number((e['1800+'].accuracy * 100).toFixed(1)) : 0,
    };
  });

  const bestModel = [...summary.models].sort((a, b) => b.f1_score - a.f1_score)[0];

  return (
    <div className="space-y-6">
      {/* Dataset Overview */}
      <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
        {[
          { label: 'Total Samples', value: summary.dataset.total_samples },
          { label: 'Train Split (80%)', value: summary.dataset.train_samples },
          { label: 'Test Split (20%)', value: summary.dataset.test_samples },
          { label: 'Human Games', value: summary.dataset.human_samples },
          { label: 'Engine-Assisted', value: summary.dataset.cheat_samples },
        ].map((card) => (
          <div
            key={card.label}
            className="rounded-xl bg-[#211f1c] border border-stone-800 p-3.5 text-center"
          >
            <div className="text-[11px] text-stone-400">{card.label}</div>
            <div className="text-xl font-bold text-stone-100 mt-0.5">{card.value}</div>
          </div>
        ))}
      </div>

      {/* Sortable Metrics Table */}
      <div className="rounded-xl bg-[#211f1c] border border-stone-800 p-4 overflow-x-auto">
        <div className="flex items-center justify-between mb-3">
          <div className="flex items-center gap-2">
            <BarChart3 className="w-4 h-4 text-emerald-400" />
            <h3 className="text-sm font-bold text-stone-100">
              {summary.models.length}-Model Supervised Classification Benchmark (Click Headers to Sort)
            </h3>
          </div>
          {bestModel && (
            <span className="text-xs px-2.5 py-1 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
              Top F1: {bestModel.name} ({(bestModel.f1_score * 100).toFixed(2)}%)
            </span>
          )}
        </div>

        <table className="w-full text-xs text-left">
          <thead className="text-stone-400 border-b border-stone-800">
            <tr>
              <th className="py-2 pr-3">Model</th>
              <SortHeader label="Accuracy" field="accuracy" activeField={sortField} onSort={handleSort} />
              <SortHeader label="Precision" field="precision" activeField={sortField} onSort={handleSort} />
              <SortHeader label="Recall" field="recall" activeField={sortField} onSort={handleSort} />
              <SortHeader label="F1-Score (95% CI)" field="f1_score" activeField={sortField} onSort={handleSort} />
              <SortHeader label="ROC-AUC" field="roc_auc" activeField={sortField} onSort={handleSort} />
              <SortHeader label="Infer (ms)" field="test_infer_ms" activeField={sortField} onSort={handleSort} />
            </tr>
          </thead>
          <tbody className="divide-y divide-stone-800/70">
            {sortedModels.map((m) => (
              <tr key={m.key} className="hover:bg-stone-800/40">
                <td className="py-2.5 pr-3 font-semibold text-stone-100">{m.name}</td>
                <td className="py-2.5 px-2">{(m.accuracy * 100).toFixed(2)}%</td>
                <td className="py-2.5 px-2">{(m.precision * 100).toFixed(2)}%</td>
                <td className="py-2.5 px-2">{(m.recall * 100).toFixed(2)}%</td>
                <td className="py-2.5 px-2 font-semibold text-emerald-300">
                  {(m.f1_score * 100).toFixed(2)}%{' '}
                  <span className="text-[10px] font-normal text-stone-400">
                    [{(m.f1_ci_95[0] * 100).toFixed(1)}–{(m.f1_ci_95[1] * 100).toFixed(1)}]
                  </span>
                </td>
                <td className="py-2.5 px-2">{m.roc_auc.toFixed(4)}</td>
                <td className="py-2.5 px-2 text-stone-400">{m.test_infer_ms.toFixed(1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Slice-Based Error Analysis Table + Elo Chart */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 rounded-xl bg-[#211f1c] border border-stone-800 p-4 overflow-x-auto">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-400 mb-3">
            Slice-Based Accuracy Analysis (Elo Brackets & Cheating Intensity)
          </h3>
          <table className="w-full text-xs text-left">
            <thead className="text-stone-400 border-b border-stone-800">
              <tr>
                <th className="py-2 pr-3">Model</th>
                <th className="py-2 px-2">Elo &lt;1400</th>
                <th className="py-2 px-2">1400–1800</th>
                <th className="py-2 px-2">1800+</th>
                <th className="py-2 px-2">Human</th>
                <th className="py-2 px-2">Full</th>
                <th className="py-2 px-2">Selective</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-stone-800/70">
              {sortedModels.map((m) => {
                const e = m.slices?.elo_brackets ?? {};
                const c = m.slices?.cheat_modes ?? {};
                const fmt = (val?: number) => (val !== undefined ? `${(val * 100).toFixed(1)}%` : '—');
                return (
                  <tr key={m.key} className="hover:bg-stone-800/40">
                    <td className="py-2 pr-3 font-semibold text-stone-100">{m.name}</td>
                    <td className="py-2 px-2">{fmt(e['<1400']?.accuracy)}</td>
                    <td className="py-2 px-2">{fmt(e['1400-1800']?.accuracy)}</td>
                    <td className="py-2 px-2">{fmt(e['1800+']?.accuracy)}</td>
                    <td className="py-2 px-2 text-emerald-300">{fmt(c['human']?.detection_accuracy)}</td>
                    <td className="py-2 px-2 text-sky-300">{fmt(c['full']?.detection_accuracy)}</td>
                    <td className="py-2 px-2 text-amber-300">{fmt(c['selective']?.detection_accuracy)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <div className="lg:col-span-5 rounded-xl bg-[#211f1c] border border-stone-800 p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-400 mb-3">
            Accuracy by Elo Bracket (%)
          </h3>
          <div className="h-60 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={eloSliceChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#2e2b27" />
                <XAxis dataKey="name" stroke="#a8a29e" tick={{ fontSize: 9 }} />
                <YAxis domain={[60, 100]} stroke="#a8a29e" tick={{ fontSize: 10 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#1c1a17',
                    borderColor: '#44403c',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Bar dataKey="<1400" fill="#10b981" radius={[3, 3, 0, 0]} />
                <Bar dataKey="1400-1800" fill="#38bdf8" radius={[3, 3, 0, 0]} />
                <Bar dataKey="1800+" fill="#f59e0b" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Interactive Recharts Comparison + Top Features */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 rounded-xl bg-[#211f1c] border border-stone-800 p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-400 mb-3">
            Accuracy, Precision, Recall & F1 Comparison (%)
          </h3>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#2e2b27" />
                <XAxis dataKey="name" stroke="#a8a29e" tick={{ fontSize: 10 }} />
                <YAxis domain={[50, 100]} stroke="#a8a29e" tick={{ fontSize: 10 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#1c1a17',
                    borderColor: '#44403c',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Bar dataKey="Accuracy" fill="#38bdf8" radius={[3, 3, 0, 0]} />
                <Bar dataKey="Precision" fill="#10b981" radius={[3, 3, 0, 0]} />
                <Bar dataKey="Recall" fill="#f59e0b" radius={[3, 3, 0, 0]} />
                <Bar dataKey="F1" fill="#a855f7" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-5 rounded-xl bg-[#211f1c] border border-stone-800 p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-400 mb-3">
            Top Feature Importances (XGBoost SHAP)
          </h3>
          <div className="space-y-2 max-h-72 overflow-y-auto pr-1">
            {summary.feature_importance.slice(0, 10).map((fi) => {
              const maxVal = summary.feature_importance[0]?.importance || 1;
              const pct = (fi.importance / maxVal) * 100;
              return (
                <div key={fi.feature} className="text-xs">
                  <div className="flex justify-between mb-0.5">
                    <span className="font-mono text-stone-200">{fi.feature}</span>
                    <span className="text-stone-400">{fi.importance.toFixed(4)}</span>
                  </div>
                  <div className="h-1.5 w-full rounded-full bg-stone-800">
                    <div
                      className="h-full rounded-full bg-emerald-500"
                      style={{ width: `${Math.max(4, pct)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Unsupervised Learning: K-Means Clustering & PCA */}
      {summary.unsupervised_kmeans && (
        <div className="rounded-xl bg-[#211f1c] border border-stone-800 p-4 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-bold text-stone-100">
                Unsupervised Learning: K-Means Clustering & 2D PCA Projection
              </h3>
              <p className="text-xs text-stone-400">
                Discovers natural gameplay clusters without labels (standardized features fitted on train split only).
              </p>
            </div>
            <div className="flex flex-wrap gap-2 text-xs">
              <span className="px-2.5 py-1 rounded-full bg-sky-500/15 text-sky-300 border border-sky-500/30">
                Optimal k={summary.unsupervised_kmeans.optimal_k} (Silhouette=
                {summary.unsupervised_kmeans.optimal_silhouette_test.toFixed(3)})
              </span>
              <span className="px-2.5 py-1 rounded-full bg-purple-500/15 text-purple-300 border border-purple-500/30">
                k=2 ARI={summary.unsupervised_kmeans.ari_k2.toFixed(3)} • NMI=
                {summary.unsupervised_kmeans.nmi_k2.toFixed(3)}
              </span>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead className="text-stone-400 border-b border-stone-800">
                <tr>
                  <th className="py-2 pr-3">Cluster</th>
                  <th className="py-2 px-2">Test Count</th>
                  <th className="py-2 px-2">Cheat Share</th>
                  <th className="py-2 px-2">Mean ACPL</th>
                  <th className="py-2 px-2">Mean Top-1 Match</th>
                  <th className="py-2 px-2">Mean Elo</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-stone-800/70">
                {summary.unsupervised_kmeans.cluster_profiles.map((cp) => (
                  <tr key={cp.cluster} className="hover:bg-stone-800/40">
                    <td className="py-2 pr-3 font-semibold text-sky-300">Cluster #{cp.cluster}</td>
                    <td className="py-2 px-2">{cp.count}</td>
                    <td className="py-2 px-2 font-semibold">
                      {(cp.cheat_rate * 100).toFixed(1)}%
                    </td>
                    <td className="py-2 px-2">{cp.mean_acpl.toFixed(1)}</td>
                    <td className="py-2 px-2">{(cp.mean_top1_match_rate * 100).toFixed(1)}%</td>
                    <td className="py-2 px-2">{cp.mean_elo.toFixed(0)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Precision-First Threshold Calibration & External Validation */}
      {summary.threshold_analysis && summary.threshold_analysis.length > 0 && (
        <div className="rounded-xl bg-[#211f1c] border border-stone-800 p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-bold text-stone-100">
                Precision-First Threshold Calibration (XGBoost)
              </h3>
              <p className="text-xs text-stone-400">
                Raising the decision threshold trades Recall for higher Precision to protect innocent players from false accusations.
              </p>
            </div>
            {summary.external_tos_validation && (
              <span className="text-xs px-2.5 py-1 rounded-full bg-stone-800 border border-stone-700 text-stone-300">
                {summary.external_tos_validation.available
                  ? `External TOS Check: ${summary.external_tos_validation.games_evaluated} games (${summary.external_tos_validation.mean_xgb_cheat_prob}% mean risk)`
                  : `Lichess Sanity Check: 0 TOS-banned accounts among ${summary.external_tos_validation.checked_users ?? 500} baseline players`}
              </span>
            )}
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead className="text-stone-400 border-b border-stone-800">
                <tr>
                  <th className="py-2 pr-3">Threshold</th>
                  <th className="py-2 px-2">Precision</th>
                  <th className="py-2 px-2">Recall</th>
                  <th className="py-2 px-2">F1-Score</th>
                  <th className="py-2 px-2">False Positive Rate</th>
                  <th className="py-2 px-2">Innocent Flagged</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-stone-800/70">
                {summary.threshold_analysis.map((row) => (
                  <tr key={row.threshold} className="hover:bg-stone-800/40">
                    <td className="py-2 pr-3 font-mono font-semibold text-stone-100">
                      ≥ {(row.threshold * 100).toFixed(0)}%
                    </td>
                    <td className="py-2 px-2 text-emerald-300 font-semibold">
                      {(row.precision * 100).toFixed(2)}%
                    </td>
                    <td className="py-2 px-2">{(row.recall * 100).toFixed(2)}%</td>
                    <td className="py-2 px-2">{(row.f1_score * 100).toFixed(2)}%</td>
                    <td className="py-2 px-2 text-amber-300">
                      {(row.false_positive_rate * 100).toFixed(2)}%
                    </td>
                    <td className="py-2 px-2 text-stone-300">{row.false_positives}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Report Plots Gallery (Click to Zoom Lightbox) */}
      {summary.plots.length > 0 && (
        <div className="rounded-xl bg-[#211f1c] border border-stone-800 p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-400 mb-3">
            Generated Lab Report Figures (Click Any Plot to Zoom)
          </h3>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {summary.plots.map((src) => (
              <button
                key={src}
                onClick={() => setZoomPlot(src)}
                className="group relative rounded-lg overflow-hidden border border-stone-800 bg-[#161512] p-2 text-left cursor-pointer hover:border-emerald-500/60 transition"
              >
                <img src={src} alt={src} className="w-full h-auto rounded" loading="lazy" />
                <span className="absolute top-3 right-3 p-1.5 rounded-lg bg-black/70 text-stone-200 opacity-0 group-hover:opacity-100 transition">
                  <ZoomIn className="w-4 h-4" />
                </span>
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Lightbox Modal */}
      {zoomPlot && (
        <div
          onClick={() => setZoomPlot(null)}
          className="fixed inset-0 z-50 bg-black/85 backdrop-blur-sm flex items-center justify-center p-4"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="relative max-w-6xl w-full bg-[#1b1a17] border border-stone-700 rounded-xl p-3 shadow-2xl"
          >
            <button
              onClick={() => setZoomPlot(null)}
              className="absolute top-3 right-3 p-2 rounded-lg bg-stone-800 hover:bg-stone-700 text-stone-200 cursor-pointer"
              title="Close (Esc)"
              aria-label="Close figure preview"
            >
              <X className="w-4 h-4" />
            </button>
            <img
              src={zoomPlot}
              alt={zoomPlot}
              className="w-full max-h-[85vh] object-contain rounded"
            />
          </div>
        </div>
      )}
    </div>
  );
};
