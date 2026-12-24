import React, { useMemo, useState } from 'react';
import { Chess } from 'chess.js';
import { Chessboard } from 'react-chessboard';
import type { Arrow } from 'react-chessboard';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronFirst,
  ChevronLast,
  ChevronLeft,
  ChevronRight,
  FileUp,
  Search,
  ShieldAlert,
  Sparkles,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { EvalBar } from './EvalBar';
import type { AnalyzePGNResponse, PlayerReport, PlyAnalysis } from '../types';

const QUALITY_STYLES: Record<PlyAnalysis['quality'], string> = {
  Best: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40',
  Excellent: 'bg-green-500/20 text-green-300 border-green-500/40',
  Good: 'bg-lime-500/20 text-lime-300 border-lime-500/40',
  Inaccuracy: 'bg-yellow-500/20 text-yellow-300 border-yellow-500/40',
  Mistake: 'bg-orange-500/20 text-orange-300 border-orange-500/40',
  Blunder: 'bg-red-500/20 text-red-300 border-red-500/40',
};

const PlayerVerdictCard: React.FC<{
  side: 'White' | 'Black';
  playerName: string;
  report?: PlayerReport;
}> = ({ side, playerName, report }) => {
  if (!report || report.error) {
    return (
      <div className="rounded-xl bg-[#211f1c] border border-stone-800 p-4 text-xs text-stone-400">
        {side}: {report?.error ?? 'No report available.'}
      </div>
    );
  }

  const verdict = report.verdict;
  const feats = report.features ?? {};
  const prob = verdict?.primary_cheat_probability ?? 0;
  const isHigh = prob >= 75;
  const isMed = prob >= 45 && prob < 75;

  return (
    <div
      className={`rounded-xl bg-[#211f1c] border p-4 shadow-lg ${
        isHigh
          ? 'border-red-500/60'
          : isMed
            ? 'border-amber-500/50'
            : 'border-emerald-500/40'
      }`}
    >
      <div className="flex items-start justify-between gap-2 mb-3">
        <div>
          <span className="text-[11px] uppercase tracking-wider text-stone-400">
            {side} • Elo {String(feats.player_elo ?? '?')}
          </span>
          <h4 className="text-base font-bold text-stone-100 truncate max-w-[220px]">
            {playerName}
          </h4>
        </div>
        <div
          className={`flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold border ${
            isHigh
              ? 'bg-red-500/15 text-red-300 border-red-500/40'
              : isMed
                ? 'bg-amber-500/15 text-amber-300 border-amber-500/40'
                : 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40'
          }`}
        >
          {isHigh ? (
            <ShieldAlert className="w-3.5 h-3.5" />
          ) : isMed ? (
            <AlertTriangle className="w-3.5 h-3.5" />
          ) : (
            <CheckCircle2 className="w-3.5 h-3.5" />
          )}
          {verdict?.risk_level ?? 'Analyzed'} ({prob.toFixed(1)}%)
        </div>
      </div>

      {/* Key Chess Forensics Metrics */}
      <div className="grid grid-cols-3 gap-2 mb-4 text-center">
        <div className="bg-[#181714] rounded-lg p-2 border border-stone-800">
          <div className="text-[10px] text-stone-400">ACPL</div>
          <div className="text-sm font-bold text-stone-100">
            {Number(feats.acpl ?? 0).toFixed(1)}
          </div>
          <div className="text-[10px] text-stone-500">
            Exp: {Number(feats.elo_expected_acpl ?? 0).toFixed(0)}
          </div>
        </div>
        <div className="bg-[#181714] rounded-lg p-2 border border-stone-800">
          <div className="text-[10px] text-stone-400">Top-1 Match</div>
          <div className="text-sm font-bold text-stone-100">
            {(Number(feats.top1_match_rate ?? 0) * 100).toFixed(1)}%
          </div>
          <div className="text-[10px] text-stone-500">
            Crit: {(Number(feats.critical_top1_rate ?? 0) * 100).toFixed(0)}%
          </div>
        </div>
        <div className="bg-[#181714] rounded-lg p-2 border border-stone-800">
          <div className="text-[10px] text-stone-400">Top-1 Streak</div>
          <div className="text-sm font-bold text-stone-100">
            {String(feats.max_top1_streak ?? 0)}
          </div>
          <div className="text-[10px] text-stone-500">
            Blunder: {(Number(feats.blunder_rate ?? 0) * 100).toFixed(1)}%
          </div>
        </div>
      </div>

      {/* Monte Carlo & Unsupervised K-Means Diagnostics */}
      {(verdict?.monte_carlo?.available || verdict?.kmeans_cluster !== null) && (
        <div className="mb-3 rounded-lg bg-[#181714] border border-stone-800 p-2.5 text-[11px] space-y-1">
          {verdict?.monte_carlo?.available && (
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-stone-400">
                Monte Carlo ({verdict.monte_carlo.n_simulations} trials):
              </span>
              <span
                className={`font-semibold ${
                  (verdict.monte_carlo.joint_p_value ?? 1) < 0.05
                    ? 'text-amber-300'
                    : 'text-emerald-300'
                }`}
              >
                p={verdict.monte_carlo.joint_p_value?.toFixed(4)} • Z={verdict.monte_carlo.z_score_acpl} ({verdict.monte_carlo.verdict})
              </span>
            </div>
          )}
          {verdict?.monte_carlo?.expected_human_acpl_95 && (
            <div className="flex justify-between text-stone-500">
              <span>Expected Human ACPL (95% CI):</span>
              <span>
                {verdict.monte_carlo.expected_human_acpl_95[0]} – {verdict.monte_carlo.expected_human_acpl_95[1]}
              </span>
            </div>
          )}
          {verdict?.kmeans_cluster !== null && verdict?.kmeans_cluster !== undefined && (
            <div className="flex justify-between text-stone-400">
              <span>Unsupervised K-Means Archetype:</span>
              <span className="font-mono text-sky-300">Cluster #{verdict.kmeans_cluster}</span>
            </div>
          )}
        </div>
      )}

      {/* All 7 Supervised ML Models Breakdown */}
      {verdict?.loaded ? (
        <div className="space-y-1.5">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-stone-400 mb-1">
            All {verdict.predictions.length} Supervised ML Model Verdicts
          </div>
          {verdict.predictions.map((pred) => (
            <div key={pred.key} className="text-xs">
              <div className="flex justify-between mb-0.5">
                <span className="text-stone-300">{pred.name}</span>
                <span
                  className={
                    pred.flagged ? 'text-red-300 font-semibold' : 'text-emerald-300 font-medium'
                  }
                >
                  {pred.cheat_probability.toFixed(1)}% ({pred.prediction})
                </span>
              </div>
              <div className="h-1.5 w-full rounded-full bg-stone-800 overflow-hidden">
                <div
                  className={`h-full rounded-full transition-all duration-500 ${
                    pred.cheat_probability >= 70
                      ? 'bg-red-500'
                      : pred.cheat_probability >= 45
                        ? 'bg-amber-500'
                        : 'bg-emerald-500'
                  }`}
                  style={{ width: `${Math.max(3, pred.cheat_probability)}%` }}
                />
              </div>
            </div>
          ))}
        </div>
      ) : (
        <div className="text-xs text-amber-300 bg-amber-500/10 border border-amber-500/30 rounded-lg p-2">
          Trained ML models not loaded yet. Run ML training to enable 6-model cheating verdicts.
        </div>
      )}
    </div>
  );
};

export const CheatingDetectorTab: React.FC = () => {
  const [pgnText, setPgnText] = useState<string>('');
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AnalyzePGNResponse | null>(null);
  const [selectedPlyIdx, setSelectedPlyIdx] = useState<number>(0);

  const loadSample = async (kind: 'human_game' | 'cheating_game') => {
    setError(null);
    try {
      const resp = await fetch('/api/sample-pgns');
      const data = await resp.json();
      if (data[kind]) {
        setPgnText(data[kind]);
      } else {
        setError('Sample not generated yet—paste any PGN or build the dataset first.');
      }
    } catch {
      setError('Failed to fetch sample PGNs from backend.');
    }
  };

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') setPgnText(reader.result);
    };
    reader.readAsText(file);
  };

  const analyzeGame = async () => {
    if (!pgnText.trim()) {
      setError('Please paste a PGN or load a sample game first.');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const resp = await fetch('/api/analyze-pgn', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ pgn: pgnText, time_per_ply: 0.04 }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || 'Analysis failed');
      }
      setResult(data);
      setSelectedPlyIdx(0);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to analyze PGN');
    } finally {
      setLoading(false);
    }
  };

  const currentPly = result?.plies[selectedPlyIdx] ?? null;
  const currentFen = currentPly?.fen_after ?? new Chess().fen();

  const arrows: Arrow[] = useMemo(() => {
    if (!currentPly || !currentPly.best_move_uci || currentPly.best_move_uci.length < 4) return [];
    const list: Arrow[] = [
      {
        startSquare: currentPly.best_move_uci.slice(0, 2),
        endSquare: currentPly.best_move_uci.slice(2, 4),
        color: 'rgba(16, 185, 129, 0.85)',
      },
    ];
    return list;
  }, [currentPly]);

  const squareStyles = useMemo(() => {
    if (!currentPly || currentPly.uci.length < 4) return {};
    return {
      [currentPly.uci.slice(0, 2)]: { backgroundColor: 'rgba(255, 255, 0, 0.22)' },
      [currentPly.uci.slice(2, 4)]: { backgroundColor: 'rgba(255, 255, 0, 0.34)' },
    };
  }, [currentPly]);

  const chartData = useMemo(() => {
    if (!result) return [];
    return result.plies.map((p, idx) => ({
      idx,
      ply: p.ply,
      label: `${p.move_number}${p.color === 'white' ? '.' : '...'} ${p.san}`,
      whiteWinPct: Math.round(p.wdl_after_white[0] + 0.5 * p.wdl_after_white[1]),
      cpl: p.cpl,
      quality: p.quality,
    }));
  }, [result]);

  return (
    <div className="space-y-6">
      {/* PGN Input Bar */}
      <div className="rounded-xl bg-[#211f1c] border border-stone-800 p-4 shadow-lg">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
          <div>
            <h2 className="text-base font-bold text-stone-100">
              Analyze Any Game PGN for Engine Assistance
            </h2>
            <p className="text-xs text-stone-400">
              Stockfish evaluates every ply (MultiPV=3 + WDL) and scores both players across all 6 trained ML models.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={() => loadSample('human_game')}
              className="px-3 py-1.5 rounded-lg bg-stone-800 hover:bg-stone-700 text-xs font-medium text-stone-200 cursor-pointer"
            >
              Load Sample Human
            </button>
            <button
              onClick={() => loadSample('cheating_game')}
              className="px-3 py-1.5 rounded-lg bg-red-500/15 hover:bg-red-500/25 border border-red-500/30 text-xs font-medium text-red-300 cursor-pointer"
            >
              Load Sample Cheater
            </button>
            <label className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-stone-800 hover:bg-stone-700 text-xs font-medium text-stone-200 cursor-pointer">
              <FileUp className="w-3.5 h-3.5" />
              Upload .pgn
              <input type="file" accept=".pgn,.txt" onChange={handleFileUpload} className="hidden" />
            </label>
          </div>
        </div>

        <textarea
          rows={4}
          value={pgnText}
          onChange={(e) => setPgnText(e.target.value)}
          placeholder='Paste PGN here (e.g. [White "Player1"] [Black "Player2"] 1. e4 e5 2. Nf3 ...)'
          className="w-full rounded-lg bg-[#161512] border border-stone-700 p-3 text-xs font-mono text-stone-200 focus:outline-none focus:border-emerald-500"
        />

        <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
          {error ? <span className="text-xs text-red-400">{error}</span> : <span />}
          <button
            onClick={analyzeGame}
            disabled={loading}
            className="flex items-center gap-2 px-5 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-sm font-semibold text-white shadow cursor-pointer"
          >
            {loading ? (
              <>
                <Sparkles className="w-4 h-4 animate-spin" /> Evaluating Moves & Running 6 ML Models...
              </>
            ) : (
              <>
                <Search className="w-4 h-4" /> Analyze PGN
              </>
            )}
          </button>
        </div>
      </div>

      {/* Analysis Results */}
      {result && (
        <>
          {/* White & Black ML Verdicts */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <PlayerVerdictCard
              side="White"
              playerName={result.headers.White || 'White'}
              report={result.white_report}
            />
            <PlayerVerdictCard
              side="Black"
              playerName={result.headers.Black || 'Black'}
              report={result.black_report}
            />
          </div>

          {/* Interactive Board Replay + Move Quality Table + Eval Graph */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            <div className="lg:col-span-6 flex flex-col items-center">
              <div className="flex items-start gap-3 w-full justify-center">
                <EvalBar
                  cpWhite={currentPly?.eval_after_cp_white ?? 0}
                  mateWhite={null}
                  wdlWhite={{
                    win: currentPly?.wdl_after_white[0] ?? 34,
                    draw: currentPly?.wdl_after_white[1] ?? 48,
                    loss: currentPly?.wdl_after_white[2] ?? 18,
                  }}
                />
                <div className="w-full max-w-[440px] aspect-square rounded-lg overflow-hidden border border-stone-700 shadow-2xl">
                  <Chessboard
                    options={{
                      position: currentFen,
                      allowDragging: false,
                      arrows,
                      squareStyles,
                      darkSquareStyle: { backgroundColor: '#739552' },
                      lightSquareStyle: { backgroundColor: '#ebecd0' },
                    }}
                  />
                </div>
              </div>

              <div className="mt-3 flex items-center gap-2">
                <button
                  onClick={() => setSelectedPlyIdx(0)}
                  className="p-2 rounded-lg bg-[#262421] hover:bg-stone-700 border border-stone-700 cursor-pointer"
                >
                  <ChevronFirst className="w-4 h-4" />
                </button>
                <button
                  onClick={() => setSelectedPlyIdx((i) => Math.max(0, i - 1))}
                  className="p-2 rounded-lg bg-[#262421] hover:bg-stone-700 border border-stone-700 cursor-pointer"
                >
                  <ChevronLeft className="w-4 h-4" />
                </button>
                <span className="text-xs text-stone-300 px-2">
                  Move {selectedPlyIdx + 1} / {result.plies.length}
                </span>
                <button
                  onClick={() =>
                    setSelectedPlyIdx((i) => Math.min(result.plies.length - 1, i + 1))
                  }
                  className="p-2 rounded-lg bg-[#262421] hover:bg-stone-700 border border-stone-700 cursor-pointer"
                >
                  <ChevronRight className="w-4 h-4" />
                </button>
                <button
                  onClick={() => setSelectedPlyIdx(Math.max(0, result.plies.length - 1))}
                  className="p-2 rounded-lg bg-[#262421] hover:bg-stone-700 border border-stone-700 cursor-pointer"
                >
                  <ChevronLast className="w-4 h-4" />
                </button>
              </div>
            </div>

            <div className="lg:col-span-6 space-y-4">
              {/* Selected Move Detail */}
              {currentPly && (
                <div className="rounded-xl bg-[#211f1c] border border-stone-800 p-4">
                  <div className="flex items-center justify-between mb-2">
                    <div className="text-sm font-bold text-stone-100">
                      {currentPly.move_number}
                      {currentPly.color === 'white' ? '. ' : '... '}
                      {currentPly.san}
                      <span className="ml-2 text-xs font-normal text-stone-400">
                        (Engine Best: <strong className="text-emerald-300">{currentPly.best_move_san}</strong>)
                      </span>
                    </div>
                    <span
                      className={`text-xs px-2.5 py-0.5 rounded-full border font-semibold ${
                        QUALITY_STYLES[currentPly.quality]
                      }`}
                    >
                      {currentPly.quality}
                    </span>
                  </div>
                  <div className="grid grid-cols-3 gap-2 text-xs text-stone-400">
                    <div>
                      CPL: <strong className="text-stone-100">{currentPly.cpl}</strong>
                    </div>
                    <div>
                      Top-1 Match:{' '}
                      <strong className={currentPly.is_top1 ? 'text-emerald-300' : 'text-stone-300'}>
                        {currentPly.is_top1 ? 'Yes' : 'No'}
                      </strong>
                    </div>
                    <div>
                      Sharpness Gap:{' '}
                      <strong className="text-stone-100">{currentPly.eval_gap_top1_top2} cp</strong>
                    </div>
                  </div>
                </div>
              )}

              {/* Win% Evaluation Graph */}
              <div className="rounded-xl bg-[#211f1c] border border-stone-800 p-4">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-400 mb-2">
                  White Win Probability Timeline (Click to Jump)
                </h3>
                <div className="h-44 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart
                      data={chartData}
                      onClick={(state) => {
                        if (state && typeof state.activeTooltipIndex === 'number') {
                          setSelectedPlyIdx(state.activeTooltipIndex);
                        }
                      }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#2e2b27" />
                      <XAxis dataKey="ply" stroke="#78716c" tick={{ fontSize: 10 }} />
                      <YAxis domain={[0, 100]} stroke="#78716c" tick={{ fontSize: 10 }} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#1c1a17',
                          borderColor: '#44403c',
                          fontSize: '12px',
                        }}
                      />
                      <Area
                        type="monotone"
                        dataKey="whiteWinPct"
                        name="White Win %"
                        stroke="#10b981"
                        fill="#10b981"
                        fillOpacity={0.22}
                      />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Move-by-move Forensic Table */}
              <div className="rounded-xl bg-[#211f1c] border border-stone-800 p-4">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-400 mb-2">
                  Move Forensics
                </h3>
                <div className="max-h-60 overflow-y-auto divide-y divide-stone-800/80 text-xs">
                  {result.plies.map((p, idx) => (
                    <button
                      key={p.ply}
                      onClick={() => setSelectedPlyIdx(idx)}
                      className={`w-full grid grid-cols-12 items-center px-2 py-1.5 text-left cursor-pointer ${
                        idx === selectedPlyIdx
                          ? 'bg-emerald-500/15 text-stone-100'
                          : 'hover:bg-stone-800/50 text-stone-300'
                      }`}
                    >
                      <span className="col-span-2 text-stone-500">
                        {p.move_number}
                        {p.color === 'white' ? '.' : '...'}
                      </span>
                      <span className="col-span-2 font-semibold">{p.san}</span>
                      <span className="col-span-3 text-stone-400">Best: {p.best_move_san}</span>
                      <span className="col-span-2 text-stone-400">{p.cpl} cp</span>
                      <span className="col-span-3 text-right">
                        <span
                          className={`px-1.5 py-0.5 rounded border text-[10px] ${
                            QUALITY_STYLES[p.quality]
                          }`}
                        >
                          {p.quality}
                        </span>
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
};
