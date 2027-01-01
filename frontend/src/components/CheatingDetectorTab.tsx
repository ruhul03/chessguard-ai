import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Chess } from 'chess.js';
import { Chessboard } from 'react-chessboard';
import type { Arrow } from 'react-chessboard';
import {
  AlertTriangle,
  Award,
  CheckCircle2,
  ChevronFirst,
  ChevronLast,
  ChevronLeft,
  ChevronRight,
  Download,
  ExternalLink,
  FileUp,
  FlipVertical,
  Layers,
  Link2,
  Search,
  ShieldAlert,
  Sparkles,
  Users,
  Volume2,
  VolumeX,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { EvalBar } from './EvalBar';
import { PlayerBar } from './PlayerBar';
import type {
  AnalyzePGNResponse,
  BatchAuditResponse,
  GameReviewResponse,
  PlayerReport,
  PlyAnalysis,
} from '../types';
import {
  computeMaterialAndCaptures,
  findCheckedKingSquare,
  playChessSound,
  QUALITY_BADGE_STYLES,
  scrollChildInsideContainer,
  soundForSan,
} from '../utils/chessHelpers';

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
      <div className="grid grid-cols-4 gap-2 mb-3 text-center">
        <div className="bg-[#181714] rounded-lg p-2 border border-stone-800">
          <div className="text-[10px] text-stone-400">Accuracy</div>
          <div className="text-sm font-bold text-emerald-300">
            {report.quality_summary ? `${report.quality_summary.accuracy_pct}%` : '—'}
          </div>
          <div className="text-[10px] text-stone-500">CAPS</div>
        </div>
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
          <div className="text-[10px] text-stone-400">Top-1</div>
          <div className="text-sm font-bold text-stone-100">
            {(Number(feats.top1_match_rate ?? 0) * 100).toFixed(1)}%
          </div>
          <div className="text-[10px] text-stone-500">
            Crit: {(Number(feats.critical_top1_rate ?? 0) * 100).toFixed(0)}%
          </div>
        </div>
        <div className="bg-[#181714] rounded-lg p-2 border border-stone-800">
          <div className="text-[10px] text-stone-400">Streak</div>
          <div className="text-sm font-bold text-stone-100">
            {String(feats.max_top1_streak ?? 0)}
          </div>
          <div className="text-[10px] text-stone-500">
            Blnd: {(Number(feats.blunder_rate ?? 0) * 100).toFixed(1)}%
          </div>
        </div>
      </div>

      {/* Move Quality Breakdown Pills */}
      {report.quality_summary && (
        <div className="mb-3 flex flex-wrap gap-1.5 text-[10px]">
          {(
            [
              ['Best', 'text-emerald-300 border-emerald-500/30 bg-emerald-500/10'],
              ['Excellent', 'text-green-300 border-green-500/30 bg-green-500/10'],
              ['Good', 'text-lime-300 border-lime-500/30 bg-lime-500/10'],
              ['Inaccuracy', 'text-yellow-300 border-yellow-500/30 bg-yellow-500/10'],
              ['Mistake', 'text-orange-300 border-orange-500/30 bg-orange-500/10'],
              ['Blunder', 'text-red-300 border-red-500/30 bg-red-500/10'],
            ] as const
          ).map(([label, cls]) => (
            <span key={label} className={`px-1.5 py-0.5 rounded border ${cls}`}>
              {label}: <strong>{report.quality_summary?.counts[label] ?? 0}</strong>
            </span>
          ))}
        </div>
      )}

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

      {/* Local SHAP Explanations (Why XGBoost scored this game) */}
      {verdict?.local_shap && verdict.local_shap.length > 0 && (
        <div className="mb-3 rounded-lg bg-[#181714] border border-stone-800 p-2.5 text-[11px] space-y-1.5">
          <div className="font-semibold uppercase tracking-wider text-stone-400 text-[10px]">
            Top Local SHAP Drivers (XGBoost)
          </div>
          {verdict.local_shap.map((drv) => (
            <div key={drv.feature} className="flex items-center justify-between gap-2">
              <span className="font-mono text-stone-300 truncate">
                {drv.feature} = {drv.value}
              </span>
              <span
                className={`font-semibold shrink-0 ${
                  drv.shap_impact >= 0 ? 'text-red-300' : 'text-emerald-300'
                }`}
              >
                {drv.shap_impact >= 0 ? `+${drv.shap_impact}` : drv.shap_impact} → {drv.direction}
              </span>
            </div>
          ))}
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
          Trained ML models not loaded yet. Run ML training to enable cheating verdicts.
        </div>
      )}
    </div>
  );
};

const RECENT_ANALYSES_KEY = 'chessguard_recent_analyses_v1';

interface CachedAnalysisEntry {
  id: string;
  label: string;
  pgn: string;
  result: AnalyzePGNResponse;
}

export const CheatingDetectorTab: React.FC<{
  isActive?: boolean;
  externalData?: { pgn: string; preEvaluated?: GameReviewResponse; nonce: number } | null;
  onOpenInLiveBoard?: (fen: string) => void;
  onOpenInReview?: (pgn: string, preEvaluated?: AnalyzePGNResponse) => void;
}> = ({ isActive = true, externalData, onOpenInLiveBoard, onOpenInReview }) => {
  const [auditMode, setAuditMode] = useState<'single' | 'batch'>('single');
  const [pgnText, setPgnText] = useState<string>('');
  const [targetPlayer, setTargetPlayer] = useState<string>('');
  const [lichessUrl, setLichessUrl] = useState<string>('');
  const [fetchingLichess, setFetchingLichess] = useState<boolean>(false);
  const [loading, setLoading] = useState<boolean>(false);
  const [progress, setProgress] = useState<{
    ply: number;
    total: number;
    san: string;
    label?: string;
  } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AnalyzePGNResponse | null>(null);
  const [recentAnalyses, setRecentAnalyses] = useState<CachedAnalysisEntry[]>(() => {
    try {
      const raw = localStorage.getItem(RECENT_ANALYSES_KEY);
      return raw ? JSON.parse(raw) : [];
    } catch {
      return [];
    }
  });
  const [batchResult, setBatchResult] = useState<BatchAuditResponse | null>(null);
  const [selectedPlyIdx, setSelectedPlyIdx] = useState<number>(0);
  const [orientation, setOrientation] = useState<'white' | 'black'>('white');
  const [chartMode, setChartMode] = useState<'win' | 'cpl' | 'time'>('win');
  const [muted, setMuted] = useState<boolean>(false);
  const handledExternalNonceRef = useRef<number | null>(null);
  const moveListContainerRef = useRef<HTMLDivElement | null>(null);
  const activeMoveBtnRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (!isActive) return;
    scrollChildInsideContainer(moveListContainerRef.current, activeMoveBtnRef.current);
  }, [isActive, selectedPlyIdx]);

  const loadSample = async (
    kind: 'human_game' | 'cheating_game' | 'selective_cheating_game'
  ) => {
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

  const fetchLichessGame = async () => {
    if (!lichessUrl.trim()) return;
    setFetchingLichess(true);
    setError(null);
    try {
      const resp = await fetch('/api/fetch-lichess-game', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url_or_id: lichessUrl.trim() }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || 'Could not fetch Lichess game');
      setPgnText(data.pgn);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Lichess import failed');
    } finally {
      setFetchingLichess(false);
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

  const saveAnalysisResult = useCallback((data: AnalyzePGNResponse, sourcePgn: string) => {
    setResult(data);
    setSelectedPlyIdx(0);
    const label = `${data.headers.White || 'White'} vs ${data.headers.Black || 'Black'}`;
    const entry: CachedAnalysisEntry = {
      id: `${Date.now()}`,
      label,
      pgn: sourcePgn,
      result: data,
    };
    setRecentAnalyses((prev) => {
      const updated = [entry, ...prev.filter((p) => p.label !== label)].slice(0, 4);
      try {
        localStorage.setItem(RECENT_ANALYSES_KEY, JSON.stringify(updated));
      } catch {
        // ignore quota errors
      }
      return updated;
    });
  }, []);

  const scorePreEvaluatedPlies = useCallback(
    async (pre: GameReviewResponse, sourcePgn: string) => {
      setLoading(true);
      setError(null);
      setBatchResult(null);
      try {
        const resp = await fetch('/api/score-plies', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            headers: pre.headers,
            total_plies: pre.total_plies,
            plies: pre.plies,
          }),
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.detail || 'Scoring failed');
        saveAnalysisResult(data, sourcePgn);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to score pre-evaluated plies');
      } finally {
        setLoading(false);
      }
    },
    [saveAnalysisResult]
  );

  useEffect(() => {
    if (!externalData?.pgn || !externalData.pgn.trim()) return;
    if (handledExternalNonceRef.current === externalData.nonce) return;
    handledExternalNonceRef.current = externalData.nonce;
    const incoming = externalData.pgn;
    const pre = externalData.preEvaluated;
    const timer = window.setTimeout(() => {
      setAuditMode('single');
      setPgnText(incoming);
      if (pre && pre.plies.length > 0) {
        void scorePreEvaluatedPlies(pre, incoming);
      }
    }, 0);
    return () => window.clearTimeout(timer);
  }, [externalData, scorePreEvaluatedPlies]);

  const analyzeViaRestFallback = async () => {
    const resp = await fetch('/api/analyze-pgn', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ pgn: pgnText, time_per_ply: 0.04 }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || 'Analysis failed');
    saveAnalysisResult(data, pgnText);
  };

  const runBatchAuditViaRest = async () => {
    const resp = await fetch('/api/analyze-batch-pgn', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        pgn_batch: pgnText,
        target_player: targetPlayer.trim() || null,
        time_per_ply: 0.03,
        max_games: 8,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || 'Batch audit failed');
    setBatchResult(data);
  };

  const runBatchAudit = async () => {
    if (!pgnText.trim()) {
      setError('Please paste or upload a multi-game .pgn file first.');
      return;
    }
    setLoading(true);
    setProgress(null);
    setError(null);
    setBatchResult(null);
    try {
      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const wsUrl = `${proto}//${window.location.host}/ws/analyze-batch-pgn`;

      await new Promise<void>((resolve, reject) => {
        const ws = new WebSocket(wsUrl);
        let settled = false;

        ws.onopen = () => {
          ws.send(
            JSON.stringify({
              pgn_batch: pgnText,
              target_player: targetPlayer.trim() || null,
              time_per_ply: 0.03,
              max_games: 8,
            })
          );
        };

        ws.onmessage = (evt) => {
          try {
            const msg = JSON.parse(evt.data);
            if (msg.type === 'progress') {
              setProgress({
                ply: msg.game_idx,
                total: msg.total_games,
                san: msg.matchup,
                label: `Auditing game ${msg.game_idx} / ${msg.total_games}: ${msg.matchup}...`,
              });
            } else if (msg.type === 'complete') {
              settled = true;
              setBatchResult(msg.result);
              ws.close();
              resolve();
            } else if (msg.type === 'error') {
              settled = true;
              ws.close();
              reject(new Error(msg.detail || 'Batch audit failed'));
            }
          } catch {
            // ignore parse errors
          }
        };

        ws.onerror = () => {
          if (!settled) {
            settled = true;
            reject(new Error('WS_FALLBACK'));
          }
        };

        ws.onclose = () => {
          if (!settled) {
            settled = true;
            reject(new Error('WS_FALLBACK'));
          }
        };
      });
    } catch (err) {
      if (err instanceof Error && err.message === 'WS_FALLBACK') {
        try {
          await runBatchAuditViaRest();
        } catch (restErr) {
          setError(restErr instanceof Error ? restErr.message : 'Batch audit failed');
        }
      } else {
        setError(err instanceof Error ? err.message : 'Batch audit failed');
      }
    } finally {
      setLoading(false);
      setProgress(null);
    }
  };

  const analyzeGame = async () => {
    if (auditMode === 'batch') {
      await runBatchAudit();
      return;
    }
    if (!pgnText.trim()) {
      setError('Please paste a PGN, import a Lichess URL, or load a sample game first.');
      return;
    }
    setLoading(true);
    setProgress(null);
    setError(null);
    setBatchResult(null);

    try {
      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const wsUrl = `${proto}//${window.location.host}/ws/analyze-pgn`;

      await new Promise<void>((resolve, reject) => {
        const ws = new WebSocket(wsUrl);
        let settled = false;

        ws.onopen = () => {
          ws.send(JSON.stringify({ pgn: pgnText, time_per_ply: 0.04 }));
        };

        ws.onmessage = (evt) => {
          try {
            const msg = JSON.parse(evt.data);
            if (msg.type === 'progress') {
              setProgress({ ply: msg.ply, total: msg.total_plies, san: msg.san });
            } else if (msg.type === 'complete') {
              settled = true;
              saveAnalysisResult(msg.result, pgnText);
              ws.close();
              resolve();
            } else if (msg.type === 'error') {
              settled = true;
              ws.close();
              reject(new Error(msg.detail || 'Analysis failed'));
            }
          } catch {
            // ignore parse errors
          }
        };

        ws.onerror = () => {
          if (!settled) {
            settled = true;
            reject(new Error('WS_FALLBACK'));
          }
        };

        ws.onclose = () => {
          if (!settled) {
            settled = true;
            reject(new Error('WS_FALLBACK'));
          }
        };
      });
    } catch (err) {
      if (err instanceof Error && err.message === 'WS_FALLBACK') {
        try {
          await analyzeViaRestFallback();
        } catch (restErr) {
          setError(restErr instanceof Error ? restErr.message : 'Failed to analyze PGN');
        }
      } else {
        setError(err instanceof Error ? err.message : 'Failed to analyze PGN');
      }
    } finally {
      setLoading(false);
      setProgress(null);
    }
  };

  // Keyboard navigation in replay
  useEffect(() => {
    if (!isActive || !result || result.plies.length === 0) return;
    const handleKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        setSelectedPlyIdx((i) => Math.max(0, i - 1));
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        setSelectedPlyIdx((i) => {
          const next = Math.min(result.plies.length - 1, i + 1);
          if (next !== i) {
            playChessSound(soundForSan(result.plies[next].san), muted);
          }
          return next;
        });
      } else if (e.key === 'Home') {
        e.preventDefault();
        setSelectedPlyIdx(0);
      } else if (e.key === 'End') {
        e.preventDefault();
        setSelectedPlyIdx(result.plies.length - 1);
      }
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [isActive, muted, result]);

  const currentPly = result?.plies[selectedPlyIdx] ?? null;
  const currentFen = currentPly?.fen_after ?? new Chess().fen();

  const arrows: Arrow[] = useMemo(() => {
    if (!currentPly || !currentPly.best_move_uci || currentPly.best_move_uci.length < 4) return [];
    return [
      {
        startSquare: currentPly.best_move_uci.slice(0, 2),
        endSquare: currentPly.best_move_uci.slice(2, 4),
        color: 'rgba(16, 185, 129, 0.85)',
      },
    ];
  }, [currentPly]);

  const squareStyles = useMemo(() => {
    const styles: Record<string, React.CSSProperties> = {};
    if (currentPly && currentPly.uci.length >= 4) {
      styles[currentPly.uci.slice(0, 2)] = { backgroundColor: 'rgba(255, 255, 0, 0.22)' };
      styles[currentPly.uci.slice(2, 4)] = { backgroundColor: 'rgba(255, 255, 0, 0.34)' };
    }
    const checkedKingSq = findCheckedKingSquare(currentFen);
    if (checkedKingSq) {
      styles[checkedKingSq] = {
        ...styles[checkedKingSq],
        backgroundImage:
          'radial-gradient(circle, rgba(239, 68, 68, 0.9) 0%, rgba(239, 68, 68, 0.45) 55%, transparent 75%)',
      };
    }
    return styles;
  }, [currentFen, currentPly]);

  const chartData = useMemo(() => {
    if (!result) return [];
    return result.plies.map((p, idx) => ({
      idx,
      ply: p.ply,
      label: `${p.move_number}${p.color === 'white' ? '.' : '...'} ${p.san}`,
      whiteWinPct: Math.round(p.wdl_after_white[0] + 0.5 * p.wdl_after_white[1]),
      cpl: p.cpl,
      moveTimeSec: p.move_time_seconds ?? 0,
      quality: p.quality,
    }));
  }, [result]);

  const hasClockTimes = useMemo(
    () => Boolean(result?.plies.some((p) => p.move_time_seconds !== null && p.move_time_seconds !== undefined)),
    [result]
  );

  const movePairs = useMemo(() => {
    if (!result) return [];
    const pairs: {
      moveNumber: number;
      white?: PlyAnalysis;
      black?: PlyAnalysis;
      wIdx: number;
      bIdx: number;
    }[] = [];
    for (let i = 0; i < result.plies.length; i += 2) {
      pairs.push({
        moveNumber: Math.floor(i / 2) + 1,
        white: result.plies[i],
        black: result.plies[i + 1],
        wIdx: i,
        bIdx: i + 1,
      });
    }
    return pairs;
  }, [result]);

  const material = useMemo(() => computeMaterialAndCaptures(currentFen), [currentFen]);

  const exportJsonReport = () => {
    if (!result) return;
    const blob = new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `chessguard-report-${result.headers.White || 'game'}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const renderReplayPlayerBar = (side: 'white' | 'black') => (
    <PlayerBar
      side={side}
      name={side === 'white' ? result?.headers.White || 'White' : result?.headers.Black || 'Black'}
      elo={side === 'white' ? result?.headers.WhiteElo : result?.headers.BlackElo}
      captured={side === 'white' ? material.whiteCaptured : material.blackCaptured}
      advantage={
        side === 'white'
          ? Math.max(0, material.whiteAdvantage)
          : Math.max(0, -material.whiteAdvantage)
      }
      maxWidthClass="max-w-[440px]"
    />
  );

  const topSide = orientation === 'white' ? 'black' : 'white';
  const bottomSide = orientation === 'white' ? 'white' : 'black';

  return (
    <div className="space-y-6">
      {/* PGN Input Bar */}
      <div className="rounded-xl bg-[#211f1c] border border-stone-800 p-4 shadow-lg space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-bold text-stone-100">
              Analyze Game PGNs for Engine Assistance
            </h2>
            <p className="text-xs text-stone-400">
              Stockfish evaluates every ply (MultiPV=3 + WDL) and scores players across 7 supervised ML models, K-Means clustering, and Monte Carlo simulation.
            </p>
          </div>
          <div className="flex items-center gap-1 bg-[#161512] p-1 rounded-lg border border-stone-800 text-xs">
            <button
              onClick={() => setAuditMode('single')}
              className={`flex items-center gap-1.5 px-3 py-1 rounded-md cursor-pointer ${
                auditMode === 'single'
                  ? 'bg-emerald-600 text-white font-semibold'
                  : 'text-stone-400 hover:text-stone-200'
              }`}
            >
              <Layers className="w-3.5 h-3.5" /> Single Game
            </button>
            <button
              onClick={() => setAuditMode('batch')}
              className={`flex items-center gap-1.5 px-3 py-1 rounded-md cursor-pointer ${
                auditMode === 'batch'
                  ? 'bg-emerald-600 text-white font-semibold'
                  : 'text-stone-400 hover:text-stone-200'
              }`}
            >
              <Users className="w-3.5 h-3.5" /> Multi-Game Audit
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={() => loadSample('human_game')}
              className="px-3 py-1.5 rounded-lg bg-stone-800 hover:bg-stone-700 text-xs font-medium text-stone-200 cursor-pointer"
            >
              Load Human
            </button>
            <button
              onClick={() => loadSample('cheating_game')}
              className="px-3 py-1.5 rounded-lg bg-red-500/15 hover:bg-red-500/25 border border-red-500/30 text-xs font-medium text-red-300 cursor-pointer"
            >
              Load Full Cheater
            </button>
            <button
              onClick={() => loadSample('selective_cheating_game')}
              className="px-3 py-1.5 rounded-lg bg-amber-500/15 hover:bg-amber-500/25 border border-amber-500/30 text-xs font-medium text-amber-300 cursor-pointer"
            >
              Load Selective Cheater
            </button>
            <label className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-stone-800 hover:bg-stone-700 text-xs font-medium text-stone-200 cursor-pointer">
              <FileUp className="w-3.5 h-3.5" />
              Upload .pgn
              <input type="file" accept=".pgn,.txt" onChange={handleFileUpload} className="hidden" />
            </label>
          </div>

          {auditMode === 'batch' && (
            <input
              type="text"
              value={targetPlayer}
              onChange={(e) => setTargetPlayer(e.target.value)}
              placeholder="Target player name (optional, auto-detects most frequent)"
              className="w-full sm:w-80 bg-[#161512] border border-stone-700 rounded-lg px-3 py-1.5 text-xs text-stone-200 focus:outline-none focus:border-emerald-500"
            />
          )}
        </div>

        {/* Lichess URL / ID Import */}
        <div className="flex flex-wrap gap-2">
          <div className="flex-1 min-w-[220px] flex items-center gap-2 bg-[#161512] border border-stone-700 rounded-lg px-2.5">
            <Link2 className="w-3.5 h-3.5 text-stone-400 shrink-0" />
            <input
              type="text"
              value={lichessUrl}
              onChange={(e) => setLichessUrl(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && lichessUrl.trim() && !fetchingLichess) {
                  e.preventDefault();
                  void fetchLichessGame();
                }
              }}
              placeholder="Import from Lichess URL or 8-char Game ID (e.g. https://lichess.org/abcdef12)"
              aria-label="Lichess URL or Game ID"
              className="w-full py-1.5 bg-transparent text-xs text-stone-200 focus:outline-none"
            />
          </div>
          <button
            onClick={fetchLichessGame}
            disabled={fetchingLichess || !lichessUrl.trim()}
            className="px-3 py-1.5 rounded-lg bg-stone-800 hover:bg-stone-700 disabled:opacity-40 text-xs font-medium text-stone-200 cursor-pointer"
          >
            {fetchingLichess ? 'Fetching...' : 'Fetch Lichess Game'}
          </button>
        </div>

        <textarea
          rows={4}
          value={pgnText}
          onChange={(e) => setPgnText(e.target.value)}
          placeholder='Paste PGN here (e.g. [White "Player1"] [Black "Player2"] 1. e4 e5 2. Nf3 ...)'
          className="w-full rounded-lg bg-[#161512] border border-stone-700 p-3 text-xs font-mono text-stone-200 focus:outline-none focus:border-emerald-500"
        />

        {/* Streaming Progress Bar */}
        {loading && (
          <div className="space-y-1">
            <div className="flex justify-between text-[11px] text-stone-300">
              <span>
                {progress
                  ? progress.label ?? `Evaluating ply ${progress.ply} / ${progress.total} (${progress.san})...`
                  : 'Starting Stockfish analysis...'}
              </span>
              <span>
                {progress && progress.total > 0
                  ? `${Math.round((progress.ply / progress.total) * 100)}%`
                  : ''}
              </span>
            </div>
            <div className="h-2 w-full rounded-full bg-stone-800 overflow-hidden">
              <div
                className="h-full bg-emerald-500 transition-all duration-150"
                style={{
                  width:
                    progress && progress.total > 0
                      ? `${Math.max(4, (progress.ply / progress.total) * 100)}%`
                      : '15%',
                }}
              />
            </div>
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-3">
          {error ? <span className="text-xs text-red-400">{error}</span> : <span />}
          <button
            onClick={analyzeGame}
            disabled={loading}
            className="flex items-center gap-2 px-5 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-sm font-semibold text-white shadow cursor-pointer"
          >
            {loading ? (
              <>
                <Sparkles className="w-4 h-4 animate-spin" />{' '}
                {auditMode === 'batch'
                  ? 'Auditing Multi-Game PGN...'
                  : 'Evaluating Moves & Running 7 ML Models...'}
              </>
            ) : (
              <>
                <Search className="w-4 h-4" />{' '}
                {auditMode === 'batch' ? 'Run Multi-Game Audit' : 'Analyze PGN'}
              </>
            )}
          </button>
        </div>
      </div>

      {/* Recent Analyses Cache Pills */}
      {recentAnalyses.length > 0 && auditMode === 'single' && (
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="text-stone-400">Recent:</span>
          {recentAnalyses.map((item) => (
            <button
              key={item.id}
              onClick={() => {
                setPgnText(item.pgn);
                setResult(item.result);
                setSelectedPlyIdx(0);
              }}
              className="px-2.5 py-1 rounded-lg bg-[#211f1c] hover:bg-stone-800 border border-stone-800 text-stone-300 cursor-pointer"
            >
              {item.label}
            </button>
          ))}
        </div>
      )}

      {/* Multi-Game Batch Audit Results */}
      {batchResult && auditMode === 'batch' && (
        <div className="rounded-xl bg-[#211f1c] border border-stone-800 p-5 space-y-4 shadow-lg">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <span className="text-[11px] uppercase tracking-wider text-stone-400">
                Multi-Game Player Audit ({batchResult.games_analyzed} games)
              </span>
              <h3 className="text-lg font-bold text-stone-100">
                Player: {batchResult.target_player}
              </h3>
            </div>
            <span
              className={`px-3 py-1 rounded-full text-xs font-semibold border ${
                batchResult.summary.mean_xgb_cheat_prob >= 70
                  ? 'bg-red-500/15 text-red-300 border-red-500/40'
                  : batchResult.summary.mean_xgb_cheat_prob >= 45
                    ? 'bg-amber-500/15 text-amber-300 border-amber-500/40'
                    : 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40'
              }`}
            >
              {batchResult.summary.aggregated_verdict} (Mean XGB:{' '}
              {batchResult.summary.mean_xgb_cheat_prob.toFixed(1)}%)
            </span>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 text-center">
            {[
              { label: 'Mean XGBoost Risk', val: `${batchResult.summary.mean_xgb_cheat_prob}%` },
              { label: 'Mean 7-Model Risk', val: `${batchResult.summary.mean_ensemble_cheat_prob}%` },
              { label: 'Mean Accuracy', val: `${batchResult.summary.mean_accuracy_pct}%` },
              { label: 'Mean ACPL', val: `${batchResult.summary.mean_acpl}` },
              {
                label: 'Games Flagged',
                val: `${batchResult.summary.flagged_games} / ${batchResult.games_analyzed}`,
              },
            ].map((item) => (
              <div key={item.label} className="rounded-lg bg-[#181714] border border-stone-800 p-3">
                <div className="text-[10px] text-stone-400">{item.label}</div>
                <div className="text-base font-bold text-stone-100 mt-0.5">{item.val}</div>
              </div>
            ))}
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead className="text-stone-400 border-b border-stone-800">
                <tr>
                  <th className="py-2 pr-3">Game</th>
                  <th className="py-2 px-2">Side</th>
                  <th className="py-2 px-2">Elo</th>
                  <th className="py-2 px-2">Accuracy</th>
                  <th className="py-2 px-2">ACPL</th>
                  <th className="py-2 px-2">Top-1</th>
                  <th className="py-2 px-2">XGBoost Risk</th>
                  <th className="py-2 px-2">MC p-val</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-stone-800/70">
                {batchResult.games.map((g) => (
                  <tr key={g.label} className="hover:bg-stone-800/40">
                    <td className="py-2 pr-3 font-medium text-stone-200">{g.matchup}</td>
                    <td className="py-2 px-2 capitalize">{g.side}</td>
                    <td className="py-2 px-2">{g.elo}</td>
                    <td className="py-2 px-2 text-emerald-300">{g.accuracy_pct}%</td>
                    <td className="py-2 px-2">{g.acpl}</td>
                    <td className="py-2 px-2">{(g.top1_match_rate * 100).toFixed(1)}%</td>
                    <td
                      className={`py-2 px-2 font-semibold ${
                        g.primary_cheat_probability >= 75
                          ? 'text-red-300'
                          : g.primary_cheat_probability >= 45
                            ? 'text-amber-300'
                            : 'text-emerald-300'
                      }`}
                    >
                      {g.primary_cheat_probability.toFixed(1)}%
                    </td>
                    <td className="py-2 px-2 text-stone-400">
                      {g.monte_carlo_p !== null ? g.monte_carlo_p.toFixed(4) : '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Single Game Analysis Results */}
      {result && auditMode === 'single' && (
        <>
          {/* Game Metadata Banner */}
          <div className="rounded-xl bg-[#211f1c] border border-stone-800 px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs">
            <div className="flex flex-wrap items-center gap-3 text-stone-300">
              <span className="font-semibold text-stone-100">
                {result.headers.Event || 'Analyzed Game'}
              </span>
              {result.headers.Opening && (
                <span className="px-2 py-0.5 rounded bg-stone-800 text-stone-300">
                  {result.headers.Opening}
                </span>
              )}
              <span className="text-stone-400">
                Result: <strong className="text-stone-200">{result.headers.Result || '*'}</strong> •{' '}
                {result.total_plies} plies
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {onOpenInReview && pgnText.trim() && (
                <button
                  onClick={() => onOpenInReview(pgnText, result ?? undefined)}
                  className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-sky-600/20 hover:bg-sky-600/30 border border-sky-500/40 text-sky-300 font-medium cursor-pointer"
                >
                  <Award className="w-3.5 h-3.5" /> Open in Game Review
                </button>
              )}
              <button
                onClick={exportJsonReport}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-stone-800 hover:bg-stone-700 text-stone-200 font-medium cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" /> Export JSON Report
              </button>
            </div>
          </div>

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
              <div className="flex items-stretch gap-3 w-full justify-center">
                <EvalBar
                  cpWhite={currentPly?.eval_after_cp_white ?? 0}
                  mateWhite={null}
                  orientation={orientation}
                  wdlWhite={{
                    win: currentPly?.wdl_after_white[0] ?? 34,
                    draw: currentPly?.wdl_after_white[1] ?? 48,
                    loss: currentPly?.wdl_after_white[2] ?? 18,
                  }}
                />
                <div className="flex flex-col items-center gap-2 w-full max-w-[440px]">
                  {renderReplayPlayerBar(topSide)}
                  <div className="w-full aspect-square rounded-lg overflow-hidden border border-stone-700 shadow-2xl">
                    <Chessboard
                      options={{
                        position: currentFen,
                        boardOrientation: orientation,
                        animationDurationInMs: 65,
                        allowDragging: false,
                        arrows,
                        squareStyles,
                        darkSquareStyle: { backgroundColor: '#739552' },
                        lightSquareStyle: { backgroundColor: '#ebecd0' },
                      }}
                    />
                  </div>
                  {renderReplayPlayerBar(bottomSide)}
                </div>
              </div>

              <div className="mt-3 flex flex-wrap items-center justify-center gap-2">
                <button
                  onClick={() => setSelectedPlyIdx(0)}
                  className="p-2 rounded-lg bg-[#262421] hover:bg-stone-700 border border-stone-700 cursor-pointer"
                  aria-label="First move"
                >
                  <ChevronFirst className="w-4 h-4" />
                </button>
                <button
                  onClick={() => setSelectedPlyIdx((i) => Math.max(0, i - 1))}
                  className="p-2 rounded-lg bg-[#262421] hover:bg-stone-700 border border-stone-700 cursor-pointer"
                  aria-label="Previous move"
                >
                  <ChevronLeft className="w-4 h-4" />
                </button>
                <span className="text-xs text-stone-300 px-2">
                  Ply {selectedPlyIdx + 1} / {result.plies.length}
                </span>
                <button
                  onClick={() =>
                    setSelectedPlyIdx((i) => {
                      const next = Math.min(result.plies.length - 1, i + 1);
                      if (next !== i) {
                        playChessSound(soundForSan(result.plies[next].san), muted);
                      }
                      return next;
                    })
                  }
                  className="p-2 rounded-lg bg-[#262421] hover:bg-stone-700 border border-stone-700 cursor-pointer"
                  aria-label="Next move"
                >
                  <ChevronRight className="w-4 h-4" />
                </button>
                <button
                  onClick={() => setSelectedPlyIdx(Math.max(0, result.plies.length - 1))}
                  className="p-2 rounded-lg bg-[#262421] hover:bg-stone-700 border border-stone-700 cursor-pointer"
                  aria-label="Last move"
                >
                  <ChevronLast className="w-4 h-4" />
                </button>
                <button
                  onClick={() => setOrientation((o) => (o === 'white' ? 'black' : 'white'))}
                  className="flex items-center gap-1 px-2.5 py-2 rounded-lg bg-[#262421] hover:bg-stone-700 border border-stone-700 text-xs cursor-pointer"
                  aria-label="Flip board"
                >
                  <FlipVertical className="w-3.5 h-3.5" /> Flip
                </button>
                <button
                  onClick={() => setMuted((m) => !m)}
                  className="p-2 rounded-lg bg-[#262421] hover:bg-stone-700 border border-stone-700 cursor-pointer"
                  aria-label={muted ? 'Unmute sounds' : 'Mute sounds'}
                >
                  {muted ? <VolumeX className="w-3.5 h-3.5" /> : <Volume2 className="w-3.5 h-3.5" />}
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
                        (Engine Best:{' '}
                        <strong className="text-emerald-300">{currentPly.best_move_san}</strong>)
                      </span>
                    </div>
                    <span
                      className={`text-xs px-2.5 py-0.5 rounded-full border font-semibold ${
                        QUALITY_BADGE_STYLES[currentPly.quality]
                      }`}
                    >
                      {currentPly.quality}
                    </span>
                  </div>
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-stone-400">
                    <div className="flex gap-4">
                      <span>
                        CPL: <strong className="text-stone-100">{currentPly.cpl}</strong>
                      </span>
                      <span>
                        Top-1:{' '}
                        <strong
                          className={currentPly.is_top1 ? 'text-emerald-300' : 'text-stone-300'}
                        >
                          {currentPly.is_top1 ? 'Yes' : 'No'}
                        </strong>
                      </span>
                      <span>
                        Gap:{' '}
                        <strong className="text-stone-100">
                          {currentPly.eval_gap_top1_top2} cp
                        </strong>
                      </span>
                      {currentPly.move_time_seconds !== null &&
                        currentPly.move_time_seconds !== undefined && (
                          <span>
                            Time:{' '}
                            <strong className="text-sky-300">
                              {currentPly.move_time_seconds.toFixed(1)}s
                            </strong>
                          </span>
                        )}
                    </div>
                    {onOpenInLiveBoard && (
                      <button
                        onClick={() => onOpenInLiveBoard(currentFen)}
                        className="flex items-center gap-1 px-2.5 py-1 rounded-md bg-emerald-600/20 hover:bg-emerald-600/30 border border-emerald-500/40 text-[11px] font-medium text-emerald-300 cursor-pointer"
                      >
                        <ExternalLink className="w-3 h-3" /> Open in Live Board
                      </button>
                    )}
                  </div>
                </div>
              )}

              {/* Dual-Mode Win% / CPL Timeline */}
              <div className="rounded-xl bg-[#211f1c] border border-stone-800 p-4">
                <div className="flex items-center justify-between mb-2">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-400">
                    {chartMode === 'win'
                      ? 'White Win Probability Timeline (Click to Jump)'
                      : chartMode === 'time'
                        ? 'Per-Move Thinking Time (Seconds)'
                        : 'Per-Move Centipawn Loss (CPL) Timeline'}
                  </h3>
                  <div className="flex gap-1 bg-[#161512] p-0.5 rounded-lg border border-stone-800 text-[11px]">
                    <button
                      onClick={() => setChartMode('win')}
                      className={`px-2 py-0.5 rounded cursor-pointer ${
                        chartMode === 'win'
                          ? 'bg-emerald-600 text-white font-semibold'
                          : 'text-stone-400'
                      }`}
                    >
                      Win %
                    </button>
                    <button
                      onClick={() => setChartMode('cpl')}
                      className={`px-2 py-0.5 rounded cursor-pointer ${
                        chartMode === 'cpl'
                          ? 'bg-amber-600 text-white font-semibold'
                          : 'text-stone-400'
                      }`}
                    >
                      CPL Spikes
                    </button>
                    {hasClockTimes && (
                      <button
                        onClick={() => setChartMode('time')}
                        className={`px-2 py-0.5 rounded cursor-pointer ${
                          chartMode === 'time'
                            ? 'bg-sky-600 text-white font-semibold'
                            : 'text-stone-400'
                        }`}
                      >
                        Time (s)
                      </button>
                    )}
                  </div>
                </div>
                <div className="h-44 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    {chartMode === 'win' ? (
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
                          isAnimationActive={false}
                          dataKey="whiteWinPct"
                          name="White Win %"
                          stroke="#10b981"
                          fill="#10b981"
                          fillOpacity={0.22}
                        />
                      </AreaChart>
                    ) : (
                      <BarChart
                        data={chartData}
                        onClick={(state) => {
                          if (state && typeof state.activeTooltipIndex === 'number') {
                            setSelectedPlyIdx(state.activeTooltipIndex);
                          }
                        }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#2e2b27" />
                        <XAxis dataKey="ply" stroke="#78716c" tick={{ fontSize: 10 }} />
                        <YAxis stroke="#78716c" tick={{ fontSize: 10 }} />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: '#1c1a17',
                            borderColor: '#44403c',
                            fontSize: '12px',
                          }}
                        />
                        <Bar
                          isAnimationActive={false}
                          dataKey={chartMode === 'time' ? 'moveTimeSec' : 'cpl'}
                          name={chartMode === 'time' ? 'Move Time (s)' : 'Centipawn Loss'}
                          fill={chartMode === 'time' ? '#38bdf8' : '#f59e0b'}
                          radius={[2, 2, 0, 0]}
                        />
                      </BarChart>
                    )}
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Two-Column Paired Move Forensics Table */}
              <div className="rounded-xl bg-[#211f1c] border border-stone-800 p-4">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-400 mb-2">
                  Paired Move Forensics
                </h3>
                <div
                  ref={moveListContainerRef}
                  className="max-h-60 overflow-y-auto divide-y divide-stone-800/80 text-xs"
                >
                  {movePairs.map((pair) => (
                    <div key={pair.moveNumber} className="grid grid-cols-12 items-center py-1 gap-1">
                      <span className="col-span-2 text-stone-500 pl-1">{pair.moveNumber}.</span>
                      {pair.white && (
                        <button
                          ref={pair.wIdx === selectedPlyIdx ? activeMoveBtnRef : undefined}
                          onClick={() => setSelectedPlyIdx(pair.wIdx)}
                          className={`col-span-5 flex items-center justify-between px-2 py-1 rounded text-left cursor-pointer ${
                            pair.wIdx === selectedPlyIdx
                              ? 'bg-emerald-500/20 text-stone-100'
                              : 'hover:bg-stone-800/60 text-stone-300'
                          }`}
                        >
                          <span className="font-semibold">{pair.white.san}</span>
                          <span
                            className={`px-1.5 py-0.5 rounded border text-[9px] ${
                              QUALITY_BADGE_STYLES[pair.white.quality]
                            }`}
                          >
                            {pair.white.cpl}cp
                          </span>
                        </button>
                      )}
                      {pair.black && (
                        <button
                          ref={pair.bIdx === selectedPlyIdx ? activeMoveBtnRef : undefined}
                          onClick={() => setSelectedPlyIdx(pair.bIdx)}
                          className={`col-span-5 flex items-center justify-between px-2 py-1 rounded text-left cursor-pointer ${
                            pair.bIdx === selectedPlyIdx
                              ? 'bg-emerald-500/20 text-stone-100'
                              : 'hover:bg-stone-800/60 text-stone-300'
                          }`}
                        >
                          <span className="font-semibold">{pair.black.san}</span>
                          <span
                            className={`px-1.5 py-0.5 rounded border text-[9px] ${
                              QUALITY_BADGE_STYLES[pair.black.quality]
                            }`}
                          >
                            {pair.black.cpl}cp
                          </span>
                        </button>
                      )}
                    </div>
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
