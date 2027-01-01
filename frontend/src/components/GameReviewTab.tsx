import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Chess } from 'chess.js';
import type { Square } from 'chess.js';
import { Chessboard } from 'react-chessboard';
import type { Arrow } from 'react-chessboard';
import {
  Award,
  BookOpen,
  CheckCircle2,
  ChevronFirst,
  ChevronLast,
  ChevronLeft,
  ChevronRight,
  Compass,
  Download,
  ExternalLink,
  FileUp,
  FlipVertical,
  Gauge,
  GraduationCap,
  Link2,
  Pause,
  Play,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  Target,
  Volume2,
  VolumeX,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { EvalBar } from './EvalBar';
import { PlayerBar } from './PlayerBar';
import { ReviewTagIcon } from './ReviewTagIcon';
import type {
  GameReviewResponse,
  PlyAnalysis,
  ReviewTag,
  SideReviewSummary,
} from '../types';
import {
  BOARD_THEMES,
  computeMaterialAndCaptures,
  findCheckedKingSquare,
  formatEvalLabel,
  getLegalMoveSquareStyles,
  playChessSound,
  preloadChessSounds,
  REVIEW_ICON_COLORS,
  scrollChildInsideContainer,
  soundForSan,
} from '../utils/chessHelpers';
import type { BoardThemeKey } from '../utils/chessHelpers';

const CLASSIC_PGNS: Record<'opera' | 'kasparov', { label: string; pgn: string }> = {
  opera: {
    label: "Morphy's Opera Game (1858)",
    pgn: `[Event "Paris Opera"]
[Site "Paris FRA"]
[Date "1858.11.02"]
[White "Morphy, Paul"]
[Black "Duke Karl / Count Isouard"]
[WhiteElo "2550"]
[BlackElo "1750"]
[Result "1-0"]

1. e4 e5 2. Nf3 d6 3. d4 Bg4 4. dxe5 Bxf3 5. Qxf3 dxe5 6. Bc4 Nf6
7. Qb3 Qe7 8. Nc3 c6 9. Bg5 b5 10. Nxb5 cxb5 11. Bxb5+ Nbd7 12. O-O-O Rd8
13. Rxd7 Rxd7 14. Rd1 Qe6 15. Bxd7+ Nxd7 16. Qb8+ Nxb8 17. Rd8# 1-0`,
  },
  kasparov: {
    label: "Kasparov's Immortal vs Topalov (1999)",
    pgn: `[Event "Hoogovens"]
[Site "Wijk aan Zee NED"]
[Date "1999.01.20"]
[White "Kasparov, Garry"]
[Black "Topalov, Veselin"]
[WhiteElo "2812"]
[BlackElo "2700"]
[Result "1-0"]

1. e4 d6 2. d4 Nf6 3. Nc3 g6 4. Be3 Bg7 5. Qd2 c6 6. f3 b5
7. Nge2 Nbd7 8. Bh6 Bxh6 9. Qxh6 Bb7 10. a3 e5 11. O-O-O Qe7
12. Kb1 a6 13. Nc1 O-O-O 14. Nb3 exd4 15. Rxd4 c5 16. Rd1 Nb6
17. g3 Kb8 18. Na5 Ba8 19. Bh3 d5 20. Qf4+ Ka7 21. Rhe1 d4
22. Nd5 Nbxd5 23. exd5 Qd6 24. Rxd4 cxd4 25. Re7+ Kb6
26. Qxd4+ Kxa5 27. b4+ Ka4 28. Qc3 Qxd5 29. Ra7 Bb7 30. Rxb7 Qc4
31. Qxf6 Kxa3 32. Qxa6+ Kxb4 33. c3+ Kxc3 34. Qa1+ Kd2 35. Qb2+ Kd1
36. Bf1 Rd2 37. Rd7 Rxd7 38. Bxc4 bxc4 39. Qxh8 Rd3 40. Qa8 c3
41. Qa4+ Ke1 42. f4 f5 43. Kc1 Rd2 44. Qa7 1-0`,
  },
};

const DISPLAY_TAGS: ReviewTag[] = [
  'Brilliant',
  'Great',
  'Best',
  'Excellent',
  'Good',
  'Book',
  'Inaccuracy',
  'Mistake',
  'Miss',
  'Blunder',
];

const RETRYABLE_TAGS = new Set<ReviewTag>(['Inaccuracy', 'Mistake', 'Miss', 'Blunder']);

const SPEED_OPTIONS = [
  { label: 'Fast (30ms/ply)', value: 0.03 },
  { label: 'Balanced (60ms/ply)', value: 0.06 },
  { label: 'Deep (110ms/ply)', value: 0.11 },
];

const ChessComComparisonCard: React.FC<{
  whiteName: string;
  blackName: string;
  whiteElo?: string;
  blackElo?: string;
  white: SideReviewSummary;
  black: SideReviewSummary;
  activeTagFilter: ReviewTag | null;
  onToggleTagFilter: (tag: ReviewTag) => void;
}> = React.memo(({
  whiteName,
  blackName,
  whiteElo,
  blackElo,
  white,
  black,
  activeTagFilter,
  onToggleTagFilter,
}) => {
  return (
    <div className="rounded-xl bg-[#211f1c] border border-stone-800 p-4 sm:p-5 shadow-lg space-y-4">
      {/* Top Accuracy & Game Rating Header (White vs Black) */}
      <div className="grid grid-cols-11 items-center gap-2 text-center">
        <div className="col-span-4 space-y-1.5">
          <div className="text-xs font-bold text-stone-100 truncate">
            {whiteName} {whiteElo ? <span className="text-stone-400">({whiteElo})</span> : null}
          </div>
          <div className="inline-flex items-center justify-center px-3.5 py-1.5 rounded-lg bg-stone-100 text-stone-900 font-extrabold text-lg shadow">
            {white.accuracy_pct.toFixed(1)}%
          </div>
          <div className="text-[11px] text-amber-300 font-semibold">
            Game Rating: {white.estimated_rating}
          </div>
        </div>

        <div className="col-span-3 flex flex-col items-center justify-center text-[11px] text-stone-400 font-semibold uppercase tracking-wider">
          <span>Accuracy</span>
          <span className="text-[10px] text-stone-500 mt-1">White vs Black</span>
        </div>

        <div className="col-span-4 space-y-1.5">
          <div className="text-xs font-bold text-stone-100 truncate">
            {blackName} {blackElo ? <span className="text-stone-400">({blackElo})</span> : null}
          </div>
          <div className="inline-flex items-center justify-center px-3.5 py-1.5 rounded-lg bg-stone-900 border border-stone-700 text-stone-100 font-extrabold text-lg shadow">
            {black.accuracy_pct.toFixed(1)}%
          </div>
          <div className="text-[11px] text-amber-300 font-semibold">
            Game Rating: {black.estimated_rating}
          </div>
        </div>
      </div>

      {/* Unified Chess.com Classification Breakdown Matrix */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-x-6 gap-y-1 pt-2 border-t border-stone-800">
        {DISPLAY_TAGS.map((tag) => {
          const wCount = white.counts[tag] ?? 0;
          const bCount = black.counts[tag] ?? 0;
          const total = wCount + bCount;
          const isSelected = activeTagFilter === tag;
          const color = REVIEW_ICON_COLORS[tag].bg;

          return (
            <button
              key={tag}
              onClick={() => total > 0 && onToggleTagFilter(tag)}
              disabled={total === 0}
              className={`grid grid-cols-12 items-center px-2.5 py-1.5 rounded-lg text-xs transition ${
                total === 0
                  ? 'opacity-45 cursor-default'
                  : isSelected
                    ? 'bg-stone-800 ring-1 ring-white/40 cursor-pointer'
                    : 'hover:bg-stone-800/60 cursor-pointer'
              }`}
            >
              <span
                className="col-span-3 font-bold text-center"
                style={{ color: wCount > 0 ? color : '#78716c' }}
              >
                {wCount}
              </span>
              <span className="col-span-6 flex items-center justify-center gap-2 font-medium text-stone-200">
                <ReviewTagIcon tag={tag} size={18} />
                <span>{tag}</span>
              </span>
              <span
                className="col-span-3 font-bold text-center"
                style={{ color: bCount > 0 ? color : '#78716c' }}
              >
                {bCount}
              </span>
            </button>
          );
        })}
      </div>

      {/* Opening / Middlegame / Endgame Phase Comparison */}
      <div className="grid grid-cols-3 gap-2 pt-2 border-t border-stone-800 text-center text-[11px]">
        {(
          [
            ['Opening', white.phases.opening, black.phases.opening],
            ['Middlegame', white.phases.middlegame, black.phases.middlegame],
            ['Endgame', white.phases.endgame, black.phases.endgame],
          ] as const
        ).map(([phaseName, wVal, bVal]) => (
          <div key={phaseName} className="rounded-lg bg-[#181714] border border-stone-800 px-2.5 py-2">
            <div className="text-[10px] uppercase tracking-wider text-stone-400 mb-1">
              {phaseName}
            </div>
            <div className="flex items-center justify-center gap-2 font-bold">
              <span className="text-stone-100">
                {wVal !== null && wVal !== undefined ? `${wVal.toFixed(0)}%` : '—'}
              </span>
              <span className="text-stone-600">•</span>
              <span className="text-stone-300">
                {bVal !== null && bVal !== undefined ? `${bVal.toFixed(0)}%` : '—'}
              </span>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
});

interface ChartPoint {
  idx: number;
  ply: number;
  label: string;
  advantage: number;
  whiteWinPct: number;
}

const CHART_TOOLTIP_STYLE: React.CSSProperties = {
  backgroundColor: '#1c1a17',
  borderColor: '#44403c',
  fontSize: '12px',
};

const CHART_AXIS_TICK = { fontSize: 10 } as const;

const ReviewEvalChart = React.memo(function ReviewEvalChart({
  chartData,
  chartMetric,
  currentPlyNumber,
  onChangeMetric,
  onSelectPly,
}: {
  chartData: ChartPoint[];
  chartMetric: 'advantage' | 'win';
  currentPlyNumber: number | null;
  onChangeMetric: (metric: 'advantage' | 'win') => void;
  onSelectPly: (idx: number) => void;
}) {
  return (
    <div className="rounded-xl bg-[#211f1c] border border-stone-800 p-4">
      <div className="flex items-center justify-between mb-2">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-400">
          {chartMetric === 'advantage'
            ? 'Evaluation Advantage Graph (Click to Jump)'
            : 'White Win Probability Timeline'}
        </h3>
        <div className="flex gap-1 bg-[#161512] p-0.5 rounded-lg border border-stone-800 text-[11px]">
          <button
            onClick={() => onChangeMetric('advantage')}
            className={`px-2 py-0.5 rounded cursor-pointer ${
              chartMetric === 'advantage'
                ? 'bg-stone-200 text-stone-900 font-semibold'
                : 'text-stone-400'
            }`}
          >
            Eval (±10)
          </button>
          <button
            onClick={() => onChangeMetric('win')}
            className={`px-2 py-0.5 rounded cursor-pointer ${
              chartMetric === 'win'
                ? 'bg-emerald-600 text-white font-semibold'
                : 'text-stone-400'
            }`}
          >
            Win %
          </button>
        </div>
      </div>
      <div className="h-44 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart
            data={chartData}
            onClick={(state) => {
              if (state && typeof state.activeTooltipIndex === 'number') {
                onSelectPly(state.activeTooltipIndex);
              }
            }}
          >
            <CartesianGrid strokeDasharray="3 3" stroke="#2e2b27" />
            <XAxis dataKey="ply" stroke="#78716c" tick={CHART_AXIS_TICK} />
            <YAxis
              domain={chartMetric === 'advantage' ? [-10, 10] : [0, 100]}
              stroke="#78716c"
              tick={CHART_AXIS_TICK}
            />
            <Tooltip contentStyle={CHART_TOOLTIP_STYLE} />
            {chartMetric === 'advantage' ? (
              <ReferenceLine y={0} stroke="#57534e" />
            ) : (
              <ReferenceLine y={50} stroke="#57534e" />
            )}
            {currentPlyNumber !== null && (
              <ReferenceLine x={currentPlyNumber} stroke="#81b64c" strokeDasharray="2 2" />
            )}
            <Area
              type="monotone"
              isAnimationActive={false}
              dataKey={chartMetric === 'advantage' ? 'advantage' : 'whiteWinPct'}
              name={chartMetric === 'advantage' ? 'Eval (White +)' : 'White Win %'}
              stroke={chartMetric === 'advantage' ? '#e7e5e4' : '#10b981'}
              fill={chartMetric === 'advantage' ? '#f5f5f4' : '#10b981'}
              fillOpacity={chartMetric === 'advantage' ? 0.35 : 0.22}
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
});

interface MovePairRowData {
  moveNumber: number;
  white?: PlyAnalysis;
  black?: PlyAnalysis;
  wIdx: number;
  bIdx: number;
}

const MovePairRow = React.memo(function MovePairRow({
  pair,
  wTag,
  bTag,
  wSelected,
  bSelected,
  wMatches,
  bMatches,
  activeMoveBtnRef,
  onSelectPly,
}: {
  pair: MovePairRowData;
  wTag?: ReviewTag;
  bTag?: ReviewTag;
  wSelected: boolean;
  bSelected: boolean;
  wMatches: boolean;
  bMatches: boolean;
  activeMoveBtnRef: React.MutableRefObject<HTMLButtonElement | null>;
  onSelectPly: (idx: number) => void;
}) {
  return (
    <div className="grid grid-cols-12 items-center py-1 gap-1">
      <span className="col-span-2 text-stone-500 pl-1">{pair.moveNumber}.</span>
      {pair.white && (
        <button
          ref={wSelected ? activeMoveBtnRef : undefined}
          onClick={() => onSelectPly(pair.wIdx)}
          className={`col-span-5 flex items-center justify-between px-2 py-1 rounded text-left cursor-pointer ${
            wSelected
              ? 'bg-emerald-500/25 text-stone-100 ring-1 ring-emerald-500/40'
              : wMatches
                ? 'hover:bg-stone-800/60 text-stone-200'
                : 'opacity-35 hover:opacity-70 text-stone-400'
          }`}
        >
          <span className="font-semibold">{pair.white.san}</span>
          {wTag && <ReviewTagIcon tag={wTag} size={16} />}
        </button>
      )}
      {pair.black && (
        <button
          ref={bSelected ? activeMoveBtnRef : undefined}
          onClick={() => onSelectPly(pair.bIdx)}
          className={`col-span-5 flex items-center justify-between px-2 py-1 rounded text-left cursor-pointer ${
            bSelected
              ? 'bg-emerald-500/25 text-stone-100 ring-1 ring-emerald-500/40'
              : bMatches
                ? 'hover:bg-stone-800/60 text-stone-200'
                : 'opacity-35 hover:opacity-70 text-stone-400'
          }`}
        >
          <span className="font-semibold">{pair.black.san}</span>
          {bTag && <ReviewTagIcon tag={bTag} size={16} />}
        </button>
      )}
    </div>
  );
});

const AnnotatedMoveList = React.memo(function AnnotatedMoveList({
  movePairs,
  tagByPly,
  selectedPlyIdx,
  tagFilter,
  listContainerRef,
  activeMoveBtnRef,
  onClearTagFilter,
  onSelectPly,
}: {
  movePairs: MovePairRowData[];
  tagByPly: Map<number, { tag: ReviewTag; coach_comment: string }>;
  selectedPlyIdx: number;
  tagFilter: ReviewTag | null;
  listContainerRef: React.MutableRefObject<HTMLDivElement | null>;
  activeMoveBtnRef: React.MutableRefObject<HTMLButtonElement | null>;
  onClearTagFilter: () => void;
  onSelectPly: (idx: number) => void;
}) {
  return (
    <div className="rounded-xl bg-[#211f1c] border border-stone-800 p-4">
      <div className="flex items-center justify-between mb-2">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-400">
          Annotated Move List
        </h3>
        {tagFilter && (
          <button
            onClick={onClearTagFilter}
            className="text-[11px] text-amber-300 hover:text-amber-200 cursor-pointer"
          >
            Clear filter ({tagFilter}) ×
          </button>
        )}
      </div>
      <div
        ref={listContainerRef}
        className="max-h-64 overflow-y-auto divide-y divide-stone-800/80 text-xs"
      >
        {movePairs.map((pair) => {
          const wTag = pair.white ? tagByPly.get(pair.white.ply)?.tag : undefined;
          const bTag = pair.black ? tagByPly.get(pair.black.ply)?.tag : undefined;
          return (
            <MovePairRow
              key={pair.moveNumber}
              pair={pair}
              wTag={wTag}
              bTag={bTag}
              wSelected={pair.wIdx === selectedPlyIdx}
              bSelected={pair.bIdx === selectedPlyIdx}
              wMatches={!tagFilter || wTag === tagFilter}
              bMatches={!tagFilter || bTag === tagFilter}
              activeMoveBtnRef={activeMoveBtnRef}
              onSelectPly={onSelectPly}
            />
          );
        })}
      </div>
    </div>
  );
});

interface GameReviewTabProps {
  isActive?: boolean;
  externalPgn?: {
    pgn: string;
    autoRun?: boolean;
    preEvaluated?: GameReviewResponse;
    nonce: number;
  } | null;
  onSendToDetector?: (pgn: string, preEvaluated?: GameReviewResponse) => void;
  onOpenInLiveBoard?: (fen: string) => void;
}

export const GameReviewTab: React.FC<GameReviewTabProps> = ({
  isActive = true,
  externalPgn,
  onSendToDetector,
  onOpenInLiveBoard,
}) => {
  const [pgnText, setPgnText] = useState<string>(CLASSIC_PGNS.opera.pgn);
  const [lichessUrl, setLichessUrl] = useState<string>('');
  const [fetchingLichess, setFetchingLichess] = useState<boolean>(false);
  const [timePerPly, setTimePerPly] = useState<number>(0.06);
  const [loading, setLoading] = useState<boolean>(false);
  const [progress, setProgress] = useState<{ ply: number; total: number; san: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [reviewData, setReviewData] = useState<GameReviewResponse | null>(null);
  const [reviewedSourcePgn, setReviewedSourcePgn] = useState<string>('');

  const [selectedPlyIdx, setSelectedPlyIdx] = useState<number>(0);
  const [orientation, setOrientation] = useState<'white' | 'black'>('white');
  const [boardTheme, setBoardTheme] = useState<BoardThemeKey>('green');
  const [muted, setMuted] = useState<boolean>(false);
  const [autoPlay, setAutoPlay] = useState<boolean>(false);
  const [tagFilter, setTagFilter] = useState<ReviewTag | null>(null);
  const [chartMetric, setChartMetric] = useState<'advantage' | 'win'>('advantage');

  const [showBestPreview, setShowBestPreview] = useState<boolean>(false);
  const [pvStep, setPvStep] = useState<number>(1);

  const [retryMode, setRetryMode] = useState<boolean>(false);
  const [retryStatus, setRetryStatus] = useState<{
    kind: 'prompt' | 'wrong' | 'solved';
    message: string;
  } | null>(null);
  const [retryBoardFen, setRetryBoardFen] = useState<string | null>(null);
  const [retrySelectedSq, setRetrySelectedSq] = useState<string | null>(null);
  const handledExternalNonceRef = useRef<number | null>(null);
  const moveListContainerRef = useRef<HTMLDivElement | null>(null);
  const activeMoveBtnRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (!isActive) return;
    scrollChildInsideContainer(moveListContainerRef.current, activeMoveBtnRef.current);
  }, [isActive, selectedPlyIdx]);

  const runReview = useCallback(
    async (sourcePgn: string) => {
      if (!sourcePgn.trim()) {
        setError('Please paste a PGN, upload a file, or pick a classic game first.');
        return;
      }
      void preloadChessSounds();
      setLoading(true);
      setProgress(null);
      setError(null);
      setAutoPlay(false);
      setRetryMode(false);
      setShowBestPreview(false);
      setTagFilter(null);

      try {
        const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const wsUrl = `${proto}//${window.location.host}/ws/review-game`;

        await new Promise<void>((resolve, reject) => {
          const ws = new WebSocket(wsUrl);
          let settled = false;

          ws.onopen = () => {
            ws.send(JSON.stringify({ pgn: sourcePgn, time_per_ply: timePerPly }));
          };

          ws.onmessage = (evt) => {
            try {
              const msg = JSON.parse(evt.data);
              if (msg.type === 'progress') {
                setProgress({ ply: msg.ply, total: msg.total_plies, san: msg.san });
              } else if (msg.type === 'complete') {
                settled = true;
                setReviewData(msg.result);
                setReviewedSourcePgn(sourcePgn);
                setSelectedPlyIdx(0);
                ws.close();
                resolve();
              } else if (msg.type === 'error') {
                settled = true;
                ws.close();
                reject(new Error(msg.detail || 'Review failed'));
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
            const resp = await fetch('/api/review-game', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ pgn: sourcePgn, time_per_ply: timePerPly }),
            });
            const data = await resp.json();
            if (!resp.ok) throw new Error(data.detail || 'Review failed');
            setReviewData(data);
            setReviewedSourcePgn(sourcePgn);
            setSelectedPlyIdx(0);
          } catch (restErr) {
            setError(restErr instanceof Error ? restErr.message : 'Game review failed');
          }
        } else {
          setError(err instanceof Error ? err.message : 'Game review failed');
        }
      } finally {
        setLoading(false);
        setProgress(null);
      }
    },
    [timePerPly]
  );

  useEffect(() => {
    if (!externalPgn?.pgn || !externalPgn.pgn.trim()) return;
    if (handledExternalNonceRef.current === externalPgn.nonce) return;
    handledExternalNonceRef.current = externalPgn.nonce;
    const incoming = externalPgn.pgn;
    const preEvaluated = externalPgn.preEvaluated;
    const shouldAutoRun = Boolean(externalPgn.autoRun);
    const timer = window.setTimeout(() => {
      setPgnText(incoming);
      if (preEvaluated) {
        setReviewData(preEvaluated);
        setReviewedSourcePgn(incoming);
        setSelectedPlyIdx(0);
        setError(null);
        setAutoPlay(false);
        setRetryMode(false);
        setRetrySelectedSq(null);
        setShowBestPreview(false);
        setTagFilter(null);
      } else if (shouldAutoRun) {
        void runReview(incoming);
      }
    }, 0);
    return () => window.clearTimeout(timer);
  }, [externalPgn, runReview]);

  const loadSampleHuman = async () => {
    setError(null);
    try {
      const resp = await fetch('/api/sample-pgns');
      const data = await resp.json();
      if (data.human_game) {
        setPgnText(data.human_game);
      } else {
        setError('Sample human game unavailable.');
      }
    } catch {
      setError('Failed to fetch sample game.');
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

  const selectPly = useCallback(
    (idx: number, playAudio = true) => {
      if (!reviewData || reviewData.plies.length === 0) return;
      const clamped = Math.max(0, Math.min(reviewData.plies.length - 1, idx));
      setSelectedPlyIdx(clamped);
      setShowBestPreview(false);
      setPvStep(1);
      setRetryMode(false);
      setRetryStatus(null);
      setRetryBoardFen(null);
      setRetrySelectedSq(null);
      if (playAudio) {
        playChessSound(soundForSan(reviewData.plies[clamped].san), muted);
      }
    },
    [muted, reviewData]
  );

  useEffect(() => {
    if (!isActive && autoPlay) {
      const timer = window.setTimeout(() => setAutoPlay(false), 0);
      return () => window.clearTimeout(timer);
    }
  }, [autoPlay, isActive]);

  useEffect(() => {
    if (!isActive || !autoPlay || !reviewData || reviewData.plies.length === 0) return;
    const isLast = selectedPlyIdx >= reviewData.plies.length - 1;
    const timer = window.setTimeout(
      () => {
        if (isLast) {
          setAutoPlay(false);
        } else {
          selectPly(selectedPlyIdx + 1, true);
        }
      },
      isLast ? 0 : 950
    );
    return () => window.clearTimeout(timer);
  }, [autoPlay, isActive, reviewData, selectPly, selectedPlyIdx]);

  useEffect(() => {
    if (!isActive || !reviewData || reviewData.plies.length === 0) return;
    const handleKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        setAutoPlay(false);
        selectPly(selectedPlyIdx - 1, false);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        setAutoPlay(false);
        selectPly(selectedPlyIdx + 1, true);
      } else if (e.key === 'Home') {
        e.preventDefault();
        setAutoPlay(false);
        selectPly(0, false);
      } else if (e.key === 'End') {
        e.preventDefault();
        setAutoPlay(false);
        selectPly(reviewData.plies.length - 1, false);
      } else if (e.key === ' ' && tag !== 'BUTTON') {
        e.preventDefault();
        setAutoPlay((p) => !p);
      }
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [isActive, reviewData, selectPly, selectedPlyIdx]);

  const currentPly = reviewData?.plies[selectedPlyIdx] ?? null;

  const tagByPly = useMemo(() => {
    const map = new Map<number, { tag: ReviewTag; coach_comment: string }>();
    for (const item of reviewData?.game_review.ply_reviews ?? []) {
      map.set(item.ply, { tag: item.tag, coach_comment: item.coach_comment });
    }
    return map;
  }, [reviewData]);

  const currentReviewMeta = currentPly ? tagByPly.get(currentPly.ply) : undefined;
  const bestPvList = useMemo(() => currentPly?.top_lines?.[0]?.pv_san ?? [], [currentPly]);

  const { displayedFen, pvLastMove } = useMemo(() => {
    if (!currentPly) {
      return { displayedFen: new Chess().fen(), pvLastMove: null as { from: string; to: string } | null };
    }
    if (retryMode && retryBoardFen) {
      return { displayedFen: retryBoardFen, pvLastMove: null };
    }
    if (showBestPreview && bestPvList.length > 0) {
      const b = new Chess(currentPly.fen_before);
      let lastMv: { from: string; to: string } | null = null;
      const steps = Math.min(pvStep, bestPvList.length);
      for (let i = 0; i < steps; i++) {
        try {
          const mv = b.move(bestPvList[i]);
          if (mv) lastMv = { from: mv.from, to: mv.to };
        } catch {
          break;
        }
      }
      return { displayedFen: b.fen(), pvLastMove: lastMv };
    }
    return {
      displayedFen: currentPly.fen_after,
      pvLastMove:
        currentPly.uci.length >= 4
          ? { from: currentPly.uci.slice(0, 2), to: currentPly.uci.slice(2, 4) }
          : null,
    };
  }, [bestPvList, currentPly, pvStep, retryBoardFen, retryMode, showBestPreview]);

  // Compute on-board Chess.com corner badge position for the destination square
  const cornerBadgePos = useMemo(() => {
    if (!currentPly || !currentReviewMeta || retryMode || showBestPreview) return null;
    if (currentPly.uci.length < 4) return null;
    const dest = currentPly.uci.slice(2, 4);
    const files = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'];
    const fIdx = files.indexOf(dest[0]);
    const rIdx = Number(dest[1]) - 1;
    if (fIdx < 0 || rIdx < 0 || rIdx > 7) return null;

    const col = orientation === 'black' ? 7 - fIdx : fIdx;
    const row = orientation === 'black' ? rIdx : 7 - rIdx;
    const rightEdge = col === 7;
    const topEdge = row === 0;
    return {
      leftPct: (col + 1) * 12.5,
      topPct: row * 12.5,
      transform: `translate(${rightEdge ? '-96%' : '-72%'}, ${topEdge ? '8%' : '-18%'})`,
      tag: currentReviewMeta.tag,
    };
  }, [currentPly, currentReviewMeta, orientation, retryMode, showBestPreview]);

  const startRetryMove = () => {
    if (!currentPly) return;
    setAutoPlay(false);
    setShowBestPreview(false);
    setRetryMode(true);
    setRetrySelectedSq(null);
    setRetryBoardFen(currentPly.fen_before);
    setRetryStatus({
      kind: 'prompt',
      message: `Find ${currentPly.color === 'white' ? 'White' : 'Black'}'s best move instead of ${currentPly.san}!`,
    });
  };

  const handleRetryDrop = useCallback(
    (sourceSquare: string, targetSquare: string): boolean => {
      if (!retryMode || !currentPly) return false;
      const b = new Chess(currentPly.fen_before);
      let moved = null;
      try {
        moved = b.move({
          from: sourceSquare as Square,
          to: targetSquare as Square,
          promotion: currentPly.best_move_uci[4] || 'q',
        });
      } catch {
        return false;
      }
      if (!moved) return false;

      setRetrySelectedSq(null);
      const uci = `${moved.from}${moved.to}${moved.promotion ?? ''}`;
      const isBest =
        uci === currentPly.best_move_uci || moved.san === currentPly.best_move_san;

      if (isBest) {
        setRetryBoardFen(b.fen());
        playChessSound(soundForSan(moved.san), muted);
        setRetryStatus({
          kind: 'solved',
          message: `Spot on! ${moved.san} is the engine's top move.`,
        });
      } else {
        playChessSound(soundForSan(moved.san), muted);
        setRetryStatus({
          kind: 'wrong',
          message: `${moved.san} is legal, but Stockfish prefers another move (${currentPly.best_move_san[0]}...). Try again!`,
        });
        setRetryBoardFen(currentPly.fen_before);
      }
      return true;
    },
    [currentPly, muted, retryMode]
  );

  const handleRetrySquareClick = useCallback(
    ({ square }: { square: string }) => {
      if (!retryMode || !currentPly) return;
      if (retrySelectedSq && retrySelectedSq !== square) {
        if (handleRetryDrop(retrySelectedSq, square)) return;
      }
      const board = new Chess(displayedFen);
      const piece = board.get(square as Square);
      if (piece && piece.color === board.turn()) {
        setRetrySelectedSq((prev) => (prev === square ? null : square));
      } else {
        setRetrySelectedSq(null);
      }
    },
    [currentPly, displayedFen, handleRetryDrop, retryMode, retrySelectedSq]
  );

  const arrows: Arrow[] = useMemo(() => {
    if (!currentPly || retryMode || showBestPreview) return [];
    if (!currentPly.best_move_uci || currentPly.best_move_uci.length < 4) return [];
    return [
      {
        startSquare: currentPly.best_move_uci.slice(0, 2),
        endSquare: currentPly.best_move_uci.slice(2, 4),
        color: currentPly.is_top1 ? 'rgba(129, 182, 76, 0.85)' : 'rgba(92, 139, 176, 0.88)',
      },
    ];
  }, [currentPly, retryMode, showBestPreview]);

  const squareStyles = useMemo(() => {
    let styles: Record<string, React.CSSProperties> = {};
    if (pvLastMove) {
      styles[pvLastMove.from] = { backgroundColor: 'rgba(255, 255, 0, 0.22)' };
      styles[pvLastMove.to] = {
        backgroundColor:
          !retryMode && !showBestPreview && currentReviewMeta
            ? REVIEW_ICON_COLORS[currentReviewMeta.tag].squareTint
            : 'rgba(255, 255, 0, 0.36)',
      };
    }
    if (retryMode && retrySelectedSq) {
      styles = { ...styles, ...getLegalMoveSquareStyles(displayedFen, retrySelectedSq) };
    }
    const checkedKingSq = findCheckedKingSquare(displayedFen);
    if (checkedKingSq) {
      styles[checkedKingSq] = {
        ...styles[checkedKingSq],
        backgroundImage:
          'radial-gradient(circle, rgba(239, 68, 68, 0.9) 0%, rgba(239, 68, 68, 0.45) 55%, transparent 75%)',
      };
    }
    return styles;
  }, [currentReviewMeta, displayedFen, pvLastMove, retryMode, retrySelectedSq, showBestPreview]);

  const material = useMemo(() => computeMaterialAndCaptures(displayedFen), [displayedFen]);

  const chartData = useMemo(() => {
    if (!reviewData) return [];
    return reviewData.plies.map((p, idx) => {
      const clampedPawns = Math.max(-10, Math.min(10, p.eval_after_cp_white / 100));
      const tag = tagByPly.get(p.ply)?.tag ?? p.quality;
      return {
        idx,
        ply: p.ply,
        label: `${p.move_number}${p.color === 'white' ? '.' : '...'} ${p.san} (${tag})`,
        advantage: Number(clampedPawns.toFixed(2)),
        whiteWinPct: Math.round(p.wdl_after_white[0] + 0.5 * p.wdl_after_white[1]),
      };
    });
  }, [reviewData, tagByPly]);

  const movePairs = useMemo(() => {
    if (!reviewData) return [];
    const pairs: {
      moveNumber: number;
      white?: PlyAnalysis;
      black?: PlyAnalysis;
      wIdx: number;
      bIdx: number;
    }[] = [];
    for (let i = 0; i < reviewData.plies.length; i += 2) {
      pairs.push({
        moveNumber: Math.floor(i / 2) + 1,
        white: reviewData.plies[i],
        black: reviewData.plies[i + 1],
        wIdx: i,
        bIdx: i + 1,
      });
    }
    return pairs;
  }, [reviewData]);

  const nextMistakeOrKeyMoment = () => {
    if (!reviewData) return;
    const moments = reviewData.game_review.key_moments;
    const nextMoment = moments.find((m) => m.ply_idx > selectedPlyIdx);
    if (nextMoment) {
      selectPly(nextMoment.ply_idx, true);
    } else if (moments.length > 0) {
      selectPly(moments[0].ply_idx, true);
    }
  };

  const exportAnnotatedPgn = () => {
    if (!reviewData) return;
    const headerLines = Object.entries(reviewData.headers).map(([k, v]) => `[${k} "${v}"]`);
    const bodyTokens: string[] = [];
    for (const p of reviewData.plies) {
      const meta = tagByPly.get(p.ply);
      const evalStr = formatEvalLabel(p.eval_after_cp_white, null);
      if (p.color === 'white') {
        bodyTokens.push(`${p.move_number}.`);
      }
      bodyTokens.push(
        `${p.san} { [%eval ${evalStr}] ${meta?.tag ?? p.quality}: ${meta?.coach_comment ?? ''} }`
      );
    }
    bodyTokens.push(reviewData.headers.Result || '*');
    const full = `${headerLines.join('\n')}\n\n${bodyTokens.join(' ')}\n`;
    const blob = new Blob([full], { type: 'application/x-chess-pgn' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `reviewed-${reviewData.headers.White || 'white'}-vs-${reviewData.headers.Black || 'black'}.pgn`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const renderPlayerBar = (side: 'white' | 'black') => (
    <PlayerBar
      side={side}
      name={side === 'white' ? reviewData?.headers.White || 'White' : reviewData?.headers.Black || 'Black'}
      elo={side === 'white' ? reviewData?.headers.WhiteElo : reviewData?.headers.BlackElo}
      captured={side === 'white' ? material.whiteCaptured : material.blackCaptured}
      advantage={
        side === 'white'
          ? Math.max(0, material.whiteAdvantage)
          : Math.max(0, -material.whiteAdvantage)
      }
    />
  );

  const topSide = orientation === 'white' ? 'black' : 'white';
  const bottomSide = orientation === 'white' ? 'white' : 'black';
  const themePalette = BOARD_THEMES[boardTheme];

  const handleToggleTagFilter = useCallback(
    (tag: ReviewTag) => setTagFilter((cur) => (cur === tag ? null : tag)),
    []
  );

  const handleClearTagFilter = useCallback(() => setTagFilter(null), []);

  const handleChartSelectPly = useCallback(
    (idx: number) => {
      setAutoPlay(false);
      selectPly(idx, false);
    },
    [selectPly]
  );

  const handleMoveListSelectPly = useCallback(
    (idx: number) => {
      setAutoPlay(false);
      selectPly(idx, true);
    },
    [selectPly]
  );

  const darkSqStyle = useMemo(
    () => ({ backgroundColor: themePalette.dark }),
    [themePalette.dark]
  );
  const lightSqStyle = useMemo(
    () => ({ backgroundColor: themePalette.light }),
    [themePalette.light]
  );

  const handleBoardPieceDrop = useCallback(
    ({
      sourceSquare,
      targetSquare,
    }: {
      sourceSquare: string;
      targetSquare: string | null;
    }) => (retryMode && targetSquare ? handleRetryDrop(sourceSquare, targetSquare) : false),
    [handleRetryDrop, retryMode]
  );

  const chessboardOptions = useMemo(
    () => ({
      position: displayedFen,
      boardOrientation: orientation,
      animationDurationInMs: 65,
      allowDragging: retryMode,
      arrows,
      squareStyles,
      darkSquareStyle: darkSqStyle,
      lightSquareStyle: lightSqStyle,
      onPieceDrop: handleBoardPieceDrop,
      onSquareClick: handleRetrySquareClick,
    }),
    [
      arrows,
      darkSqStyle,
      displayedFen,
      handleBoardPieceDrop,
      handleRetrySquareClick,
      lightSqStyle,
      orientation,
      retryMode,
      squareStyles,
    ]
  );

  return (
    <div className="space-y-6">
      {/* Game Review Input & Controls */}
      <div className="rounded-xl bg-[#211f1c] border border-stone-800 p-4 shadow-lg space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-bold text-stone-100 flex items-center gap-2">
              <Award className="w-4 h-4 text-emerald-400" /> Chess Game Review & Coaching
            </h2>
            <p className="text-xs text-stone-400">
              Chess.com-style move classification icons, on-board square badges, game rating estimates, coach commentary, and interactive mistake retries.
            </p>
          </div>

          <div className="flex items-center gap-2 text-xs">
            <Gauge className="w-3.5 h-3.5 text-stone-400" />
            <select
              value={timePerPly}
              onChange={(e) => setTimePerPly(Number(e.target.value))}
              className="bg-[#161512] border border-stone-700 rounded-lg px-2.5 py-1.5 text-xs text-stone-200 focus:outline-none focus:border-emerald-500"
            >
              {SPEED_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={() => setPgnText(CLASSIC_PGNS.opera.pgn)}
            className="px-3 py-1.5 rounded-lg bg-stone-800 hover:bg-stone-700 text-xs font-medium text-stone-200 cursor-pointer"
          >
            {CLASSIC_PGNS.opera.label}
          </button>
          <button
            onClick={() => setPgnText(CLASSIC_PGNS.kasparov.pgn)}
            className="px-3 py-1.5 rounded-lg bg-stone-800 hover:bg-stone-700 text-xs font-medium text-stone-200 cursor-pointer"
          >
            {CLASSIC_PGNS.kasparov.label}
          </button>
          <button
            onClick={loadSampleHuman}
            className="px-3 py-1.5 rounded-lg bg-stone-800 hover:bg-stone-700 text-xs font-medium text-stone-200 cursor-pointer"
          >
            Sample Lichess Game
          </button>
          <label className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-stone-800 hover:bg-stone-700 text-xs font-medium text-stone-200 cursor-pointer">
            <FileUp className="w-3.5 h-3.5" />
            Upload .pgn
            <input type="file" accept=".pgn,.txt" onChange={handleFileUpload} className="hidden" />
          </label>
        </div>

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
              placeholder="Import Lichess URL or 8-char Game ID..."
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
          rows={3}
          value={pgnText}
          onChange={(e) => setPgnText(e.target.value)}
          placeholder="Paste any PGN game to review..."
          className="w-full rounded-lg bg-[#161512] border border-stone-700 p-2.5 text-xs font-mono text-stone-200 focus:outline-none focus:border-emerald-500"
        />

        {loading && (
          <div className="space-y-1">
            <div className="flex justify-between text-[11px] text-stone-300">
              <span>
                {progress
                  ? `Reviewing ply ${progress.ply} / ${progress.total} (${progress.san})...`
                  : 'Initializing Stockfish Game Review...'}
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
            onClick={() => runReview(pgnText)}
            disabled={loading}
            className="flex items-center gap-2 px-5 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-sm font-semibold text-white shadow cursor-pointer"
          >
            {loading ? (
              <>
                <Sparkles className="w-4 h-4 animate-spin" /> Reviewing Game...
              </>
            ) : (
              <>
                <Award className="w-4 h-4" /> Start Game Review
              </>
            )}
          </button>
        </div>
      </div>

      {!reviewData && !loading && (
        <div className="rounded-xl bg-[#211f1c] border border-stone-800/80 p-8 text-center space-y-2">
          <Award className="w-8 h-8 text-emerald-400/80 mx-auto" />
          <h3 className="text-sm font-semibold text-stone-100">Ready for Chess.com-Style Game Review</h3>
          <p className="text-xs text-stone-400 max-w-lg mx-auto">
            Pick a classic grandmaster game, import a Lichess game URL, or paste any PGN above, then click <strong className="text-stone-200">Start Game Review</strong> for accuracy scores, corner badges, coach insights, and interactive mistake retries.
          </p>
        </div>
      )}

      {/* Review Output */}
      {reviewData && (
        <>
          <div className="rounded-xl bg-[#211f1c] border border-stone-800 px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs">
            <div className="flex flex-wrap items-center gap-3">
              <span className="font-semibold text-stone-100">
                {reviewData.headers.Event || 'Game Review'}
              </span>
              {reviewData.game_review.opening.name && (
                <span className="flex items-center gap-1 px-2.5 py-0.5 rounded-full bg-amber-700/20 border border-amber-600/40 text-amber-200">
                  <BookOpen className="w-3 h-3" />
                  {reviewData.game_review.opening.eco
                    ? `${reviewData.game_review.opening.eco} • `
                    : ''}
                  {reviewData.game_review.opening.name}
                </span>
              )}
              <span className="text-stone-400">
                Result: <strong className="text-stone-200">{reviewData.headers.Result || '*'}</strong> •{' '}
                {reviewData.total_plies} plies
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {onSendToDetector && (
                <button
                  onClick={() => onSendToDetector(reviewedSourcePgn || pgnText, reviewData)}
                  className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-stone-800 hover:bg-stone-700 text-emerald-300 font-medium cursor-pointer"
                >
                  <ShieldCheck className="w-3.5 h-3.5" /> Check Cheating
                </button>
              )}
              <button
                onClick={exportAnnotatedPgn}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-stone-800 hover:bg-stone-700 text-stone-200 font-medium cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" /> Export Annotated PGN
              </button>
            </div>
          </div>

          {/* Unified Chess.com White vs Black Comparison Card */}
          <ChessComComparisonCard
            whiteName={reviewData.headers.White || 'White'}
            blackName={reviewData.headers.Black || 'Black'}
            whiteElo={reviewData.headers.WhiteElo}
            blackElo={reviewData.headers.BlackElo}
            white={reviewData.game_review.white}
            black={reviewData.game_review.black}
            activeTagFilter={tagFilter}
            onToggleTagFilter={handleToggleTagFilter}
          />

          {/* Key Turning Points Strip */}
          {reviewData.game_review.key_moments.length > 0 && (
            <div className="rounded-xl bg-[#211f1c] border border-stone-800 p-4 space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-400 flex items-center gap-1.5">
                  <Compass className="w-3.5 h-3.5 text-amber-400" /> Key Moments ({reviewData.game_review.key_moments.length})
                </h3>
                <button
                  onClick={nextMistakeOrKeyMoment}
                  className="px-2.5 py-1 rounded-lg bg-amber-500/15 hover:bg-amber-500/25 border border-amber-500/35 text-xs font-medium text-amber-200 cursor-pointer"
                >
                  Next Key Moment →
                </button>
              </div>
              <div className="flex flex-wrap gap-2">
                {reviewData.game_review.key_moments.map((km) => {
                  const active = km.ply_idx === selectedPlyIdx;
                  return (
                    <button
                      key={km.ply}
                      onClick={() => selectPly(km.ply_idx, true)}
                      className={`flex items-center gap-2 px-3 py-1.5 rounded-lg border text-xs cursor-pointer transition ${
                        active
                          ? 'bg-stone-800 border-stone-500 ring-1 ring-white/40 font-semibold text-stone-100'
                          : 'bg-[#181714] border-stone-800 hover:bg-stone-800 text-stone-200'
                      }`}
                    >
                      <ReviewTagIcon tag={km.tag} size={18} />
                      <span>{km.move}</span>
                      <span className="text-[10px] text-stone-400">({km.tag})</span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            {/* Left: Eval Bar + Board with On-Square Classification Badge + Controls */}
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
                <div className="flex flex-col items-center gap-2 w-full max-w-[460px]">
                  {renderPlayerBar(topSide)}
                  <div className="relative w-full aspect-square rounded-lg overflow-hidden border border-stone-700 shadow-2xl">
                    <Chessboard options={chessboardOptions} />

                    {/* Chess.com-style Destination Square Corner Icon Stamp */}
                    {cornerBadgePos && (
                      <div
                        className="pointer-events-none absolute z-10"
                        style={{
                          left: `${cornerBadgePos.leftPct}%`,
                          top: `${cornerBadgePos.topPct}%`,
                          transform: cornerBadgePos.transform,
                        }}
                      >
                        <ReviewTagIcon tag={cornerBadgePos.tag} size={28} withShadow />
                      </div>
                    )}
                  </div>
                  {renderPlayerBar(bottomSide)}
                </div>
              </div>

              <div className="mt-3 flex flex-wrap items-center justify-center gap-2">
                <button
                  onClick={() => {
                    setAutoPlay(false);
                    selectPly(0, false);
                  }}
                  className="p-2 rounded-lg bg-[#262421] hover:bg-stone-700 border border-stone-700 cursor-pointer"
                  title="First Move (Home)"
                  aria-label="First move"
                >
                  <ChevronFirst className="w-4 h-4" />
                </button>
                <button
                  onClick={() => {
                    setAutoPlay(false);
                    selectPly(selectedPlyIdx - 1, false);
                  }}
                  className="p-2 rounded-lg bg-[#262421] hover:bg-stone-700 border border-stone-700 cursor-pointer"
                  title="Previous Move (Left Arrow)"
                  aria-label="Previous move"
                >
                  <ChevronLeft className="w-4 h-4" />
                </button>
                <button
                  onClick={() => setAutoPlay((a) => !a)}
                  className={`flex items-center gap-1 px-3 py-2 rounded-lg border text-xs font-semibold cursor-pointer ${
                    autoPlay
                      ? 'bg-emerald-600 border-emerald-500 text-white'
                      : 'bg-[#262421] hover:bg-stone-700 border-stone-700 text-stone-200'
                  }`}
                  title="Play / Pause (Space)"
                  aria-label={autoPlay ? 'Pause replay' : 'Auto-play replay'}
                >
                  {autoPlay ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                  {autoPlay ? 'Pause' : 'Play'}
                </button>
                <button
                  onClick={() => {
                    setAutoPlay(false);
                    selectPly(selectedPlyIdx + 1, true);
                  }}
                  className="p-2 rounded-lg bg-[#262421] hover:bg-stone-700 border border-stone-700 cursor-pointer"
                  title="Next Move (Right Arrow)"
                  aria-label="Next move"
                >
                  <ChevronRight className="w-4 h-4" />
                </button>
                <button
                  onClick={() => {
                    setAutoPlay(false);
                    selectPly(reviewData.plies.length - 1, false);
                  }}
                  className="p-2 rounded-lg bg-[#262421] hover:bg-stone-700 border border-stone-700 cursor-pointer"
                  title="Last Move (End)"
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
                <select
                  aria-label="Board theme"
                  value={boardTheme}
                  onChange={(e) => setBoardTheme(e.target.value as BoardThemeKey)}
                  className="bg-[#262421] border border-stone-700 rounded-lg px-2 py-2 text-xs text-stone-200 cursor-pointer"
                >
                  {Object.entries(BOARD_THEMES).map(([k, v]) => (
                    <option key={k} value={k}>
                      {v.label}
                    </option>
                  ))}
                </select>
                <button
                  onClick={() => setMuted((m) => !m)}
                  className="p-2 rounded-lg bg-[#262421] hover:bg-stone-700 border border-stone-700 cursor-pointer"
                  aria-label={muted ? 'Unmute sounds' : 'Mute sounds'}
                >
                  {muted ? <VolumeX className="w-3.5 h-3.5" /> : <Volume2 className="w-3.5 h-3.5" />}
                </button>
              </div>
            </div>

            {/* Right: Chess.com Coach Speech Bubble, Eval Graph & Annotated Move List */}
            <div className="lg:col-span-6 space-y-4">
              {currentPly && currentReviewMeta && (
                <div className="rounded-xl bg-[#211f1c] border border-stone-800 p-4 space-y-3 shadow-lg">
                  {/* Coach Bubble Row */}
                  <div className="flex items-start gap-3">
                    <div className="w-10 h-10 rounded-xl bg-emerald-600/20 border border-emerald-500/40 flex items-center justify-center text-emerald-300 shrink-0 mt-0.5">
                      <GraduationCap className="w-5 h-5" />
                    </div>
                    <div className="flex-1 min-w-0 space-y-2">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <ReviewTagIcon tag={currentReviewMeta.tag} size={26} />
                          <span className="text-sm font-bold text-stone-100">
                            {currentPly.move_number}
                            {currentPly.color === 'white' ? '.' : '...'} {currentPly.san}{' '}
                            <span
                              style={{ color: REVIEW_ICON_COLORS[currentReviewMeta.tag].bg }}
                            >
                              {REVIEW_ICON_COLORS[currentReviewMeta.tag].headline}
                            </span>
                          </span>
                        </div>
                        <span
                          className={`px-2 py-0.5 rounded font-mono text-xs font-bold ${
                            currentPly.eval_after_cp_white >= 0
                              ? 'bg-stone-100 text-stone-900'
                              : 'bg-stone-900 text-stone-100 border border-stone-700'
                          }`}
                        >
                          {formatEvalLabel(currentPly.eval_after_cp_white, null)}
                        </span>
                      </div>

                      <div className="relative min-h-[44px] rounded-xl bg-[#2b2824] border border-stone-700/80 px-3.5 py-2.5 text-xs leading-relaxed text-stone-100">
                        {currentReviewMeta.coach_comment}
                      </div>
                    </div>
                  </div>

                  {/* Interactive Actions */}
                  <div className="flex flex-wrap items-center gap-2 pt-1">
                    {bestPvList.length > 0 && (
                      <button
                        onClick={() => {
                          setRetryMode(false);
                          setShowBestPreview((s) => {
                            const next = !s;
                            setPvStep(1);
                            return next;
                          });
                        }}
                        className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-medium cursor-pointer ${
                          showBestPreview
                            ? 'bg-sky-600/25 border-sky-400/50 text-sky-200'
                            : 'bg-stone-800 hover:bg-stone-700 border-stone-700 text-stone-200'
                        }`}
                      >
                        <Play className="w-3 h-3" />
                        {showBestPreview
                          ? 'Back to Game Move'
                          : `Show Follow-Up (${currentPly.best_move_san})`}
                      </button>
                    )}

                    {RETRYABLE_TAGS.has(currentReviewMeta.tag) && (
                      <button
                        onClick={() => (retryMode ? setRetryMode(false) : startRetryMove())}
                        className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-semibold cursor-pointer ${
                          retryMode
                            ? 'bg-amber-600/30 border-amber-400/60 text-amber-200'
                            : 'bg-emerald-600 hover:bg-emerald-500 border-emerald-500 text-white shadow'
                        }`}
                      >
                        {retryMode ? (
                          <>
                            <RotateCcw className="w-3 h-3" /> Exit Retry
                          </>
                        ) : (
                          <>
                            <Target className="w-3 h-3" /> Retry Move
                          </>
                        )}
                      </button>
                    )}

                    {onOpenInLiveBoard && (
                      <button
                        onClick={() => onOpenInLiveBoard(displayedFen)}
                        className="flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-stone-800 hover:bg-stone-700 text-xs font-medium text-stone-300 cursor-pointer ml-auto"
                      >
                        <ExternalLink className="w-3 h-3" /> Open Position
                      </button>
                    )}
                  </div>

                  {showBestPreview && bestPvList.length > 0 && (
                    <div className="rounded-lg bg-sky-500/10 border border-sky-500/30 p-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
                      <div className="font-mono text-sky-200 flex flex-wrap gap-1.5">
                        <span className="text-sky-400 font-sans font-semibold">Engine Line:</span>
                        {bestPvList.map((san, idx) => (
                          <button
                            key={`${san}-${idx}`}
                            onClick={() => setPvStep(idx + 1)}
                            className={`px-1.5 py-0.5 rounded cursor-pointer ${
                              pvStep === idx + 1
                                ? 'bg-sky-500 text-white font-bold'
                                : 'hover:bg-sky-500/20 text-sky-200'
                            }`}
                          >
                            {san}
                          </button>
                        ))}
                      </div>
                      <div className="flex gap-1">
                        <button
                          onClick={() => setPvStep((s) => Math.max(1, s - 1))}
                          className="px-2 py-0.5 rounded bg-stone-800 hover:bg-stone-700 cursor-pointer"
                        >
                          Prev
                        </button>
                        <button
                          onClick={() => setPvStep((s) => Math.min(bestPvList.length, s + 1))}
                          className="px-2 py-0.5 rounded bg-stone-800 hover:bg-stone-700 cursor-pointer"
                        >
                          Next
                        </button>
                      </div>
                    </div>
                  )}

                  {retryMode && retryStatus && (
                    <div
                      className={`rounded-lg border p-2.5 text-xs flex items-center gap-2 ${
                        retryStatus.kind === 'solved'
                          ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-200'
                          : retryStatus.kind === 'wrong'
                            ? 'bg-red-500/15 border-red-500/40 text-red-200'
                            : 'bg-amber-500/15 border-amber-500/40 text-amber-200'
                      }`}
                    >
                      <CheckCircle2 className="w-4 h-4 shrink-0" />
                      <span>{retryStatus.message}</span>
                    </div>
                  )}
                </div>
              )}

              {/* Chess.com-style Monochrome Eval Advantage Chart */}
              <ReviewEvalChart
                chartData={chartData}
                chartMetric={chartMetric}
                currentPlyNumber={currentPly ? currentPly.ply : null}
                onChangeMetric={setChartMetric}
                onSelectPly={handleChartSelectPly}
              />

              {/* Annotated Move List with Circular Review Icons */}
              <AnnotatedMoveList
                movePairs={movePairs}
                tagByPly={tagByPly}
                selectedPlyIdx={selectedPlyIdx}
                tagFilter={tagFilter}
                listContainerRef={moveListContainerRef}
                activeMoveBtnRef={activeMoveBtnRef}
                onClearTagFilter={handleClearTagFilter}
                onSelectPly={handleMoveListSelectPly}
              />
            </div>
          </div>
        </>
      )}
    </div>
  );
};
