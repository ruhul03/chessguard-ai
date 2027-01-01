import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Chess, Move } from 'chess.js';
import type { Square } from 'chess.js';
import { Chessboard } from 'react-chessboard';
import type { Arrow } from 'react-chessboard';
import {
  Award,
  BookOpen,
  Bot,
  Camera,
  Check,
  ChevronFirst,
  ChevronLast,
  ChevronLeft,
  ChevronRight,
  Clock,
  Copy,
  Cpu,
  Crosshair,
  Download,
  Eye,
  EyeOff,
  Flag,
  FlipVertical,
  Handshake,
  Palette,
  RotateCcw,
  ShieldCheck,
  Undo2,
  Upload,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { EvalBar } from './EvalBar';
import { PlayerBar } from './PlayerBar';
import type { LiveEvalPayload } from '../types';
import {
  BOARD_THEMES,
  classifyWinDrop,
  computeAccuracyFromLosses,
  computeMaterialAndCaptures,
  countPositionRepetitions,
  findCheckedKingSquare,
  findHangingSquares,
  formatEvalLabel,
  getLegalMoveSquareStyles,
  playChessSound,
  preloadChessSounds,
  QUALITY_BADGE_STYLES,
  renderBoardToPngBlob,
} from '../utils/chessHelpers';
import type { BoardThemeKey, MoveQuality } from '../utils/chessHelpers';
import { detectOpening } from '../utils/openings';

const ARROW_COLORS = [
  'rgba(16, 185, 129, 0.88)', // #1 Emerald
  'rgba(56, 189, 248, 0.72)', // #2 Sky
  'rgba(251, 191, 36, 0.65)', // #3 Amber
];

type TimeControlKey = 'untimed' | '3+2' | '5+0' | '10+0';

const TIME_CONTROLS: Record<
  TimeControlKey,
  { label: string; initialMs: number; incrementMs: number }
> = {
  untimed: { label: 'Untimed', initialMs: 0, incrementMs: 0 },
  '3+2': { label: '3+2 Blitz', initialMs: 180_000, incrementMs: 2_000 },
  '5+0': { label: '5+0 Blitz', initialMs: 300_000, incrementMs: 0 },
  '10+0': { label: '10+0 Rapid', initialMs: 600_000, incrementMs: 0 },
};

interface HistoryEntry {
  fen: string;
  san: string;
  uci: string;
  from: string;
  to: string;
  color: 'w' | 'b';
  isEnPassant?: boolean;
  quality?: MoveQuality;
  winProbLoss?: number;
}

interface PendingPromotion {
  from: string;
  to: string;
  color: 'w' | 'b';
  isPremove?: boolean;
}

interface QueuedPremove {
  from: string;
  to: string;
  promotion?: string;
}

interface LiveBoardTabProps {
  isActive?: boolean;
  onSendToDetector?: (pgn: string) => void;
  onSendToReview?: (pgn: string) => void;
  externalFen?: { fen: string; nonce: number } | null;
}

function formatClock(ms: number): string {
  const clamped = Math.max(0, ms);
  const totalSec = Math.floor(clamped / 1000);
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  if (clamped < 10_000 && clamped > 0) {
    const tenths = Math.floor((clamped % 1000) / 100);
    return `${mins}:${String(secs).padStart(2, '0')}.${tenths}`;
  }
  return `${mins}:${String(secs).padStart(2, '0')}`;
}

const LIVE_SESSION_KEY = 'chessguard_live_session_v1';

export const LiveBoardTab: React.FC<LiveBoardTabProps> = ({
  isActive = true,
  onSendToDetector,
  onSendToReview,
  externalFen,
}) => {
  const [savedSession] = useState<{
    startFen?: string;
    history?: HistoryEntry[];
    boardTheme?: BoardThemeKey;
  } | null>(() => {
    try {
      const raw = localStorage.getItem(LIVE_SESSION_KEY);
      return raw ? JSON.parse(raw) : null;
    } catch {
      return null;
    }
  });

  const [startFen, setStartFen] = useState<string>(
    () => savedSession?.startFen || new Chess().fen()
  );
  const [history, setHistory] = useState<HistoryEntry[]>(() => savedSession?.history || []);
  const [game, setGame] = useState<Chess>(() => {
    const b = new Chess(savedSession?.startFen || undefined);
    for (const h of savedSession?.history || []) {
      try {
        b.move({
          from: h.uci.slice(0, 2),
          to: h.uci.slice(2, 4),
          promotion: h.uci[4] || undefined,
        });
      } catch {
        break;
      }
    }
    return b;
  });
  const [viewIndex, setViewIndex] = useState<number>(-1);
  const [orientation, setOrientation] = useState<'white' | 'black'>('white');
  const [boardTheme, setBoardTheme] = useState<BoardThemeKey>(
    () => savedSession?.boardTheme || 'green'
  );
  const [showArrows, setShowArrows] = useState<boolean>(true);
  const [showHanging, setShowHanging] = useState<boolean>(false);
  const [autoQueen, setAutoQueen] = useState<boolean>(false);
  const [multipv, setMultipv] = useState<number>(3);
  const [engineTime, setEngineTime] = useState<number>(0.25);
  const [muted, setMuted] = useState<boolean>(false);
  const [playVsBot, setPlayVsBot] = useState<boolean>(false);
  const [botElo, setBotElo] = useState<number>(1500);
  const [botColor, setBotColor] = useState<'w' | 'b'>('b');
  const [botThinking, setBotThinking] = useState<boolean>(false);
  const [premove, setPremove] = useState<QueuedPremove | null>(null);
  const [selectedSquare, setSelectedSquare] = useState<string | null>(null);
  const [pendingPromotion, setPendingPromotion] = useState<PendingPromotion | null>(null);
  const [manualOutcome, setManualOutcome] = useState<string | null>(null);
  const [timeControl, setTimeControl] = useState<TimeControlKey>('untimed');
  const [clocksMs, setClocksMs] = useState<{ w: number; b: number }>({ w: 0, b: 0 });
  const [fenInput, setFenInput] = useState<string>('');
  const [pgnInput, setPgnInput] = useState<string>('');
  const [pgnHeaders, setPgnHeaders] = useState<Record<string, string>>({});
  const [showPgnLoader, setShowPgnLoader] = useState<boolean>(false);
  const [ioStatus, setIoStatus] = useState<string | null>(null);
  const [copiedType, setCopiedType] = useState<'fen' | 'pgn' | 'png' | null>(null);
  const [wsConnected, setWsConnected] = useState<boolean>(false);
  const [liveEval, setLiveEval] = useState<LiveEvalPayload>({
    fen: new Chess().fen(),
    turn: 'white',
    cp_white: 20,
    mate_white: null,
    wdl_white: { win: 34, draw: 48, loss: 18 },
    lines: [],
  });

  const evalCacheRef = useRef<Map<string, LiveEvalPayload>>(new Map());
  const wsRef = useRef<WebSocket | null>(null);
  const latestEvalReqRef = useRef<{ fen: string; multipv: number; time_limit: number }>({
    fen: new Chess().fen(),
    multipv: 3,
    time_limit: 0.25,
  });
  const botReqIdRef = useRef<number>(0);
  const handledExternalFenNonceRef = useRef<number | null>(null);
  const mutedRef = useRef<boolean>(muted);
  const timeControlRef = useRef<TimeControlKey>(timeControl);

  useEffect(() => {
    mutedRef.current = muted;
  }, [muted]);

  useEffect(() => {
    timeControlRef.current = timeControl;
  }, [timeControl]);

  // Apply external FEN when sent from Game Review or Cheating Detector
  useEffect(() => {
    if (!externalFen?.fen) return;
    if (handledExternalFenNonceRef.current === externalFen.nonce) return;
    handledExternalFenNonceRef.current = externalFen.nonce;
    const timer = window.setTimeout(() => {
      try {
        const loaded = new Chess(externalFen.fen);
        setStartFen(loaded.fen());
        setPgnHeaders({});
        setGame(loaded);
        setHistory([]);
        setViewIndex(-1);
        setSelectedSquare(null);
        setManualOutcome(null);
        setPremove(null);
        setIoStatus('Opened position on Live Board.');
      } catch {
        // ignore invalid external FEN
      }
    }, 0);
    return () => window.clearTimeout(timer);
  }, [externalFen]);

  const activeIdx = useMemo(() => {
    if (history.length === 0) return -2;
    if (viewIndex === -1 || viewIndex >= history.length) return history.length - 1;
    return viewIndex;
  }, [history.length, viewIndex]);

  const displayedEntry = useMemo(() => {
    if (activeIdx < 0) return null;
    return history[activeIdx] ?? null;
  }, [history, activeIdx]);

  const displayedBoard = useMemo(() => {
    const b = new Chess(startFen);
    if (activeIdx >= 0) {
      for (let i = 0; i <= activeIdx && i < history.length; i++) {
        const uci = history[i].uci;
        try {
          b.move({
            from: uci.slice(0, 2),
            to: uci.slice(2, 4),
            promotion: uci[4] || undefined,
          });
        } catch {
          break;
        }
      }
    }
    return b;
  }, [activeIdx, history, startFen]);

  const currentFen = useMemo(() => displayedBoard.fen(), [displayedBoard]);

  const repetitionCount = useMemo(() => {
    const sliceFens = activeIdx >= 0 ? history.slice(0, activeIdx + 1).map((h) => h.fen) : [];
    return countPositionRepetitions(startFen, sliceFens);
  }, [activeIdx, history, startFen]);

  const halfMoveClock = useMemo(() => {
    const parts = currentFen.split(' ');
    return Number(parts[4] ?? '0') || 0;
  }, [currentFen]);

  const isGameEnded = useMemo(
    () => Boolean(manualOutcome) || displayedBoard.isGameOver(),
    [displayedBoard, manualOutcome]
  );

  // Countdown Chess Clocks
  useEffect(() => {
    if (timeControl === 'untimed') return;
    if (history.length === 0) return;
    if (manualOutcome || game.isGameOver()) return;

    const turn = game.turn();
    let lastTick = performance.now();
    const id = window.setInterval(() => {
      const now = performance.now();
      const delta = now - lastTick;
      lastTick = now;
      setClocksMs((prev) => ({
        ...prev,
        [turn]: Math.max(0, prev[turn] - delta),
      }));
    }, 100);

    return () => window.clearInterval(id);
  }, [game, history.length, manualOutcome, timeControl]);

  // Detect clock flag cleanly outside state updater
  useEffect(() => {
    if (timeControl === 'untimed' || history.length === 0 || manualOutcome || game.isGameOver()) {
      return;
    }
    const turn = game.turn();
    if (clocksMs[turn] <= 0) {
      const winner = turn === 'w' ? 'Black' : 'White';
      const timer = window.setTimeout(() => {
        setManualOutcome(`Timeout — ${winner} wins on time!`);
        playChessSound('gameover', mutedRef.current);
      }, 0);
      return () => window.clearTimeout(timer);
    }
  }, [clocksMs, game, history.length, manualOutcome, timeControl]);

  const selectTimeControl = (tc: TimeControlKey) => {
    setTimeControl(tc);
    const cfg = TIME_CONTROLS[tc];
    setClocksMs({ w: cfg.initialMs, b: cfg.initialMs });
  };

  // Persist live session & theme in localStorage
  useEffect(() => {
    try {
      localStorage.setItem(
        LIVE_SESSION_KEY,
        JSON.stringify({ startFen, history, boardTheme })
      );
    } catch {
      // ignore storage quota issues
    }
  }, [boardTheme, history, startFen]);

  // Connect WebSocket for real-time Stockfish suggestions & WDL
  useEffect(() => {
    void preloadChessSounds();
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${proto}//${window.location.host}/ws/live-analysis`;
    let reconnectTimer: number | undefined;
    let active = true;

    const connect = () => {
      if (!active) return;
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      ws.onopen = () => {
        setWsConnected(true);
        ws.send(JSON.stringify(latestEvalReqRef.current));
      };

      ws.onmessage = (evt) => {
        try {
          const payload: LiveEvalPayload = JSON.parse(evt.data);
          if (!payload.error) {
            evalCacheRef.current.set(payload.fen, payload);
            setLiveEval(payload);
          }
        } catch {
          // ignore
        }
      };

      ws.onclose = () => {
        setWsConnected(false);
        if (active) {
          reconnectTimer = window.setTimeout(connect, 2000);
        }
      };
    };

    connect();
    return () => {
      active = false;
      if (reconnectTimer) window.clearTimeout(reconnectTimer);
      wsRef.current?.close();
    };
  }, []);

  useEffect(() => {
    latestEvalReqRef.current = { fen: currentFen, multipv, time_limit: engineTime };
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(latestEvalReqRef.current));
    }
  }, [currentFen, engineTime, multipv]);

  // Keyboard arrow navigation
  useEffect(() => {
    if (!isActive) return;
    const handleKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        setViewIndex((prev) => {
          if (history.length === 0) return -1;
          const cur = prev === -1 ? history.length - 1 : prev;
          return cur <= 0 ? -2 : cur - 1;
        });
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        setViewIndex((prev) => {
          if (history.length === 0 || prev === -1) return -1;
          if (prev === -2) return 0;
          return prev + 1 >= history.length - 1 ? -1 : prev + 1;
        });
      } else if (e.key === 'Home') {
        e.preventDefault();
        setViewIndex(-2);
      } else if (e.key === 'End') {
        e.preventDefault();
        setViewIndex(-1);
      } else if (e.key === 'Escape') {
        setSelectedSquare(null);
        setPremove(null);
        setPendingPromotion(null);
      }
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [history.length, isActive]);

  const executeMove = useCallback(
    (sourceSquare: string, targetSquare: string, promotionPiece: string = 'q'): boolean => {
      if (manualOutcome && (viewIndex === -1 || viewIndex === history.length - 1)) {
        return false;
      }
      if (playVsBot && viewIndex !== -1 && viewIndex !== history.length - 1) {
        return false;
      }

      const baseChess = new Chess(startFen);
      const prefix =
        activeIdx === -2
          ? []
          : activeIdx >= 0
            ? history.slice(0, activeIdx + 1)
            : history;
      for (const h of prefix) {
        baseChess.move({
          from: h.uci.slice(0, 2),
          to: h.uci.slice(2, 4),
          promotion: h.uci[4] || undefined,
        });
      }

      if (baseChess.isGameOver()) return false;

      // Queue premove if bot is currently thinking
      if (playVsBot && baseChess.turn() === botColor) {
        setPremove({ from: sourceSquare, to: targetSquare, promotion: promotionPiece });
        setSelectedSquare(null);
        return false;
      }

      const baseFen = baseChess.fen();
      const preEval =
        evalCacheRef.current.get(baseFen) ?? (liveEval.fen === baseFen ? liveEval : null);
      const moverTurn = baseChess.turn();

      let mv: Move | null = null;
      try {
        mv = baseChess.move({ from: sourceSquare, to: targetSquare, promotion: promotionPiece });
      } catch {
        return false;
      }
      if (!mv) return false;

      let moveQuality: MoveQuality | undefined;
      let wpLoss: number | undefined;
      if (preEval && preEval.lines.length > 0) {
        const uciPlayed = mv.from + mv.to + (mv.promotion ?? '');
        const bestLine = preEval.lines[0];
        const isTop1 = bestLine.uci === uciPlayed;
        if (isTop1) {
          moveQuality = 'Best';
          wpLoss = 0;
        } else {
          const matchedLine = preEval.lines.find((l) => l.uci === uciPlayed);
          if (matchedLine) {
            const bestWp =
              moverTurn === 'w'
                ? (bestLine.win_pct_white + 0.5 * bestLine.draw_pct) / 100
                : (bestLine.loss_pct_white + 0.5 * bestLine.draw_pct) / 100;
            const playedWp =
              moverTurn === 'w'
                ? (matchedLine.win_pct_white + 0.5 * matchedLine.draw_pct) / 100
                : (matchedLine.loss_pct_white + 0.5 * matchedLine.draw_pct) / 100;
            wpLoss = Math.max(0, bestWp - playedWp);
            moveQuality = classifyWinDrop(wpLoss, false);
          }
        }
      }

      if (baseChess.isGameOver()) {
        playChessSound('gameover', muted);
      } else if (baseChess.inCheck()) {
        playChessSound('check', muted);
      } else if (mv.promotion) {
        playChessSound('promote', muted);
      } else if (mv.flags.includes('k') || mv.flags.includes('q')) {
        playChessSound('castle', muted);
      } else if (mv.captured) {
        playChessSound('capture', muted);
      } else {
        playChessSound('move', muted);
      }

      if (timeControl !== 'untimed') {
        const inc = TIME_CONTROLS[timeControl].incrementMs;
        if (inc > 0) {
          setClocksMs((prev) => ({ ...prev, [moverTurn]: prev[moverTurn] + inc }));
        }
      }

      const newEntry: HistoryEntry = {
        fen: baseChess.fen(),
        san: mv.san,
        uci: mv.from + mv.to + (mv.promotion ?? ''),
        from: mv.from,
        to: mv.to,
        color: moverTurn,
        isEnPassant: mv.flags.includes('e'),
        quality: moveQuality,
        winProbLoss: wpLoss,
      };

      setManualOutcome(null);
      setGame(baseChess);
      setHistory([...prefix, newEntry]);
      setViewIndex(-1);
      setSelectedSquare(null);
      setPendingPromotion(null);
      setPremove(null);
      return true;
    },
    [
      activeIdx,
      botColor,
      history,
      liveEval,
      manualOutcome,
      muted,
      playVsBot,
      startFen,
      timeControl,
      viewIndex,
    ]
  );

  const handleMoveOrPremove = useCallback(
    (
      sourceSquare: string,
      targetSquare: string
    ): 'moved' | 'premove' | 'prompt' | 'invalid' => {
      // Allow queuing premove (with promotion picker if needed) while bot thinks
      if (playVsBot && game.turn() === botColor && !isGameEnded) {
        const movingPiece = game.get(sourceSquare as Square);
        const humanColor = botColor === 'w' ? 'b' : 'w';
        if (movingPiece && movingPiece.color === humanColor) {
          const isPawn = movingPiece.type === 'p';
          const targetRank = targetSquare[1];
          const isPromRank =
            (humanColor === 'w' && targetRank === '8') ||
            (humanColor === 'b' && targetRank === '1');
          if (isPawn && isPromRank && !autoQueen) {
            setPendingPromotion({
              from: sourceSquare,
              to: targetSquare,
              color: humanColor,
              isPremove: true,
            });
            return 'prompt';
          }
          setPremove({ from: sourceSquare, to: targetSquare, promotion: 'q' });
          setSelectedSquare(null);
          return 'premove';
        }
        return 'invalid';
      }

      const board = new Chess(currentFen);
      const piece = board.get(sourceSquare as Square);
      const isPawn = piece?.type === 'p';
      const targetRank = targetSquare[1];
      const isPromotionRank =
        (piece?.color === 'w' && targetRank === '8') ||
        (piece?.color === 'b' && targetRank === '1');

      if (isPawn && isPromotionRank) {
        const legalMoves = board.moves({ square: sourceSquare as Square, verbose: true });
        const canPromote = legalMoves.some(
          (m) => m.to === targetSquare && m.promotion !== undefined
        );
        if (canPromote && piece) {
          if (autoQueen) {
            return executeMove(sourceSquare, targetSquare, 'q') ? 'moved' : 'invalid';
          }
          setPendingPromotion({ from: sourceSquare, to: targetSquare, color: piece.color });
          return 'prompt';
        }
      }
      return executeMove(sourceSquare, targetSquare, 'q') ? 'moved' : 'invalid';
    },
    [autoQueen, botColor, currentFen, executeMove, game, isGameEnded, playVsBot]
  );

  // Execute queued premove as soon as it becomes human's turn
  useEffect(() => {
    if (!playVsBot || !premove) return;
    if (game.turn() === botColor || game.isGameOver() || manualOutcome) return;
    const queued = premove;
    const timer = window.setTimeout(() => {
      setPremove(null);
      executeMove(queued.from, queued.to, queued.promotion || 'q');
    }, 0);
    return () => window.clearTimeout(timer);
  }, [botColor, executeMove, game, manualOutcome, playVsBot, premove]);

  // Trigger Stockfish bot move when playing vs bot
  useEffect(() => {
    if (!playVsBot) return;
    if (viewIndex !== -1) return;
    if (manualOutcome || game.isGameOver()) return;
    if (game.turn() !== botColor) return;

    const reqId = ++botReqIdRef.current;
    const controller = new AbortController();
    let cancelled = false;
    const loadingTimer = window.setTimeout(() => {
      if (!cancelled) setBotThinking(true);
    }, 0);

    fetch('/api/play-bot-move', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ fen: game.fen(), elo: botElo, time_limit: 0.25 }),
      signal: controller.signal,
    })
      .then(async (r) => {
        const data = await r.json();
        if (!r.ok) throw new Error(data.detail || 'Bot engine error');
        return data;
      })
      .then((data) => {
        if (cancelled || reqId !== botReqIdRef.current || !data.move) return;
        const next = new Chess(startFen);
        for (const h of history) {
          next.move({
            from: h.uci.slice(0, 2),
            to: h.uci.slice(2, 4),
            promotion: h.uci[4] || undefined,
          });
        }
        const mv = next.move({
          from: data.move.uci.slice(0, 2),
          to: data.move.uci.slice(2, 4),
          promotion: data.move.uci[4] || 'q',
        });
        if (mv) {
          const isMuted = mutedRef.current;
          if (next.isGameOver()) playChessSound('gameover', isMuted);
          else if (next.inCheck()) playChessSound('check', isMuted);
          else if (mv.promotion) playChessSound('promote', isMuted);
          else if (mv.flags.includes('k') || mv.flags.includes('q')) playChessSound('castle', isMuted);
          else if (mv.captured) playChessSound('capture', isMuted);
          else playChessSound('move', isMuted);

          const activeTc = timeControlRef.current;
          if (activeTc !== 'untimed') {
            const inc = TIME_CONTROLS[activeTc].incrementMs;
            if (inc > 0) {
              setClocksMs((prev) => ({ ...prev, [botColor]: prev[botColor] + inc }));
            }
          }

          setGame(next);
          setHistory((prev) => [
            ...prev,
            {
              fen: next.fen(),
              san: mv.san,
              uci: mv.from + mv.to + (mv.promotion ?? ''),
              from: mv.from,
              to: mv.to,
              color: botColor,
              isEnPassant: mv.flags.includes('e'),
            },
          ]);
        }
      })
      .catch((err) => {
        if (!cancelled && !(err instanceof DOMException && err.name === 'AbortError')) {
          setIoStatus(err instanceof Error ? err.message : 'Failed to fetch bot move');
        }
      })
      .finally(() => {
        if (reqId === botReqIdRef.current) {
          setBotThinking(false);
        }
      });

    return () => {
      cancelled = true;
      controller.abort();
      window.clearTimeout(loadingTimer);
      botReqIdRef.current += 1;
      setBotThinking(false);
    };
  }, [playVsBot, botColor, botElo, game, history, manualOutcome, startFen, viewIndex]);

  const onSquareClick = ({ square }: { square: string }) => {
    if (selectedSquare && selectedSquare !== square) {
      const outcome = handleMoveOrPremove(selectedSquare, square);
      if (outcome !== 'invalid') return;
    }
    if (isGameEnded) {
      setSelectedSquare(null);
      return;
    }
    const board = new Chess(currentFen);
    const boardPiece = board.get(square as Square);
    const humanColor = botColor === 'w' ? 'b' : 'w';
    const canSelectForPremove = playVsBot && game.turn() === botColor && boardPiece?.color === humanColor;
    if (boardPiece && (boardPiece.color === board.turn() || canSelectForPremove)) {
      setSelectedSquare((prev) => (prev === square ? null : square));
    } else {
      setSelectedSquare(null);
      setPremove(null);
    }
  };

  const undoLastMove = () => {
    if (history.length === 0) return;
    const stepsBack = playVsBot && history.length >= 2 && game.turn() !== botColor ? 2 : 1;
    const nextHistory = history.slice(0, Math.max(0, history.length - stepsBack));
    const rebuilt = new Chess(startFen);
    for (const h of nextHistory) {
      rebuilt.move({
        from: h.uci.slice(0, 2),
        to: h.uci.slice(2, 4),
        promotion: h.uci[4] || undefined,
      });
    }
    setManualOutcome(null);
    setPremove(null);
    setGame(rebuilt);
    setHistory(nextHistory);
    setViewIndex(-1);
    setSelectedSquare(null);
  };

  const resetBoard = () => {
    const fresh = new Chess();
    setStartFen(fresh.fen());
    setPgnHeaders({});
    setGame(fresh);
    setHistory([]);
    setViewIndex(-1);
    setSelectedSquare(null);
    setPendingPromotion(null);
    setManualOutcome(null);
    setPremove(null);
    setIoStatus(null);
    if (timeControl !== 'untimed') {
      const ms = TIME_CONTROLS[timeControl].initialMs;
      setClocksMs({ w: ms, b: ms });
    }
  };

  const loadFen = () => {
    if (!fenInput.trim()) return;
    try {
      const loaded = new Chess(fenInput.trim());
      setStartFen(loaded.fen());
      setPgnHeaders({});
      setGame(loaded);
      setHistory([]);
      setViewIndex(-1);
      setSelectedSquare(null);
      setManualOutcome(null);
      setPremove(null);
      setIoStatus('Loaded custom FEN.');
    } catch {
      setIoStatus('Invalid FEN string.');
    }
  };

  const loadPgnIntoBoard = (rawPgn: string) => {
    if (!rawPgn.trim()) return;
    try {
      const parsed = new Chess();
      parsed.loadPgn(rawPgn.trim());
      const verboseMoves = parsed.history({ verbose: true });
      const rawHeaders = parsed.getHeaders();
      const preservedHeaders: Record<string, string> = {};
      for (const [k, v] of Object.entries(rawHeaders)) {
        if (v && k !== 'FEN' && k !== 'SetUp') {
          preservedHeaders[k] = v;
        }
      }
      const initialFen = rawHeaders.FEN || new Chess().fen();
      const replay = new Chess(initialFen);
      const entries: HistoryEntry[] = [];
      for (const mv of verboseMoves) {
        const applied = replay.move(mv);
        entries.push({
          fen: replay.fen(),
          san: applied.san,
          uci: applied.from + applied.to + (applied.promotion ?? ''),
          from: applied.from,
          to: applied.to,
          color: applied.color,
          isEnPassant: applied.flags.includes('e'),
        });
      }
      setStartFen(initialFen);
      setPgnHeaders(preservedHeaders);
      setGame(replay);
      setHistory(entries);
      setViewIndex(-1);
      setManualOutcome(null);
      setPremove(null);
      setSelectedSquare(null);
      setShowPgnLoader(false);
      setIoStatus(`Loaded PGN (${entries.length} plies).`);
    } catch {
      setIoStatus('Could not parse PGN.');
    }
  };

  const handlePgnFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        setPgnInput(reader.result);
        loadPgnIntoBoard(reader.result);
      }
    };
    reader.readAsText(file);
  };

  const fullPgnText = useMemo(() => {
    const b = new Chess(startFen);
    for (const [k, v] of Object.entries(pgnHeaders)) {
      b.setHeader(k, v);
    }
    for (const h of history) {
      try {
        b.move({
          from: h.uci.slice(0, 2),
          to: h.uci.slice(2, 4),
          promotion: h.uci[4] || undefined,
        });
      } catch {
        break;
      }
    }
    return b.pgn();
  }, [history, pgnHeaders, startFen]);

  const copyText = (kind: 'fen' | 'pgn') => {
    const text = kind === 'fen' ? currentFen : displayedBoard.pgn() || fullPgnText;
    navigator.clipboard.writeText(text).then(() => {
      setCopiedType(kind);
      setTimeout(() => setCopiedType(null), 1500);
    });
  };

  const arrows: Arrow[] = useMemo(() => {
    if (!showArrows || !liveEval.lines) return [];
    return liveEval.lines.slice(0, 3).map((line, i) => ({
      startSquare: line.uci.slice(0, 2),
      endSquare: line.uci.slice(2, 4),
      color: ARROW_COLORS[i] ?? ARROW_COLORS[2],
    }));
  }, [showArrows, liveEval.lines]);

  const handleCopyBoardPng = async () => {
    try {
      const blob = await renderBoardToPngBlob({
        fen: currentFen,
        orientation,
        theme: boardTheme,
        lastMove: displayedEntry ? { from: displayedEntry.from, to: displayedEntry.to } : null,
        arrows,
      });
      if (navigator.clipboard && 'write' in navigator.clipboard && typeof ClipboardItem !== 'undefined') {
        await navigator.clipboard.write([new ClipboardItem({ 'image/png': blob })]);
        setCopiedType('png');
        setIoStatus('Copied board PNG image to clipboard!');
        setTimeout(() => setCopiedType(null), 1800);
      } else {
        await handleDownloadBoardPng();
      }
    } catch {
      await handleDownloadBoardPng();
    }
  };

  const handleDownloadBoardPng = async () => {
    const blob = await renderBoardToPngBlob({
      fen: currentFen,
      orientation,
      theme: boardTheme,
      lastMove: displayedEntry ? { from: displayedEntry.from, to: displayedEntry.to } : null,
      arrows,
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `chessguard-board-move-${activeIdx + 1}.png`;
    a.click();
    URL.revokeObjectURL(url);
    setIoStatus('Saved board PNG image.');
  };

  const handleClaimOrAgreeDraw = () => {
    if (displayedBoard.isThreefoldRepetition()) {
      setManualOutcome('Draw by Threefold Repetition');
    } else if (displayedBoard.isDrawByFiftyMoves()) {
      setManualOutcome('Draw by 50-Move Rule');
    } else {
      setManualOutcome('Draw by Agreement');
    }
    playChessSound('gameover', muted);
  };

  const handleResign = () => {
    const loser = displayedBoard.turn() === 'w' ? 'White' : 'Black';
    const winner = loser === 'White' ? 'Black' : 'White';
    setManualOutcome(`${loser} resigned — ${winner} wins`);
    playChessSound('gameover', muted);
  };

  const squareStyles = useMemo(() => {
    const styles: Record<string, React.CSSProperties> = {};
    if (displayedEntry) {
      styles[displayedEntry.from] = { backgroundColor: 'rgba(255, 255, 0, 0.25)' };
      styles[displayedEntry.to] = { backgroundColor: 'rgba(255, 255, 0, 0.35)' };
    }
    // Red radial glow on checked King square
    const checkedKingSq = findCheckedKingSquare(currentFen);
    if (checkedKingSq) {
      styles[checkedKingSq] = {
        ...styles[checkedKingSq],
        backgroundImage:
          'radial-gradient(circle, rgba(239, 68, 68, 0.9) 0%, rgba(239, 68, 68, 0.45) 55%, transparent 75%)',
      };
    }
    // Tactical Vision: highlight undefended/hanging attacked pieces
    if (showHanging) {
      for (const hSq of findHangingSquares(currentFen)) {
        styles[hSq] = {
          ...styles[hSq],
          boxShadow: 'inset 0 0 0 3px rgba(249, 115, 22, 0.85)',
        };
      }
    }
    // Premove highlight
    if (premove) {
      styles[premove.from] = { backgroundColor: 'rgba(56, 189, 248, 0.42)' };
      styles[premove.to] = { backgroundColor: 'rgba(56, 189, 248, 0.55)' };
    }
    if (selectedSquare && !isGameEnded) {
      Object.assign(styles, getLegalMoveSquareStyles(currentFen, selectedSquare));
    }
    return styles;
  }, [currentFen, displayedEntry, isGameEnded, premove, selectedSquare, showHanging]);

  const material = useMemo(() => computeMaterialAndCaptures(currentFen), [currentFen]);

  const opening = useMemo(() => {
    const sans = history.slice(0, activeIdx + 1).map((h) => h.san);
    return detectOpening(sans);
  }, [activeIdx, history]);

  const liveAccuracySummary = useMemo(() => {
    const wLosses = history
      .filter((h) => h.color === 'w' && h.winProbLoss !== undefined)
      .map((h) => h.winProbLoss as number);
    const bLosses = history
      .filter((h) => h.color === 'b' && h.winProbLoss !== undefined)
      .map((h) => h.winProbLoss as number);
    if (wLosses.length === 0 && bLosses.length === 0) return null;
    return {
      whiteAcc: wLosses.length > 0 ? computeAccuracyFromLosses(wLosses) : null,
      blackAcc: bLosses.length > 0 ? computeAccuracyFromLosses(bLosses) : null,
      wCount: wLosses.length,
      bCount: bLosses.length,
    };
  }, [history]);

  const movePairs = useMemo(() => {
    const pairs: {
      moveNumber: number;
      white?: HistoryEntry;
      black?: HistoryEntry;
      wIdx: number;
      bIdx: number;
    }[] = [];
    for (let i = 0; i < history.length; i += 2) {
      pairs.push({
        moveNumber: Math.floor(i / 2) + 1,
        white: history[i],
        black: history[i + 1],
        wIdx: i,
        bIdx: i + 1,
      });
    }
    return pairs;
  }, [history]);

  const gameStatus = useMemo(() => {
    if (manualOutcome) return manualOutcome;
    if (displayedBoard.isCheckmate()) {
      return `Checkmate — ${displayedBoard.turn() === 'w' ? 'Black' : 'White'} wins!`;
    }
    if (displayedBoard.isThreefoldRepetition()) return 'Draw by Threefold Repetition';
    if (displayedBoard.isDrawByFiftyMoves()) return 'Draw by 50-Move Rule';
    if (displayedBoard.isInsufficientMaterial()) return 'Draw by Insufficient Material';
    if (displayedBoard.isStalemate()) return 'Draw by Stalemate';
    if (displayedBoard.isDraw()) return 'Draw';
    if (displayedBoard.inCheck()) {
      return `${displayedBoard.turn() === 'w' ? 'White' : 'Black'} is in check`;
    }
    return `${displayedBoard.turn() === 'w' ? 'White' : 'Black'} to move`;
  }, [displayedBoard, manualOutcome]);

  const themePalette = BOARD_THEMES[boardTheme];
  const topSide = orientation === 'white' ? 'black' : 'white';
  const bottomSide = orientation === 'white' ? 'white' : 'black';

  const renderPlayerBar = (side: 'white' | 'black') => {
    const isBotSide =
      playVsBot &&
      ((side === 'white' && botColor === 'w') || (side === 'black' && botColor === 'b'));
    const label = isBotSide ? `Stockfish (${botElo})` : side === 'white' ? 'White' : 'Black';
    const captured = side === 'white' ? material.whiteCaptured : material.blackCaptured;
    const lead =
      side === 'white'
        ? Math.max(0, material.whiteAdvantage)
        : Math.max(0, -material.whiteAdvantage);
    const sideTurnKey = side === 'white' ? 'w' : 'b';
    const isTurnActive = !isGameEnded && game.turn() === sideTurnKey && history.length > 0;
    const clockMs = clocksMs[sideTurnKey];

    return (
      <PlayerBar
        side={side}
        name={label}
        captured={captured}
        advantage={lead}
        clockLabel={timeControl !== 'untimed' ? formatClock(clockMs) : undefined}
        clockActive={isTurnActive}
        clockLow={clockMs <= 10_000 && history.length > 0}
        maxWidthClass="max-w-[490px]"
      />
    );
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
      {/* Left: Eval Bar + Player Bars + Chessboard */}
      <div className="lg:col-span-7 flex flex-col items-center">
        <div className="flex items-stretch gap-3 sm:gap-4 w-full justify-center">
          <EvalBar
            cpWhite={liveEval.cp_white}
            mateWhite={liveEval.mate_white}
            wdlWhite={liveEval.wdl_white}
            orientation={orientation}
          />
          <div className="flex flex-col items-center gap-2 w-full max-w-[490px]">
            {renderPlayerBar(topSide)}

            <div className="relative w-full aspect-square rounded-lg overflow-hidden shadow-2xl border border-stone-700/80">
              <Chessboard
                options={{
                  position: currentFen,
                  boardOrientation: orientation,
                  animationDurationInMs: 65,
                  arrows,
                  squareStyles,
                  allowDrawingArrows: true,
                  clearArrowsOnPositionChange: false,
                  darkSquareStyle: { backgroundColor: themePalette.dark },
                  lightSquareStyle: { backgroundColor: themePalette.light },
                  onPieceDrop: ({ sourceSquare, targetSquare }) =>
                    targetSquare ? handleMoveOrPremove(sourceSquare, targetSquare) === 'moved' : false,
                  onSquareClick,
                }}
              />

              {/* Promotion Chooser Overlay */}
              {pendingPromotion && (
                <div className="absolute inset-0 bg-black/60 backdrop-blur-[1px] flex items-center justify-center z-20">
                  <div className="bg-[#211f1c] border border-stone-700 rounded-xl p-4 shadow-2xl text-center">
                    <div className="text-xs font-semibold text-stone-300 mb-3">
                      Choose Promotion Piece
                    </div>
                    <div className="flex gap-2">
                      {(
                        [
                          { key: 'q', glyph: pendingPromotion.color === 'w' ? '♕' : '♛', label: 'Queen' },
                          { key: 'r', glyph: pendingPromotion.color === 'w' ? '♖' : '♜', label: 'Rook' },
                          { key: 'b', glyph: pendingPromotion.color === 'w' ? '♗' : '♝', label: 'Bishop' },
                          { key: 'n', glyph: pendingPromotion.color === 'w' ? '♘' : '♞', label: 'Knight' },
                        ] as const
                      ).map((opt) => (
                        <button
                          key={opt.key}
                          onClick={() => {
                            if (pendingPromotion.isPremove) {
                              setPremove({
                                from: pendingPromotion.from,
                                to: pendingPromotion.to,
                                promotion: opt.key,
                              });
                              setPendingPromotion(null);
                              setSelectedSquare(null);
                            } else {
                              executeMove(pendingPromotion.from, pendingPromotion.to, opt.key);
                            }
                          }}
                          className="w-14 h-14 rounded-lg bg-[#161512] hover:bg-emerald-600/30 border border-stone-700 hover:border-emerald-500 flex flex-col items-center justify-center cursor-pointer transition"
                          title={opt.label}
                        >
                          <span className="text-2xl leading-none">{opt.glyph}</span>
                          <span className="text-[10px] text-stone-400 mt-1">{opt.label}</span>
                        </button>
                      ))}
                    </div>
                    <button
                      onClick={() => setPendingPromotion(null)}
                      className="mt-3 text-[11px] text-stone-400 hover:text-stone-200 cursor-pointer"
                    >
                      Cancel
                    </button>
                  </div>
                </div>
              )}
            </div>

            {renderPlayerBar(bottomSide)}
          </div>
        </div>

        {/* Draw / Repetition / Premove Alerts */}
        {(repetitionCount >= 2 || halfMoveClock >= 20 || isGameEnded || premove) && (
          <div className="mt-3 w-full max-w-[540px] flex flex-wrap items-center justify-center gap-2 text-xs">
            {isGameEnded && (
              <>
                <span className="px-3 py-1 rounded-full bg-amber-500/20 border border-amber-500/40 text-amber-200 font-semibold">
                  {gameStatus}
                </span>
                {onSendToReview && history.length > 0 && (
                  <button
                    onClick={() => onSendToReview(fullPgnText)}
                    className="flex items-center gap-1 px-3 py-1 rounded-full bg-emerald-600 hover:bg-emerald-500 text-white font-semibold cursor-pointer shadow"
                  >
                    <Award className="w-3.5 h-3.5" /> Game Review
                  </button>
                )}
              </>
            )}
            {premove && (
              <span className="px-3 py-1 rounded-full bg-sky-500/15 border border-sky-500/40 text-sky-300">
                Premove queued: {premove.from} → {premove.to}
              </span>
            )}
            {!isGameEnded && repetitionCount === 2 && (
              <span className="px-3 py-1 rounded-full bg-amber-500/15 border border-amber-500/30 text-amber-300">
                Position repeated 2× (1 more triggers Threefold Repetition)
              </span>
            )}
            {!isGameEnded && halfMoveClock >= 20 && (
              <span className="px-3 py-1 rounded-full bg-stone-800 border border-stone-700 text-stone-300">
                50-Move Clock: {Math.floor(halfMoveClock / 2)} / 50 moves ({halfMoveClock} plies)
              </span>
            )}
          </div>
        )}

        {/* Navigation & Board Controls */}
        <div className="mt-3 flex flex-wrap items-center justify-center gap-1.5">
          <button
            onClick={() => setViewIndex(-2)}
            className="p-2 rounded-lg bg-[#262421] hover:bg-stone-700 border border-stone-700 text-stone-200 cursor-pointer"
            title="Start position (Home)"
            aria-label="Start position"
          >
            <ChevronFirst className="w-4 h-4" />
          </button>
          <button
            onClick={() =>
              setViewIndex((prev) => {
                if (history.length === 0) return -1;
                const cur = prev === -1 ? history.length - 1 : prev;
                return cur <= 0 ? -2 : cur - 1;
              })
            }
            className="p-2 rounded-lg bg-[#262421] hover:bg-stone-700 border border-stone-700 text-stone-200 cursor-pointer"
            title="Previous move (Left Arrow)"
            aria-label="Previous move"
          >
            <ChevronLeft className="w-4 h-4" />
          </button>
          <button
            onClick={() =>
              setViewIndex((prev) => {
                if (history.length === 0 || prev === -1) return -1;
                if (prev === -2) return 0;
                return prev + 1 >= history.length - 1 ? -1 : prev + 1;
              })
            }
            className="p-2 rounded-lg bg-[#262421] hover:bg-stone-700 border border-stone-700 text-stone-200 cursor-pointer"
            title="Next move (Right Arrow)"
            aria-label="Next move"
          >
            <ChevronRight className="w-4 h-4" />
          </button>
          <button
            onClick={() => setViewIndex(-1)}
            className="p-2 rounded-lg bg-[#262421] hover:bg-stone-700 border border-stone-700 text-stone-200 cursor-pointer"
            title="Latest move (End)"
            aria-label="Latest move"
          >
            <ChevronLast className="w-4 h-4" />
          </button>

          <div className="h-5 w-px bg-stone-700 mx-0.5" />

          <button
            onClick={undoLastMove}
            disabled={history.length === 0}
            className="flex items-center gap-1 px-2.5 py-2 rounded-lg bg-[#262421] hover:bg-stone-700 disabled:opacity-40 border border-stone-700 text-xs font-medium cursor-pointer"
            title="Undo last move"
          >
            <Undo2 className="w-3.5 h-3.5" /> Undo
          </button>
          <button
            onClick={() => setOrientation((o) => (o === 'white' ? 'black' : 'white'))}
            className="flex items-center gap-1 px-2.5 py-2 rounded-lg bg-[#262421] hover:bg-stone-700 border border-stone-700 text-xs font-medium cursor-pointer"
          >
            <FlipVertical className="w-3.5 h-3.5" /> Flip
          </button>
          <button
            onClick={() => setShowArrows((s) => !s)}
            className={`flex items-center gap-1 px-2.5 py-2 rounded-lg border text-xs font-medium cursor-pointer ${
              showArrows
                ? 'bg-emerald-600/20 border-emerald-500/60 text-emerald-300'
                : 'bg-[#262421] border-stone-700 text-stone-300'
            }`}
          >
            {showArrows ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
            Arrows
          </button>
          <button
            onClick={() => setShowHanging((h) => !h)}
            className={`flex items-center gap-1 px-2.5 py-2 rounded-lg border text-xs font-medium cursor-pointer ${
              showHanging
                ? 'bg-orange-500/20 border-orange-500/60 text-orange-300'
                : 'bg-[#262421] border-stone-700 text-stone-300'
            }`}
            title="Highlight undefended attacked pieces"
          >
            <Crosshair className="w-3.5 h-3.5" /> Tactics
          </button>
          <button
            onClick={handleClaimOrAgreeDraw}
            disabled={isGameEnded || history.length === 0}
            className="flex items-center gap-1 px-2.5 py-2 rounded-lg bg-[#262421] hover:bg-stone-700 disabled:opacity-40 border border-stone-700 text-xs font-medium cursor-pointer"
            title="Offer / Claim Draw"
          >
            <Handshake className="w-3.5 h-3.5" /> Draw
          </button>
          <button
            onClick={handleResign}
            disabled={isGameEnded || history.length === 0}
            className="flex items-center gap-1 px-2.5 py-2 rounded-lg bg-[#262421] hover:bg-red-500/20 disabled:opacity-40 border border-stone-700 text-xs font-medium cursor-pointer"
            title="Resign current side"
          >
            <Flag className="w-3.5 h-3.5" /> Resign
          </button>
          <button
            onClick={() => setMuted((m) => !m)}
            className="p-2 rounded-lg bg-[#262421] hover:bg-stone-700 border border-stone-700 text-stone-200 cursor-pointer"
            title={muted ? 'Unmute sounds' : 'Mute sounds'}
            aria-label={muted ? 'Unmute sounds' : 'Mute sounds'}
          >
            {muted ? <VolumeX className="w-3.5 h-3.5" /> : <Volume2 className="w-3.5 h-3.5" />}
          </button>
          <button
            onClick={resetBoard}
            className="flex items-center gap-1 px-2.5 py-2 rounded-lg bg-[#262421] hover:bg-stone-700 border border-stone-700 text-xs font-medium cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" /> Reset
          </button>
        </div>
      </div>

      {/* Right: Stockfish Live Suggestions + WDL + Play/Clocks/Themes + Move List */}
      <div className="lg:col-span-5 flex flex-col gap-4">
        {/* Live Engine Card */}
        <div className="rounded-xl bg-[#211f1c] border border-stone-800 p-4 shadow-lg">
          <div className="flex items-center justify-between mb-2">
            <div className="flex items-center gap-2">
              <Cpu className="w-4 h-4 text-emerald-400" />
              <h3 className="text-sm font-semibold text-stone-100">
                Stockfish Engine
              </h3>
              {liveEval.depth ? (
                <span className="text-[10px] font-mono text-stone-400 bg-[#161512] px-1.5 py-0.5 rounded border border-stone-800">
                  d{liveEval.depth}
                  {liveEval.nps ? ` • ${Math.round(liveEval.nps / 1000)}k nps` : ''}
                </span>
              ) : null}
            </div>
            <div className="flex items-center gap-2">
              {displayedEntry?.quality && (
                <span
                  className={`text-[10px] px-2 py-0.5 rounded-full border font-semibold ${
                    QUALITY_BADGE_STYLES[displayedEntry.quality]
                  }`}
                >
                  {displayedEntry.san}: {displayedEntry.quality}
                </span>
              )}
              <span
                className={`text-[11px] px-2 py-0.5 rounded-full font-medium ${
                  wsConnected
                    ? 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/30'
                    : 'bg-amber-500/15 text-amber-300 border border-amber-500/30'
                }`}
              >
                {wsConnected ? 'Live' : 'Connecting...'}
              </span>
            </div>
          </div>

          {/* MultiPV, Think Time & Auto-Queen Controls */}
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-[11px] text-stone-400 bg-[#181714] px-2.5 py-1.5 rounded-lg border border-stone-800">
            <div className="flex items-center gap-1.5">
              <span>Lines:</span>
              {[1, 2, 3, 4, 5].map((n) => (
                <button
                  key={n}
                  onClick={() => setMultipv(n)}
                  className={`px-1.5 py-0.5 rounded cursor-pointer ${
                    multipv === n ? 'bg-emerald-600 text-white font-semibold' : 'bg-stone-800 text-stone-300'
                  }`}
                >
                  {n}
                </button>
              ))}
            </div>
            <div className="flex items-center gap-1.5">
              <span>Think:</span>
              {[0.1, 0.25, 0.5].map((t) => (
                <button
                  key={t}
                  onClick={() => setEngineTime(t)}
                  className={`px-1.5 py-0.5 rounded cursor-pointer ${
                    engineTime === t ? 'bg-sky-600 text-white font-semibold' : 'bg-stone-800 text-stone-300'
                  }`}
                >
                  {t}s
                </button>
              ))}
            </div>
            <label className="inline-flex items-center gap-1 cursor-pointer">
              <input
                type="checkbox"
                checked={autoQueen}
                onChange={(e) => setAutoQueen(e.target.checked)}
                className="accent-emerald-500 w-3 h-3"
              />
              <span>Auto-Q</span>
            </label>
          </div>

          {/* Win / Draw / Loss Visual Horizontal Bar */}
          <div className="mb-3">
            <div className="flex justify-between text-xs text-stone-400 mb-1">
              <span>White Win {liveEval.wdl_white.win.toFixed(1)}%</span>
              <span>Draw {liveEval.wdl_white.draw.toFixed(1)}%</span>
              <span>Black Win {liveEval.wdl_white.loss.toFixed(1)}%</span>
            </div>
            <div className="h-2.5 w-full rounded-full overflow-hidden flex bg-stone-800">
              <div
                className="bg-stone-100 transition-all duration-300"
                style={{ width: `${liveEval.wdl_white.win}%` }}
              />
              <div
                className="bg-stone-500 transition-all duration-300"
                style={{ width: `${liveEval.wdl_white.draw}%` }}
              />
              <div
                className="bg-stone-950 transition-all duration-300"
                style={{ width: `${liveEval.wdl_white.loss}%` }}
              />
            </div>
          </div>

          {/* Top 3 Suggested Moves */}
          <div className="space-y-1.5">
            {liveEval.lines.length === 0 ? (
              <div className="text-xs text-stone-500 py-2">{gameStatus}</div>
            ) : (
              liveEval.lines.map((line, idx) => (
                <button
                  key={`${line.rank}-${line.uci}`}
                  onClick={() =>
                    executeMove(
                      line.uci.slice(0, 2),
                      line.uci.slice(2, 4),
                      line.uci[4] || 'q'
                    )
                  }
                  className="w-full text-left flex items-center gap-2.5 px-2.5 py-1.5 rounded-lg bg-[#191815] hover:bg-stone-800/80 border border-stone-800 transition cursor-pointer"
                >
                  <span
                    className={`w-12 text-center text-xs font-bold py-0.5 rounded ${
                      idx === 0
                        ? 'bg-emerald-500/20 text-emerald-300'
                        : idx === 1
                          ? 'bg-sky-500/20 text-sky-300'
                          : 'bg-amber-500/20 text-amber-300'
                    }`}
                  >
                    {formatEvalLabel(line.cp_white, line.mate_white)}
                  </span>
                  <span className="font-semibold text-sm text-stone-100 min-w-[44px]">
                    {line.san}
                  </span>
                  <span className="text-xs text-stone-400 truncate">
                    {line.pv_san?.slice(1, 5).join(' ')}
                  </span>
                </button>
              ))
            )}
          </div>
          <div className="mt-2.5 text-xs text-stone-400 flex justify-between">
            <span>{gameStatus}</span>
            {botThinking && <span className="text-amber-300">Bot thinking...</span>}
          </div>

          {/* Live CAPS Accuracy Pill */}
          {liveAccuracySummary && (
            <div className="mt-3 pt-2.5 border-t border-stone-800 flex items-center justify-between text-[11px]">
              <span className="text-stone-400">Live Game Accuracy:</span>
              <div className="flex gap-3">
                {liveAccuracySummary.whiteAcc !== null && (
                  <span className="text-stone-200">
                    White: <strong className="text-emerald-300">{liveAccuracySummary.whiteAcc}%</strong>
                  </span>
                )}
                {liveAccuracySummary.blackAcc !== null && (
                  <span className="text-stone-200">
                    Black: <strong className="text-sky-300">{liveAccuracySummary.blackAcc}%</strong>
                  </span>
                )}
              </div>
            </div>
          )}
        </div>

        {/* Play vs Bot, Time Control & Board Theme */}
        <div className="rounded-xl bg-[#211f1c] border border-stone-800 p-4 space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Bot className="w-4 h-4 text-sky-400" />
              <span className="text-sm font-semibold">Play vs. Stockfish</span>
            </div>
            <label className="inline-flex items-center gap-2 cursor-pointer text-xs">
              <input
                type="checkbox"
                checked={playVsBot}
                onChange={(e) => setPlayVsBot(e.target.checked)}
                className="accent-emerald-500 w-4 h-4"
              />
              <span>{playVsBot ? 'Active' : 'Off (Analysis)'}</span>
            </label>
          </div>

          {playVsBot && (
            <div className="pt-2 border-t border-stone-800 flex flex-wrap items-center justify-between gap-3 text-xs">
              <div className="flex items-center gap-2 flex-1 min-w-[160px]">
                <span className="text-stone-400">Elo: {botElo}</span>
                <input
                  type="range"
                  min={800}
                  max={2600}
                  step={100}
                  value={botElo}
                  onChange={(e) => setBotElo(Number(e.target.value))}
                  className="flex-1 accent-emerald-500"
                />
              </div>
              <div className="flex items-center gap-1">
                <span className="text-stone-400 mr-1">You:</span>
                <button
                  onClick={() => {
                    setBotColor('b');
                    setOrientation('white');
                  }}
                  className={`px-2 py-1 rounded cursor-pointer ${
                    botColor === 'b'
                      ? 'bg-stone-100 text-stone-900 font-semibold'
                      : 'bg-stone-800 text-stone-300'
                  }`}
                >
                  White
                </button>
                <button
                  onClick={() => {
                    setBotColor('w');
                    setOrientation('black');
                  }}
                  className={`px-2 py-1 rounded cursor-pointer ${
                    botColor === 'w'
                      ? 'bg-stone-950 border border-stone-600 text-stone-100 font-semibold'
                      : 'bg-stone-800 text-stone-300'
                  }`}
                >
                  Black
                </button>
              </div>
            </div>
          )}

          {/* Clock + Theme Bar */}
          <div className="pt-2 border-t border-stone-800 flex flex-wrap items-center justify-between gap-2 text-[11px]">
            <div className="flex items-center gap-1">
              <Clock className="w-3.5 h-3.5 text-stone-400 mr-0.5" />
              {(Object.keys(TIME_CONTROLS) as TimeControlKey[]).map((key) => (
                <button
                  key={key}
                  onClick={() => selectTimeControl(key)}
                  className={`px-2 py-1 rounded cursor-pointer ${
                    timeControl === key
                      ? 'bg-emerald-600/25 border border-emerald-500/50 text-emerald-300 font-semibold'
                      : 'bg-stone-800 text-stone-400 hover:text-stone-200'
                  }`}
                >
                  {TIME_CONTROLS[key].label}
                </button>
              ))}
            </div>
            <div className="flex items-center gap-1">
              <Palette className="w-3.5 h-3.5 text-stone-400 mr-0.5" />
              {(Object.keys(BOARD_THEMES) as BoardThemeKey[]).map((tk) => (
                <button
                  key={tk}
                  onClick={() => setBoardTheme(tk)}
                  className={`px-2 py-1 rounded cursor-pointer ${
                    boardTheme === tk
                      ? 'bg-sky-500/20 border border-sky-500/50 text-sky-300 font-semibold'
                      : 'bg-stone-800 text-stone-400 hover:text-stone-200'
                  }`}
                >
                  {BOARD_THEMES[tk].label}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Move History & Copy / Import PGN, FEN, PNG */}
        <div className="rounded-xl bg-[#211f1c] border border-stone-800 p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-400">
                Move List & Export
              </h3>
              {opening && (
                <div className="flex items-center gap-1 text-[11px] text-emerald-300 mt-0.5">
                  <BookOpen className="w-3 h-3" />
                  <span>
                    {opening.eco} • {opening.name}
                  </span>
                </div>
              )}
            </div>
            <div className="flex flex-wrap gap-1.5">
              <button
                onClick={() => copyText('fen')}
                className="flex items-center gap-1 px-2 py-1 rounded bg-stone-800 hover:bg-stone-700 text-[11px] text-stone-300 cursor-pointer"
                title="Copy current FEN"
              >
                {copiedType === 'fen' ? (
                  <Check className="w-3 h-3 text-emerald-400" />
                ) : (
                  <Copy className="w-3 h-3" />
                )}
                FEN
              </button>
              <button
                onClick={() => copyText('pgn')}
                disabled={history.length === 0}
                className="flex items-center gap-1 px-2 py-1 rounded bg-stone-800 hover:bg-stone-700 disabled:opacity-40 text-[11px] text-stone-300 cursor-pointer"
                title="Copy game PGN"
              >
                {copiedType === 'pgn' ? (
                  <Check className="w-3 h-3 text-emerald-400" />
                ) : (
                  <Copy className="w-3 h-3" />
                )}
                PGN
              </button>
              <button
                onClick={handleCopyBoardPng}
                className="flex items-center gap-1 px-2 py-1 rounded bg-stone-800 hover:bg-stone-700 text-[11px] text-stone-300 cursor-pointer"
                title="Copy board screenshot as PNG"
              >
                {copiedType === 'png' ? (
                  <Check className="w-3 h-3 text-emerald-400" />
                ) : (
                  <Camera className="w-3 h-3" />
                )}
                Copy PNG
              </button>
              <button
                onClick={handleDownloadBoardPng}
                className="flex items-center gap-1 px-2 py-1 rounded bg-stone-800 hover:bg-stone-700 text-[11px] text-stone-300 cursor-pointer"
                title="Download board PNG image"
              >
                <Download className="w-3 h-3" /> PNG
              </button>
            </div>
          </div>

          <div className="max-h-44 overflow-y-auto text-sm space-y-1 pr-1">
            {movePairs.length === 0 ? (
              <p className="text-xs text-stone-500 py-2">
                Click or drag pieces on the board (or click a suggested move above) to start analyzing.
              </p>
            ) : (
              movePairs.map((pair) => (
                <div key={pair.moveNumber} className="grid grid-cols-12 gap-1 items-center">
                  <span className="col-span-2 text-xs text-stone-500">{pair.moveNumber}.</span>
                  <button
                    onClick={() => setViewIndex(pair.wIdx)}
                    className={`col-span-5 text-left px-2 py-1 rounded text-xs font-medium cursor-pointer flex items-center justify-between ${
                      activeIdx === pair.wIdx
                        ? 'bg-emerald-600/30 text-emerald-200'
                        : 'hover:bg-stone-800 text-stone-200'
                    }`}
                  >
                    <span>
                      {pair.white?.san}
                      {pair.white?.isEnPassant && (
                        <span className="ml-1 text-[9px] text-amber-300">e.p.</span>
                      )}
                    </span>
                    {pair.white?.quality && (
                      <span className="text-[9px] text-stone-400">{pair.white.quality}</span>
                    )}
                  </button>
                  {pair.black && (
                    <button
                      onClick={() => setViewIndex(pair.bIdx)}
                      className={`col-span-5 text-left px-2 py-1 rounded text-xs font-medium cursor-pointer flex items-center justify-between ${
                        activeIdx === pair.bIdx
                          ? 'bg-emerald-600/30 text-emerald-200'
                          : 'hover:bg-stone-800 text-stone-200'
                      }`}
                    >
                      <span>
                        {pair.black.san}
                        {pair.black.isEnPassant && (
                          <span className="ml-1 text-[9px] text-amber-300">e.p.</span>
                        )}
                      </span>
                      {pair.black.quality && (
                        <span className="text-[9px] text-stone-400">{pair.black.quality}</span>
                      )}
                    </button>
                  )}
                </div>
              ))
            )}
          </div>

          <div className="pt-2 border-t border-stone-800 space-y-2">
            <div className="flex gap-2">
              <input
                type="text"
                value={fenInput}
                onChange={(e) => setFenInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    e.preventDefault();
                    loadFen();
                  }
                }}
                placeholder="Load custom FEN..."
                aria-label="Custom FEN input"
                className="flex-1 bg-[#161512] border border-stone-700 rounded-lg px-2.5 py-1.5 text-xs text-stone-200 focus:outline-none focus:border-emerald-500"
              />
              <button
                onClick={loadFen}
                className="px-3 py-1.5 rounded-lg bg-stone-800 hover:bg-stone-700 text-xs font-medium cursor-pointer"
              >
                Load FEN
              </button>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <button
                  onClick={() => setShowPgnLoader((s) => !s)}
                  className="px-2.5 py-1 rounded-lg bg-stone-800 hover:bg-stone-700 text-[11px] font-medium text-stone-200 cursor-pointer"
                >
                  {showPgnLoader ? 'Hide PGN Import' : 'Paste / Load PGN'}
                </button>
                <label className="flex items-center gap-1 px-2.5 py-1 rounded-lg bg-stone-800 hover:bg-stone-700 text-[11px] font-medium text-stone-200 cursor-pointer">
                  <Upload className="w-3 h-3" /> .pgn
                  <input
                    type="file"
                    accept=".pgn,.txt"
                    onChange={handlePgnFileUpload}
                    className="hidden"
                  />
                </label>
              </div>
              <div className="flex flex-wrap items-center gap-1.5">
                {onSendToReview && history.length > 0 && (
                  <button
                    onClick={() => onSendToReview(fullPgnText)}
                    className="flex items-center gap-1 px-2.5 py-1 rounded-lg bg-sky-600/20 hover:bg-sky-600/30 border border-sky-500/40 text-[11px] font-medium text-sky-300 cursor-pointer"
                  >
                    <Award className="w-3 h-3" /> Game Review
                  </button>
                )}
                {onSendToDetector && history.length > 0 && (
                  <button
                    onClick={() => onSendToDetector(fullPgnText)}
                    className="flex items-center gap-1 px-2.5 py-1 rounded-lg bg-emerald-600/20 hover:bg-emerald-600/30 border border-emerald-500/40 text-[11px] font-medium text-emerald-300 cursor-pointer"
                  >
                    <ShieldCheck className="w-3 h-3" /> Check Cheating
                  </button>
                )}
              </div>
            </div>

            {showPgnLoader && (
              <div className="space-y-1.5">
                <textarea
                  rows={3}
                  value={pgnInput}
                  onChange={(e) => setPgnInput(e.target.value)}
                  placeholder="Paste PGN moves here (e.g. 1. e4 e5 2. Nf3 Nc6 ...)"
                  className="w-full rounded-lg bg-[#161512] border border-stone-700 p-2 text-xs font-mono text-stone-200 focus:outline-none focus:border-emerald-500"
                />
                <button
                  onClick={() => loadPgnIntoBoard(pgnInput)}
                  className="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white cursor-pointer"
                >
                  Load PGN onto Board
                </button>
              </div>
            )}

            {ioStatus && <div className="text-[11px] text-stone-400">{ioStatus}</div>}
          </div>
        </div>
      </div>
    </div>
  );
};
