import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Chess, Move } from 'chess.js';
import { Chessboard } from 'react-chessboard';
import type { Arrow } from 'react-chessboard';
import {
  Bot,
  ChevronFirst,
  ChevronLast,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Eye,
  EyeOff,
  FlipVertical,
  RotateCcw,
} from 'lucide-react';
import { EvalBar, formatEvalLabel } from './EvalBar';
import type { LiveEvalPayload } from '../types';

const ARROW_COLORS = [
  'rgba(16, 185, 129, 0.88)', // #1 Emerald
  'rgba(56, 189, 248, 0.72)', // #2 Sky
  'rgba(251, 191, 36, 0.65)', // #3 Amber
];

interface HistoryEntry {
  fen: string;
  san: string;
  from: string;
  to: string;
}

export const LiveBoardTab: React.FC = () => {
  const [game, setGame] = useState<Chess>(() => new Chess());
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [viewIndex, setViewIndex] = useState<number>(-1); // -1 means live latest
  const [orientation, setOrientation] = useState<'white' | 'black'>('white');
  const [showArrows, setShowArrows] = useState<boolean>(true);
  const [playVsBot, setPlayVsBot] = useState<boolean>(false);
  const [botElo, setBotElo] = useState<number>(1500);
  const [botColor, setBotColor] = useState<'w' | 'b'>('b');
  const [botThinking, setBotThinking] = useState<boolean>(false);
  const [selectedSquare, setSelectedSquare] = useState<string | null>(null);
  const [fenInput, setFenInput] = useState<string>('');
  const [wsConnected, setWsConnected] = useState<boolean>(false);
  const [liveEval, setLiveEval] = useState<LiveEvalPayload>({
    fen: new Chess().fen(),
    turn: 'white',
    cp_white: 20,
    mate_white: null,
    wdl_white: { win: 34, draw: 48, loss: 18 },
    lines: [],
  });

  const wsRef = useRef<WebSocket | null>(null);

  const displayedEntry = useMemo(() => {
    if (history.length === 0) return null;
    if (viewIndex === -1 || viewIndex >= history.length) return history[history.length - 1];
    if (viewIndex < -1) return null;
    return history[viewIndex];
  }, [history, viewIndex]);

  const currentFen = useMemo(() => {
    if (history.length === 0 || viewIndex === -2) return new Chess().fen();
    if (viewIndex === -1 || viewIndex >= history.length) return game.fen();
    return history[viewIndex]?.fen ?? game.fen();
  }, [game, history, viewIndex]);

  // Connect WebSocket for real-time Stockfish suggestions & WDL
  useEffect(() => {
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
        ws.send(JSON.stringify({ fen: currentFen, multipv: 3, time_limit: 0.25 }));
      };

      ws.onmessage = (evt) => {
        try {
          const payload: LiveEvalPayload = JSON.parse(evt.data);
          if (!payload.error) {
            setLiveEval(payload);
          }
        } catch {
          // ignore malformed messages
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

  // Send updated FEN whenever board position changes
  useEffect(() => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ fen: currentFen, multipv: 3, time_limit: 0.25 }));
    }
  }, [currentFen]);

  // Trigger Stockfish bot move when playing vs bot
  useEffect(() => {
    if (!playVsBot) return;
    if (viewIndex !== -1) return;
    if (game.isGameOver()) return;
    if (game.turn() !== botColor) return;

    let cancelled = false;
    setBotThinking(true);
    fetch('/api/play-bot-move', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ fen: game.fen(), elo: botElo, time_limit: 0.25 }),
    })
      .then((r) => r.json())
      .then((data) => {
        if (cancelled || !data.move) return;
        const next = new Chess(game.fen());
        const mv = next.move({
          from: data.move.uci.slice(0, 2),
          to: data.move.uci.slice(2, 4),
          promotion: data.move.uci[4] || 'q',
        });
        if (mv) {
          setGame(next);
          setHistory((prev) => [
            ...prev,
            { fen: next.fen(), san: mv.san, from: mv.from, to: mv.to },
          ]);
        }
      })
      .catch(() => {})
      .finally(() => {
        if (!cancelled) setBotThinking(false);
      });

    return () => {
      cancelled = true;
    };
  }, [playVsBot, botColor, botElo, game, viewIndex]);

  const tryMove = useCallback(
    (sourceSquare: string, targetSquare: string): boolean => {
      if (viewIndex !== -1 && viewIndex !== history.length - 1) {
        return false;
      }
      if (playVsBot && game.turn() === botColor) {
        return false;
      }

      const next = new Chess(game.fen());
      let mv: Move | null = null;
      try {
        mv = next.move({ from: sourceSquare, to: targetSquare, promotion: 'q' });
      } catch {
        return false;
      }
      if (!mv) return false;

      setGame(next);
      setHistory((prev) => [
        ...prev,
        { fen: next.fen(), san: mv.san, from: mv.from, to: mv.to },
      ]);
      setViewIndex(-1);
      setSelectedSquare(null);
      return true;
    },
    [game, history.length, playVsBot, botColor, viewIndex]
  );

  const onSquareClick = ({ square }: { square: string }) => {
    if (selectedSquare && selectedSquare !== square) {
      const moved = tryMove(selectedSquare, square);
      if (moved) return;
    }
    const boardPiece = new Chess(currentFen).get(square as never);
    if (boardPiece) {
      setSelectedSquare(square);
    } else {
      setSelectedSquare(null);
    }
  };

  const resetBoard = () => {
    const fresh = new Chess();
    setGame(fresh);
    setHistory([]);
    setViewIndex(-1);
    setSelectedSquare(null);
  };

  const loadFen = () => {
    if (!fenInput.trim()) return;
    try {
      const loaded = new Chess(fenInput.trim());
      setGame(loaded);
      setHistory([]);
      setViewIndex(-1);
      setSelectedSquare(null);
    } catch {
      alert('Invalid FEN string.');
    }
  };

  const arrows: Arrow[] = useMemo(() => {
    if (!showArrows || !liveEval.lines) return [];
    return liveEval.lines.slice(0, 3).map((line, i) => ({
      startSquare: line.uci.slice(0, 2),
      endSquare: line.uci.slice(2, 4),
      color: ARROW_COLORS[i] ?? ARROW_COLORS[2],
    }));
  }, [showArrows, liveEval.lines]);

  const squareStyles = useMemo(() => {
    const styles: Record<string, React.CSSProperties> = {};
    if (displayedEntry) {
      styles[displayedEntry.from] = { backgroundColor: 'rgba(255, 255, 0, 0.25)' };
      styles[displayedEntry.to] = { backgroundColor: 'rgba(255, 255, 0, 0.35)' };
    }
    if (selectedSquare) {
      styles[selectedSquare] = { backgroundColor: 'rgba(16, 185, 129, 0.4)' };
    }
    return styles;
  }, [displayedEntry, selectedSquare]);

  // Group history into move pairs for clean display
  const movePairs = useMemo(() => {
    const pairs: { moveNumber: number; white?: HistoryEntry; black?: HistoryEntry; wIdx: number; bIdx: number }[] = [];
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
    const b = new Chess(currentFen);
    if (b.isCheckmate()) return `Checkmate — ${b.turn() === 'w' ? 'Black' : 'White'} wins!`;
    if (b.isStalemate()) return 'Draw by stalemate';
    if (b.isDraw()) return 'Draw';
    if (b.inCheck()) return `${b.turn() === 'w' ? 'White' : 'Black'} is in check`;
    return `${b.turn() === 'w' ? 'White' : 'Black'} to move`;
  }, [currentFen]);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
      {/* Left: Eval Bar + Chessboard */}
      <div className="lg:col-span-7 flex flex-col items-center">
        <div className="flex items-start gap-3 sm:gap-4 w-full justify-center">
          <EvalBar
            cpWhite={liveEval.cp_white}
            mateWhite={liveEval.mate_white}
            wdlWhite={liveEval.wdl_white}
            orientation={orientation}
          />
          <div className="w-full max-w-[490px] aspect-square rounded-lg overflow-hidden shadow-2xl border border-stone-700/80">
            <Chessboard
              options={{
                position: currentFen,
                boardOrientation: orientation,
                arrows,
                squareStyles,
                allowDrawingArrows: true,
                clearArrowsOnPositionChange: false,
                darkSquareStyle: { backgroundColor: '#739552' },
                lightSquareStyle: { backgroundColor: '#ebecd0' },
                onPieceDrop: ({ sourceSquare, targetSquare }) =>
                  targetSquare ? tryMove(sourceSquare, targetSquare) : false,
                onSquareClick,
              }}
            />
          </div>
        </div>

        {/* Navigation & Board Controls */}
        <div className="mt-4 flex flex-wrap items-center justify-center gap-2">
          <button
            onClick={() => setViewIndex(-2)}
            className="p-2 rounded-lg bg-[#262421] hover:bg-stone-700 border border-stone-700 text-stone-200 cursor-pointer"
            title="Start position"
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
            title="Previous move"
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
            title="Next move"
          >
            <ChevronRight className="w-4 h-4" />
          </button>
          <button
            onClick={() => setViewIndex(-1)}
            className="p-2 rounded-lg bg-[#262421] hover:bg-stone-700 border border-stone-700 text-stone-200 cursor-pointer"
            title="Latest move"
          >
            <ChevronLast className="w-4 h-4" />
          </button>

          <div className="h-5 w-px bg-stone-700 mx-1" />

          <button
            onClick={() => setOrientation((o) => (o === 'white' ? 'black' : 'white'))}
            className="flex items-center gap-1.5 px-3 py-2 rounded-lg bg-[#262421] hover:bg-stone-700 border border-stone-700 text-xs font-medium cursor-pointer"
          >
            <FlipVertical className="w-3.5 h-3.5" /> Flip
          </button>
          <button
            onClick={() => setShowArrows((s) => !s)}
            className={`flex items-center gap-1.5 px-3 py-2 rounded-lg border text-xs font-medium cursor-pointer ${
              showArrows
                ? 'bg-emerald-600/20 border-emerald-500/60 text-emerald-300'
                : 'bg-[#262421] border-stone-700 text-stone-300'
            }`}
          >
            {showArrows ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
            Best Arrows
          </button>
          <button
            onClick={resetBoard}
            className="flex items-center gap-1.5 px-3 py-2 rounded-lg bg-[#262421] hover:bg-stone-700 border border-stone-700 text-xs font-medium cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" /> Reset
          </button>
        </div>
      </div>

      {/* Right: Stockfish Live Suggestions + WDL + Play vs Bot + Move List */}
      <div className="lg:col-span-5 flex flex-col gap-4">
        {/* Live Engine Card */}
        <div className="rounded-xl bg-[#211f1c] border border-stone-800 p-4 shadow-lg">
          <div className="flex items-center justify-between mb-3">
            <div className="flex items-center gap-2">
              <Cpu className="w-4 h-4 text-emerald-400" />
              <h3 className="text-sm font-semibold text-stone-100">
                Stockfish Real-Time Engine
              </h3>
            </div>
            <span
              className={`text-[11px] px-2 py-0.5 rounded-full font-medium ${
                wsConnected
                  ? 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/30'
                  : 'bg-amber-500/15 text-amber-300 border border-amber-500/30'
              }`}
            >
              {wsConnected ? 'Live WebSocket' : 'Connecting...'}
            </span>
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
              <div className="text-xs text-stone-500 py-2">
                {gameStatus}
              </div>
            ) : (
              liveEval.lines.map((line, idx) => (
                <button
                  key={`${line.rank}-${line.uci}`}
                  onClick={() => tryMove(line.uci.slice(0, 2), line.uci.slice(2, 4))}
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
        </div>

        {/* Play vs Bot Controls */}
        <div className="rounded-xl bg-[#211f1c] border border-stone-800 p-4">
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
              <span>{playVsBot ? 'Active' : 'Off (Analysis Mode)'}</span>
            </label>
          </div>
          {playVsBot && (
            <div className="mt-3 pt-3 border-t border-stone-800 flex flex-wrap items-center justify-between gap-3 text-xs">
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
                <span className="text-stone-400 mr-1">You play:</span>
                <button
                  onClick={() => {
                    setBotColor('b');
                    setOrientation('white');
                  }}
                  className={`px-2 py-1 rounded cursor-pointer ${
                    botColor === 'b' ? 'bg-stone-100 text-stone-900 font-semibold' : 'bg-stone-800 text-stone-300'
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
                    botColor === 'w' ? 'bg-stone-950 border border-stone-600 text-stone-100 font-semibold' : 'bg-stone-800 text-stone-300'
                  }`}
                >
                  Black
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Move History & FEN Loader */}
        <div className="rounded-xl bg-[#211f1c] border border-stone-800 p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-stone-400 mb-2">
            Move List
          </h3>
          <div className="max-h-48 overflow-y-auto text-sm space-y-1 pr-1">
            {movePairs.length === 0 ? (
              <p className="text-xs text-stone-500 py-2">
                Drag and drop pieces on the board (or click a suggested move above) to start analyzing.
              </p>
            ) : (
              movePairs.map((pair) => (
                <div key={pair.moveNumber} className="grid grid-cols-12 gap-1 items-center">
                  <span className="col-span-2 text-xs text-stone-500">{pair.moveNumber}.</span>
                  <button
                    onClick={() => setViewIndex(pair.wIdx)}
                    className={`col-span-5 text-left px-2 py-1 rounded text-xs font-medium cursor-pointer ${
                      (viewIndex === -1 ? history.length - 1 : viewIndex) === pair.wIdx
                        ? 'bg-emerald-600/30 text-emerald-200'
                        : 'hover:bg-stone-800 text-stone-200'
                    }`}
                  >
                    {pair.white?.san}
                  </button>
                  {pair.black && (
                    <button
                      onClick={() => setViewIndex(pair.bIdx)}
                      className={`col-span-5 text-left px-2 py-1 rounded text-xs font-medium cursor-pointer ${
                        (viewIndex === -1 ? history.length - 1 : viewIndex) === pair.bIdx
                          ? 'bg-emerald-600/30 text-emerald-200'
                          : 'hover:bg-stone-800 text-stone-200'
                      }`}
                    >
                      {pair.black.san}
                    </button>
                  )}
                </div>
              ))
            )}
          </div>

          <div className="mt-3 pt-3 border-t border-stone-800 flex gap-2">
            <input
              type="text"
              value={fenInput}
              onChange={(e) => setFenInput(e.target.value)}
              placeholder="Load custom FEN..."
              className="flex-1 bg-[#161512] border border-stone-700 rounded-lg px-2.5 py-1.5 text-xs text-stone-200 focus:outline-none focus:border-emerald-500"
            />
            <button
              onClick={loadFen}
              className="px-3 py-1.5 rounded-lg bg-stone-800 hover:bg-stone-700 text-xs font-medium cursor-pointer"
            >
              Load FEN
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
