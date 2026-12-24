import { Chess } from 'chess.js';
import type { Square } from 'chess.js';

export type SoundKind = 'move' | 'capture' | 'check' | 'castle' | 'gameover';

let audioCtx: AudioContext | null = null;

function getAudioContext(): AudioContext | null {
  if (typeof window === 'undefined') return null;
  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  if (!AudioCtx) return null;
  if (!audioCtx) {
    audioCtx = new AudioCtx();
  }
  if (audioCtx.state === 'suspended') {
    audioCtx.resume().catch(() => {});
  }
  return audioCtx;
}

export function playChessSound(kind: SoundKind, muted = false): void {
  if (muted) return;
  const ctx = getAudioContext();
  if (!ctx) return;

  const now = ctx.currentTime;
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.connect(gain);
  gain.connect(ctx.destination);

  if (kind === 'capture') {
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(320, now);
    osc.frequency.exponentialRampToValueAtTime(110, now + 0.09);
    gain.gain.setValueAtTime(0.18, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.1);
    osc.start(now);
    osc.stop(now + 0.1);
  } else if (kind === 'check') {
    osc.type = 'sine';
    osc.frequency.setValueAtTime(520, now);
    osc.frequency.exponentialRampToValueAtTime(660, now + 0.12);
    gain.gain.setValueAtTime(0.14, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.14);
    osc.start(now);
    osc.stop(now + 0.14);
  } else if (kind === 'gameover') {
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(440, now);
    osc.frequency.setValueAtTime(554, now + 0.09);
    osc.frequency.setValueAtTime(659, now + 0.18);
    gain.gain.setValueAtTime(0.14, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.34);
    osc.start(now);
    osc.stop(now + 0.35);
  } else if (kind === 'castle') {
    osc.type = 'sine';
    osc.frequency.setValueAtTime(240, now);
    osc.frequency.setValueAtTime(300, now + 0.05);
    gain.gain.setValueAtTime(0.14, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.12);
    osc.start(now);
    osc.stop(now + 0.12);
  } else {
    osc.type = 'sine';
    osc.frequency.setValueAtTime(220, now);
    osc.frequency.exponentialRampToValueAtTime(140, now + 0.06);
    gain.gain.setValueAtTime(0.14, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.07);
    osc.start(now);
    osc.stop(now + 0.07);
  }
}

export interface MaterialSummary {
  whiteCaptured: string[]; // Black pieces captured by White
  blackCaptured: string[]; // White pieces captured by Black
  whiteAdvantage: number; // >0 if White up material, <0 if Black up material
}

const STARTING_COUNTS: Record<'p' | 'n' | 'b' | 'r' | 'q', number> = {
  p: 8,
  n: 2,
  b: 2,
  r: 2,
  q: 1,
};

const PIECE_VALUES: Record<'p' | 'n' | 'b' | 'r' | 'q', number> = {
  q: 9,
  r: 5,
  b: 3,
  n: 3,
  p: 1,
};

const CAPTURE_GLYPHS_BLACK: Record<'p' | 'n' | 'b' | 'r' | 'q', string> = {
  q: '♛',
  r: '♜',
  b: '♝',
  n: '♞',
  p: '♟',
};

const CAPTURE_GLYPHS_WHITE: Record<'p' | 'n' | 'b' | 'r' | 'q', string> = {
  q: '♕',
  r: '♖',
  b: '♗',
  n: '♘',
  p: '♙',
};

export function computeMaterialAndCaptures(fen: string): MaterialSummary {
  const chess = new Chess(fen);
  const board = chess.board();
  const wCounts = { p: 0, n: 0, b: 0, r: 0, q: 0 };
  const bCounts = { p: 0, n: 0, b: 0, r: 0, q: 0 };

  for (const row of board) {
    for (const sq of row) {
      if (!sq || sq.type === 'k') continue;
      if (sq.color === 'w') {
        wCounts[sq.type] += 1;
      } else {
        bCounts[sq.type] += 1;
      }
    }
  }

  const order: ('q' | 'r' | 'b' | 'n' | 'p')[] = ['q', 'r', 'b', 'n', 'p'];
  const whiteCaptured: string[] = [];
  const blackCaptured: string[] = [];
  let wMat = 0;
  let bMat = 0;

  for (const pt of order) {
    wMat += wCounts[pt] * PIECE_VALUES[pt];
    bMat += bCounts[pt] * PIECE_VALUES[pt];
    const lostByBlack = Math.max(0, STARTING_COUNTS[pt] - bCounts[pt]);
    const lostByWhite = Math.max(0, STARTING_COUNTS[pt] - wCounts[pt]);
    for (let i = 0; i < lostByBlack; i++) whiteCaptured.push(CAPTURE_GLYPHS_BLACK[pt]);
    for (let i = 0; i < lostByWhite; i++) blackCaptured.push(CAPTURE_GLYPHS_WHITE[pt]);
  }

  return {
    whiteCaptured,
    blackCaptured,
    whiteAdvantage: wMat - bMat,
  };
}

export type MoveQuality = 'Best' | 'Excellent' | 'Good' | 'Inaccuracy' | 'Mistake' | 'Blunder';

export function classifyWinDrop(winProbLoss: number, isTop1: boolean): MoveQuality {
  if (isTop1 || winProbLoss <= 0.005) return 'Best';
  if (winProbLoss <= 0.02) return 'Excellent';
  if (winProbLoss <= 0.05) return 'Good';
  if (winProbLoss <= 0.1) return 'Inaccuracy';
  if (winProbLoss <= 0.2) return 'Mistake';
  return 'Blunder';
}

export const QUALITY_BADGE_STYLES: Record<MoveQuality, string> = {
  Best: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40',
  Excellent: 'bg-green-500/20 text-green-300 border-green-500/40',
  Good: 'bg-lime-500/20 text-lime-300 border-lime-500/40',
  Inaccuracy: 'bg-yellow-500/20 text-yellow-300 border-yellow-500/40',
  Mistake: 'bg-orange-500/20 text-orange-300 border-orange-500/40',
  Blunder: 'bg-red-500/20 text-red-300 border-red-500/40',
};

export type BoardThemeKey = 'green' | 'wood' | 'slate';

export const BOARD_THEMES: Record<
  BoardThemeKey,
  { label: string; light: string; dark: string }
> = {
  green: { label: 'Green', light: '#ebecd0', dark: '#739552' },
  wood: { label: 'Wood', light: '#f0d9b5', dark: '#b58863' },
  slate: { label: 'Slate', light: '#dee3e6', dark: '#6d8a9e' },
};

/** Find the square of the side-to-move's King if currently in check, else null. */
export function findCheckedKingSquare(fen: string): string | null {
  try {
    const chess = new Chess(fen);
    if (!chess.inCheck()) return null;
    const turn = chess.turn();
    const board = chess.board();
    const files = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'];
    for (let r = 0; r < 8; r++) {
      for (let f = 0; f < 8; f++) {
        const sq = board[r][f];
        if (sq && sq.type === 'k' && sq.color === turn) {
          return `${files[f]}${8 - r}`;
        }
      }
    }
    return null;
  } catch {
    return null;
  }
}

export function findHangingSquares(fen: string): string[] {
  try {
    const chess = new Chess(fen);
    const board = chess.board();
    const files = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'];
    const hanging: string[] = [];

    for (let r = 0; r < 8; r++) {
      for (let f = 0; f < 8; f++) {
        const piece = board[r][f];
        if (!piece || piece.type === 'k') continue;
        const sq = `${files[f]}${8 - r}` as Square;
        const enemy = piece.color === 'w' ? 'b' : 'w';
        const attackedByEnemy = chess.isAttacked(sq, enemy);
        const defendedBySelf = chess.isAttacked(sq, piece.color);
        if (attackedByEnemy && !defendedBySelf) {
          hanging.push(sq);
        }
      }
    }
    return hanging;
  } catch {
    return [];
  }
}

export function computeAccuracyFromLosses(winProbLosses: number[]): number {
  if (winProbLosses.length === 0) return 0;
  let sum = 0;
  for (const wpl of winProbLosses) {
    const acc = 103.1668 * Math.exp(-4.354 * Math.max(0, wpl)) - 3.1669;
    sum += Math.max(0, Math.min(100, acc));
  }
  return Math.round((sum / winProbLosses.length) * 10) / 10;
}

/** Count how many times the current position (board + turn + castling + ep) appeared. */
export function countPositionRepetitions(startFen: string, fens: string[]): number {
  const key = (fen: string) => fen.split(' ').slice(0, 4).join(' ');
  const target = key(fens.length > 0 ? fens[fens.length - 1] : startFen);
  let count = key(startFen) === target ? 1 : 0;
  for (const f of fens) {
    if (key(f) === target) count += 1;
  }
  return count;
}

/** Render the current chessboard + arrows to an 800x800 crisp PNG Blob via HTML5 Canvas. */
export async function renderBoardToPngBlob(options: {
  fen: string;
  orientation?: 'white' | 'black';
  theme?: BoardThemeKey;
  lastMove?: { from: string; to: string } | null;
  arrows?: { startSquare: string; endSquare: string; color: string }[];
}): Promise<Blob> {
  const size = 800;
  const sq = size / 8;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D context unavailable');

  const palette = BOARD_THEMES[options.theme ?? 'green'];
  const flipped = options.orientation === 'black';
  const files = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'];
  const squareToXY = (square: string) => {
    const f = files.indexOf(square[0]);
    const r = Number(square[1]) - 1;
    const col = flipped ? 7 - f : f;
    const row = flipped ? r : 7 - r;
    return { x: col * sq, y: row * sq };
  };

  for (let row = 0; row < 8; row++) {
    for (let col = 0; col < 8; col++) {
      const isLight = (row + col) % 2 === 0;
      ctx.fillStyle = isLight ? palette.light : palette.dark;
      ctx.fillRect(col * sq, row * sq, sq, sq);
    }
  }

  const checkSq = findCheckedKingSquare(options.fen);
  if (checkSq) {
    const { x, y } = squareToXY(checkSq);
    const grad = ctx.createRadialGradient(
      x + sq / 2,
      y + sq / 2,
      sq * 0.08,
      x + sq / 2,
      y + sq / 2,
      sq * 0.52
    );
    grad.addColorStop(0, 'rgba(239, 68, 68, 0.9)');
    grad.addColorStop(1, 'rgba(239, 68, 68, 0)');
    ctx.fillStyle = grad;
    ctx.fillRect(x, y, sq, sq);
  }

  if (options.lastMove) {
    for (const s of [options.lastMove.from, options.lastMove.to]) {
      const { x, y } = squareToXY(s);
      ctx.fillStyle = 'rgba(255, 255, 0, 0.32)';
      ctx.fillRect(x, y, sq, sq);
    }
  }

  // Board coordinates
  ctx.font = 'bold 14px system-ui, sans-serif';
  for (let i = 0; i < 8; i++) {
    const fileLabel = flipped ? files[7 - i] : files[i];
    const rankLabel = flipped ? String(i + 1) : String(8 - i);
    ctx.fillStyle = i % 2 === 0 ? '#739552' : '#ebecd0';
    ctx.fillText(rankLabel, 5, i * sq + 18);
    ctx.fillStyle = i % 2 === 0 ? '#ebecd0' : '#739552';
    ctx.fillText(fileLabel, i * sq + sq - 14, size - 6);
  }

  // Pieces
  const chess = new Chess(options.fen);
  const board = chess.board();
  const glyphs: Record<string, string> = {
    wp: '♙', wn: '♘', wb: '♗', wr: '♖', wq: '♕', wk: '♔',
    bp: '♟', bn: '♞', bb: '♝', br: '♜', bq: '♛', bk: '♚',
  };
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.font = `${Math.round(sq * 0.74)}px "Segoe UI Symbol", "Apple Symbols", serif`;

  for (let r = 0; r < 8; r++) {
    for (let f = 0; f < 8; f++) {
      const p = board[r][f];
      if (!p) continue;
      const col = flipped ? 7 - f : f;
      const row = flipped ? 7 - r : r;
      const cx = col * sq + sq / 2;
      const cy = row * sq + sq / 2 + 3;
      const glyph = glyphs[`${p.color}${p.type}`];
      if (p.color === 'w') {
        ctx.lineWidth = 3;
        ctx.strokeStyle = '#1c1917';
        ctx.strokeText(glyph, cx, cy);
        ctx.fillStyle = '#fafaf9';
        ctx.fillText(glyph, cx, cy);
      } else {
        ctx.fillStyle = '#1c1917';
        ctx.fillText(glyph, cx, cy);
      }
    }
  }

  // Suggested arrows
  if (options.arrows) {
    for (const arr of options.arrows) {
      const a = squareToXY(arr.startSquare);
      const b = squareToXY(arr.endSquare);
      const x1 = a.x + sq / 2;
      const y1 = a.y + sq / 2;
      const x2 = b.x + sq / 2;
      const y2 = b.y + sq / 2;
      const angle = Math.atan2(y2 - y1, x2 - x1);
      const headLen = 22;

      ctx.save();
      ctx.strokeStyle = arr.color;
      ctx.fillStyle = arr.color;
      ctx.lineWidth = 10;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2 - headLen * 0.6 * Math.cos(angle), y2 - headLen * 0.6 * Math.sin(angle));
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(x2, y2);
      ctx.lineTo(x2 - headLen * Math.cos(angle - Math.PI / 6), y2 - headLen * Math.sin(angle - Math.PI / 6));
      ctx.lineTo(x2 - headLen * Math.cos(angle + Math.PI / 6), y2 - headLen * Math.sin(angle + Math.PI / 6));
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }
  }

  return new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error('Failed to encode PNG'));
    }, 'image/png');
  });
}
