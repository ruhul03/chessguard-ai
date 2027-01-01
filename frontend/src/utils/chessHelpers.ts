import { Chess } from 'chess.js';
import type { Square } from 'chess.js';

export type SoundKind = 'move' | 'capture' | 'check' | 'castle' | 'promote' | 'gameover';

let audioCtx: AudioContext | null = null;
const cachedSoundBuffers = new Map<string, AudioBuffer>();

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

/** Deterministic fast PRNG so wood transients sound crisp and repeatable without allocations. */
function makeRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return (s / 4294967296) * 2 - 1;
  };
}

/** Add a physical damped wooden impact (modal resonators + shaped contact transient) into `out`. */
function mixWoodImpact(
  out: Float32Array,
  sr: number,
  offsetSec: number,
  opts: {
    modes: Array<[number, number, number]>; // [freqHz, amplitude, decayMs]
    clickAmp: number;
    clickDecayMs: number;
    lowpassHz: number;
    gain?: number;
    seed?: number;
  }
): void {
  const startSample = Math.max(0, Math.floor(offsetSec * sr));
  const rng = makeRng(opts.seed ?? 1337);
  const overallGain = opts.gain ?? 1.0;

  // One-pole lowpass coefficient for natural wooden rolloff
  const rc = 1 / (2 * Math.PI * opts.lowpassHz);
  const dt = 1 / sr;
  const alpha = dt / (rc + dt);
  let lpPrev = 0;

  // High-pass previous sample for crisp initial wood slap
  let hpPrevIn = 0;
  let hpPrevOut = 0;

  const clickTau = opts.clickDecayMs / 1000;

  for (let i = startSample; i < out.length; i++) {
    const t = (i - startSample) * dt;
    if (t > 0.14) break;

    const attack = 1 - Math.exp(-t / 0.0006);

    // Fixed-frequency damped wood cavity modes (no synthetic pitch-sweep "boop")
    let modal = 0;
    for (let m = 0; m < opts.modes.length; m++) {
      const [freq, amp, decayMs] = opts.modes[m];
      modal += amp * Math.sin(2 * Math.PI * freq * t) * Math.exp(-t / (decayMs / 1000));
    }

    // Contact slap transient
    const white = rng();
    const hp = 0.72 * (hpPrevOut + white - hpPrevIn);
    hpPrevIn = white;
    hpPrevOut = hp;
    const click = opts.clickAmp * hp * Math.exp(-t / clickTau);

    const raw = attack * (modal + click);
    lpPrev = lpPrev + alpha * (raw - lpPrev);
    out[i] += lpPrev * overallGain;
  }
}

/** Add a short damped tonal chime / alert partial into `out`. */
function mixPluckedNote(
  out: Float32Array,
  sr: number,
  offsetSec: number,
  freqHz: number,
  amp: number,
  decayMs: number,
  harmonic2Amp = 0.18
): void {
  const startSample = Math.max(0, Math.floor(offsetSec * sr));
  const dt = 1 / sr;
  const tau = decayMs / 1000;
  for (let i = startSample; i < out.length; i++) {
    const t = (i - startSample) * dt;
    if (t > tau * 6) break;
    const env = (1 - Math.exp(-t / 0.004)) * Math.exp(-t / tau);
    const sig =
      Math.sin(2 * Math.PI * freqHz * t) +
      harmonic2Amp * Math.sin(4 * Math.PI * freqHz * t) * Math.exp(-t / (tau * 0.45));
    out[i] += sig * amp * env;
  }
}

function buildSoundBuffer(ctx: AudioContext, kind: SoundKind): AudioBuffer {
  const sr = ctx.sampleRate;
  const durations: Record<SoundKind, number> = {
    move: 0.08,
    capture: 0.11,
    castle: 0.16,
    check: 0.2,
    promote: 0.28,
    gameover: 0.44,
  };
  const len = Math.ceil(sr * durations[kind]);
  const samples = new Float32Array(len);

  if (kind === 'move') {
    mixWoodImpact(samples, sr, 0, {
      modes: [
        [162, 0.44, 15],
        [338, 0.29, 9.5],
        [615, 0.16, 5.5],
        [1140, 0.09, 3.0],
      ],
      clickAmp: 0.48,
      clickDecayMs: 3.0,
      lowpassHz: 2700,
      gain: 0.72,
      seed: 101,
    });
  } else if (kind === 'capture') {
    // Crisp initial piece snap followed 12ms later by heavy wooden board landing
    mixWoodImpact(samples, sr, 0, {
      modes: [
        [440, 0.26, 7],
        [980, 0.22, 4.5],
        [1720, 0.14, 3.0],
      ],
      clickAmp: 0.65,
      clickDecayMs: 3.2,
      lowpassHz: 4400,
      gain: 0.52,
      seed: 202,
    });
    mixWoodImpact(samples, sr, 0.013, {
      modes: [
        [140, 0.56, 20],
        [295, 0.34, 12],
        [590, 0.2, 7],
        [1240, 0.12, 4],
      ],
      clickAmp: 0.68,
      clickDecayMs: 5.0,
      lowpassHz: 3900,
      gain: 0.78,
      seed: 203,
    });
  } else if (kind === 'castle') {
    // Rapid rolling double-tock (King lands, then Rook lands 64ms later)
    mixWoodImpact(samples, sr, 0, {
      modes: [
        [160, 0.42, 14],
        [332, 0.27, 9],
        [605, 0.15, 5.5],
      ],
      clickAmp: 0.46,
      clickDecayMs: 3.0,
      lowpassHz: 2650,
      gain: 0.68,
      seed: 301,
    });
    mixWoodImpact(samples, sr, 0.064, {
      modes: [
        [176, 0.4, 14],
        [365, 0.26, 9],
        [660, 0.15, 5.5],
      ],
      clickAmp: 0.44,
      clickDecayMs: 2.9,
      lowpassHz: 2850,
      gain: 0.64,
      seed: 302,
    });
  } else if (kind === 'check') {
    // Standard wooden placement accented by a crisp short alert chime
    mixWoodImpact(samples, sr, 0, {
      modes: [
        [168, 0.4, 14],
        [350, 0.26, 9],
        [640, 0.16, 5.5],
      ],
      clickAmp: 0.5,
      clickDecayMs: 3.2,
      lowpassHz: 3100,
      gain: 0.66,
      seed: 401,
    });
    mixPluckedNote(samples, sr, 0.004, 880, 0.19, 44, 0.24);
    mixPluckedNote(samples, sr, 0.006, 1318.5, 0.11, 34, 0.12);
  } else if (kind === 'promote') {
    mixWoodImpact(samples, sr, 0, {
      modes: [
        [172, 0.36, 13],
        [360, 0.24, 8.5],
      ],
      clickAmp: 0.4,
      clickDecayMs: 3.0,
      lowpassHz: 2900,
      gain: 0.55,
      seed: 501,
    });
    mixPluckedNote(samples, sr, 0.008, 523.25, 0.16, 65, 0.2);
    mixPluckedNote(samples, sr, 0.06, 659.25, 0.16, 70, 0.2);
    mixPluckedNote(samples, sr, 0.115, 783.99, 0.19, 95, 0.22);
  } else {
    mixWoodImpact(samples, sr, 0, {
      modes: [
        [152, 0.38, 16],
        [318, 0.24, 10],
      ],
      clickAmp: 0.36,
      clickDecayMs: 3.2,
      lowpassHz: 2500,
      gain: 0.55,
      seed: 601,
    });
    mixPluckedNote(samples, sr, 0.02, 440, 0.12, 130, 0.15);
    mixPluckedNote(samples, sr, 0.075, 554.37, 0.12, 140, 0.15);
    mixPluckedNote(samples, sr, 0.135, 659.25, 0.14, 160, 0.15);
  }

  // Soft limiter to keep acoustic transients clean with zero digital clipping
  const buffer = ctx.createBuffer(1, len, sr);
  const channel = buffer.getChannelData(0);
  for (let i = 0; i < len; i++) {
    channel[i] = Math.tanh(samples[i] * 1.15);
  }
  return buffer;
}

/** Play physical-modeled Chess.com-style wooden board & alert sounds via cached AudioBuffers. */
export function playChessSound(kind: SoundKind, muted = false): void {
  if (muted) return;
  const ctx = getAudioContext();
  if (!ctx) return;

  const cacheKey = `${kind}_${ctx.sampleRate}`;
  let buf = cachedSoundBuffers.get(cacheKey);
  if (!buf) {
    buf = buildSoundBuffer(ctx, kind);
    cachedSoundBuffers.set(cacheKey, buf);
  }

  const src = ctx.createBufferSource();
  const gain = ctx.createGain();
  gain.gain.value = 0.9;
  src.buffer = buf;
  src.connect(gain);
  gain.connect(ctx.destination);
  src.start(ctx.currentTime);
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

export type ReviewBadgeKey =
  | 'Brilliant'
  | 'Great'
  | 'Best'
  | 'Excellent'
  | 'Good'
  | 'Book'
  | 'Inaccuracy'
  | 'Mistake'
  | 'Miss'
  | 'Blunder';

export const REVIEW_TAG_META: Record<
  ReviewBadgeKey,
  { symbol: string; badgeClass: string; textClass: string; dotColor: string }
> = {
  Brilliant: {
    symbol: '!!',
    badgeClass: 'bg-cyan-500/20 text-cyan-300 border-cyan-400/50',
    textClass: 'text-cyan-300',
    dotColor: '#22d3ee',
  },
  Great: {
    symbol: '!',
    badgeClass: 'bg-sky-500/20 text-sky-300 border-sky-400/50',
    textClass: 'text-sky-300',
    dotColor: '#38bdf8',
  },
  Best: {
    symbol: '★',
    badgeClass: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40',
    textClass: 'text-emerald-300',
    dotColor: '#10b981',
  },
  Excellent: {
    symbol: '✓',
    badgeClass: 'bg-green-500/20 text-green-300 border-green-500/40',
    textClass: 'text-green-300',
    dotColor: '#4ade80',
  },
  Good: {
    symbol: '•',
    badgeClass: 'bg-lime-500/15 text-lime-300 border-lime-500/35',
    textClass: 'text-lime-300',
    dotColor: '#a3e635',
  },
  Book: {
    symbol: '📖',
    badgeClass: 'bg-amber-700/25 text-amber-200 border-amber-600/45',
    textClass: 'text-amber-200',
    dotColor: '#d97706',
  },
  Inaccuracy: {
    symbol: '?!',
    badgeClass: 'bg-yellow-500/20 text-yellow-300 border-yellow-500/40',
    textClass: 'text-yellow-300',
    dotColor: '#eab308',
  },
  Mistake: {
    symbol: '?',
    badgeClass: 'bg-orange-500/20 text-orange-300 border-orange-500/40',
    textClass: 'text-orange-300',
    dotColor: '#f97316',
  },
  Miss: {
    symbol: '×',
    badgeClass: 'bg-rose-500/20 text-rose-300 border-rose-400/50',
    textClass: 'text-rose-300',
    dotColor: '#fb7185',
  },
  Blunder: {
    symbol: '??',
    badgeClass: 'bg-red-500/20 text-red-300 border-red-500/50',
    textClass: 'text-red-300',
    dotColor: '#ef4444',
  },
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
