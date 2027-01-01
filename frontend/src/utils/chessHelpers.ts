import { Chess } from 'chess.js';
import type { Square } from 'chess.js';
import type { ReviewTag } from '../types';

export type SoundKind = 'move' | 'capture' | 'check' | 'castle' | 'promote' | 'gameover';

let audioCtx: AudioContext | null = null;
const cachedSoundBuffers = new Map<string, AudioBuffer>();
const decodedMp3Buffers = new Map<'move' | 'capture' | 'promote' | 'game-end', AudioBuffer>();
let preloadPromise: Promise<void> | null = null;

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

const SOUND_FILES: Record<'move' | 'capture' | 'promote' | 'game-end', string> = {
  move: '/sounds/move.mp3',
  capture: '/sounds/capture.mp3',
  promote: '/sounds/promote.mp3',
  'game-end': '/sounds/game-end.mp3',
};

/** Preload & decode real acoustic chess MP3 samples into Web Audio buffers. */
export function preloadChessSounds(): Promise<void> {
  if (preloadPromise) return preloadPromise;
  const ctx = getAudioContext();
  if (!ctx || typeof fetch === 'undefined') return Promise.resolve();

  preloadPromise = Promise.all(
    (Object.entries(SOUND_FILES) as Array<['move' | 'capture' | 'promote' | 'game-end', string]>).map(
      async ([key, url]) => {
        try {
          const resp = await fetch(url);
          if (!resp.ok) return;
          const arr = await resp.arrayBuffer();
          const decoded = await ctx.decodeAudioData(arr);
          decodedMp3Buffers.set(key, decoded);
        } catch {
          // ignore network/decode issues; fallback synth still works
        }
      }
    )
  ).then(() => {});
  return preloadPromise;
}

function playHtmlAudioFallback(url: string, volume = 0.9, delayMs = 0): void {
  if (typeof Audio === 'undefined') return;
  const trigger = () => {
    try {
      const el = new Audio(url);
      el.volume = volume;
      el.play().catch(() => {});
    } catch {
      // ignore autoplay blocks
    }
  };
  if (delayMs > 0) {
    window.setTimeout(trigger, delayMs);
  } else {
    trigger();
  }
}

function playBufferAt(ctx: AudioContext, buf: AudioBuffer, delaySec = 0, gainVal = 0.95): void {
  const src = ctx.createBufferSource();
  const gain = ctx.createGain();
  gain.gain.value = gainVal;
  src.buffer = buf;
  src.connect(gain);
  gain.connect(ctx.destination);
  src.start(ctx.currentTime + delaySec);
}

/** Deterministic fast PRNG for offline synth fallback. */
function makeRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return (s / 4294967296) * 2 - 1;
  };
}

function mixWoodImpact(
  out: Float32Array,
  sr: number,
  offsetSec: number,
  opts: {
    modes: Array<[number, number, number]>;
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

  const rc = 1 / (2 * Math.PI * opts.lowpassHz);
  const dt = 1 / sr;
  const alpha = dt / (rc + dt);
  let lpPrev = 0;

  let hpPrevIn = 0;
  let hpPrevOut = 0;
  const clickTau = opts.clickDecayMs / 1000;

  for (let i = startSample; i < out.length; i++) {
    const t = (i - startSample) * dt;
    if (t > 0.14) break;
    const attack = 1 - Math.exp(-t / 0.0005);

    let modal = 0;
    for (let m = 0; m < opts.modes.length; m++) {
      const [freq, amp, decayMs] = opts.modes[m];
      modal += amp * Math.sin(2 * Math.PI * freq * t) * Math.exp(-t / (decayMs / 1000));
    }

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

function buildCheckAccentBuffer(ctx: AudioContext): AudioBuffer {
  const sr = ctx.sampleRate;
  const len = Math.ceil(sr * 0.18);
  const samples = new Float32Array(len);
  mixPluckedNote(samples, sr, 0.004, 880, 0.2, 46, 0.22);
  mixPluckedNote(samples, sr, 0.008, 1318.5, 0.12, 36, 0.12);
  const buf = ctx.createBuffer(1, len, sr);
  const ch = buf.getChannelData(0);
  for (let i = 0; i < len; i++) {
    ch[i] = Math.tanh(samples[i] * 1.1);
  }
  return buf;
}

function buildFallbackSoundBuffer(ctx: AudioContext, kind: SoundKind): AudioBuffer {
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

  if (kind === 'capture') {
    mixWoodImpact(samples, sr, 0, {
      modes: [
        [140, 0.56, 20],
        [310, 0.35, 11],
        [780, 0.22, 6],
      ],
      clickAmp: 0.72,
      clickDecayMs: 4.8,
      lowpassHz: 4200,
      gain: 0.85,
      seed: 202,
    });
  } else if (kind === 'castle') {
    mixWoodImpact(samples, sr, 0, {
      modes: [
        [160, 0.44, 15],
        [340, 0.28, 9],
      ],
      clickAmp: 0.5,
      clickDecayMs: 3.2,
      lowpassHz: 3000,
      gain: 0.75,
      seed: 301,
    });
    mixWoodImpact(samples, sr, 0.068, {
      modes: [
        [176, 0.42, 15],
        [370, 0.26, 9],
      ],
      clickAmp: 0.48,
      clickDecayMs: 3.0,
      lowpassHz: 3200,
      gain: 0.72,
      seed: 302,
    });
  } else if (kind === 'check') {
    mixWoodImpact(samples, sr, 0, {
      modes: [
        [168, 0.42, 14],
        [350, 0.26, 9],
      ],
      clickAmp: 0.52,
      clickDecayMs: 3.2,
      lowpassHz: 3200,
      gain: 0.7,
      seed: 401,
    });
    mixPluckedNote(samples, sr, 0.004, 880, 0.2, 46, 0.22);
    mixPluckedNote(samples, sr, 0.008, 1318.5, 0.12, 36, 0.12);
  } else if (kind === 'promote') {
    mixPluckedNote(samples, sr, 0, 523.25, 0.17, 65, 0.2);
    mixPluckedNote(samples, sr, 0.055, 659.25, 0.17, 70, 0.2);
    mixPluckedNote(samples, sr, 0.11, 783.99, 0.2, 95, 0.22);
  } else if (kind === 'gameover') {
    mixPluckedNote(samples, sr, 0, 440, 0.14, 140, 0.15);
    mixPluckedNote(samples, sr, 0.06, 554.37, 0.14, 150, 0.15);
    mixPluckedNote(samples, sr, 0.12, 659.25, 0.16, 170, 0.15);
  } else {
    mixWoodImpact(samples, sr, 0, {
      modes: [
        [162, 0.46, 15],
        [345, 0.3, 9],
        [680, 0.18, 5],
      ],
      clickAmp: 0.54,
      clickDecayMs: 3.2,
      lowpassHz: 3200,
      gain: 0.8,
      seed: 101,
    });
  }

  const buffer = ctx.createBuffer(1, len, sr);
  const channel = buffer.getChannelData(0);
  for (let i = 0; i < len; i++) {
    channel[i] = Math.tanh(samples[i] * 1.15);
  }
  return buffer;
}

/** Play real recorded acoustic wooden chess piece sounds (with pre-decoded AudioBuffers & synth fallback). */
export function playChessSound(kind: SoundKind, muted = false): void {
  if (muted) return;
  void preloadChessSounds();
  const ctx = getAudioContext();

  const moveBuf = decodedMp3Buffers.get('move');
  const capBuf = decodedMp3Buffers.get('capture');
  const promBuf = decodedMp3Buffers.get('promote');
  const endBuf = decodedMp3Buffers.get('game-end');

  if (ctx) {
    if (kind === 'capture' && capBuf) {
      playBufferAt(ctx, capBuf, 0, 1.0);
      return;
    }
    if (kind === 'move' && moveBuf) {
      playBufferAt(ctx, moveBuf, 0, 1.0);
      return;
    }
    if (kind === 'castle' && moveBuf) {
      playBufferAt(ctx, moveBuf, 0, 0.95);
      playBufferAt(ctx, moveBuf, 0.072, 0.9);
      return;
    }
    if (kind === 'check' && moveBuf) {
      playBufferAt(ctx, moveBuf, 0, 0.92);
      const ckKey = `check_accent_${ctx.sampleRate}`;
      let ckBuf = cachedSoundBuffers.get(ckKey);
      if (!ckBuf) {
        ckBuf = buildCheckAccentBuffer(ctx);
        cachedSoundBuffers.set(ckKey, ckBuf);
      }
      playBufferAt(ctx, ckBuf, 0.01, 0.8);
      return;
    }
    if (kind === 'promote' && promBuf) {
      if (moveBuf) playBufferAt(ctx, moveBuf, 0, 0.7);
      playBufferAt(ctx, promBuf, 0.02, 0.88);
      return;
    }
    if (kind === 'gameover' && endBuf) {
      playBufferAt(ctx, endBuf, 0, 0.9);
      return;
    }
  }

  // First-click instant HTML5 Audio playback while Web Audio MP3 buffers finish decoding
  if (typeof Audio !== 'undefined') {
    if (kind === 'capture') {
      playHtmlAudioFallback(SOUND_FILES.capture, 0.95);
      return;
    }
    if (kind === 'move') {
      playHtmlAudioFallback(SOUND_FILES.move, 0.95);
      return;
    }
    if (kind === 'castle') {
      playHtmlAudioFallback(SOUND_FILES.move, 0.95, 0);
      playHtmlAudioFallback(SOUND_FILES.move, 0.88, 72);
      return;
    }
    if (kind === 'promote') {
      playHtmlAudioFallback(SOUND_FILES.promote, 0.9);
      return;
    }
    if (kind === 'gameover') {
      playHtmlAudioFallback(SOUND_FILES['game-end'], 0.88);
      return;
    }
    if (kind === 'check') {
      playHtmlAudioFallback(SOUND_FILES.move, 0.92);
      if (ctx) {
        const ckKey = `check_accent_${ctx.sampleRate}`;
        let ckBuf = cachedSoundBuffers.get(ckKey);
        if (!ckBuf) {
          ckBuf = buildCheckAccentBuffer(ctx);
          cachedSoundBuffers.set(ckKey, ckBuf);
        }
        playBufferAt(ctx, ckBuf, 0.01, 0.8);
      }
      return;
    }
  }

  if (!ctx) return;
  const cacheKey = `${kind}_${ctx.sampleRate}`;
  let buf = cachedSoundBuffers.get(cacheKey);
  if (!buf) {
    buf = buildFallbackSoundBuffer(ctx, kind);
    cachedSoundBuffers.set(cacheKey, buf);
  }
  playBufferAt(ctx, buf, 0, 0.9);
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

export function formatEvalLabel(cpWhite: number, mateWhite: number | null): string {
  if (mateWhite !== null && mateWhite !== undefined) {
    return mateWhite > 0 ? `M${mateWhite}` : `-M${Math.abs(mateWhite)}`;
  }
  // Decode Stockfish analyzer's smooth mate-in-N centipawn encoding (+/- (10000 - min(abs(mate), 50)*100))
  if (Math.abs(cpWhite) >= 5000) {
    const movesToMate = Math.max(0, Math.round((10000 - Math.abs(cpWhite)) / 100));
    if (movesToMate === 0) return cpWhite > 0 ? '#' : '-#';
    return cpWhite > 0 ? `M${movesToMate}` : `-M${movesToMate}`;
  }
  const pawns = cpWhite / 100;
  if (Math.abs(pawns) < 0.05) return '0.0';
  return pawns > 0 ? `+${pawns.toFixed(1)}` : pawns.toFixed(1);
}

export function soundForSan(san: string): SoundKind {
  if (san.includes('#')) return 'gameover';
  if (san.includes('+')) return 'check';
  if (san.includes('=')) return 'promote';
  if (san.startsWith('O-O')) return 'castle';
  if (san.includes('x')) return 'capture';
  return 'move';
}

export function getLegalMoveSquareStyles(
  fen: string,
  selectedSquare: string | null
): Record<string, Record<string, string | number>> {
  const styles: Record<string, Record<string, string | number>> = {};
  if (!selectedSquare) return styles;
  try {
    const board = new Chess(fen);
    styles[selectedSquare] = { backgroundColor: 'rgba(16, 185, 129, 0.45)' };
    const legal = board.moves({ square: selectedSquare as Square, verbose: true });
    for (const mv of legal) {
      if (mv.flags.includes('e')) {
        const capturedPawnSq = `${mv.to[0]}${selectedSquare[1]}`;
        styles[mv.to] = {
          ...styles[mv.to],
          backgroundImage:
            'radial-gradient(circle, transparent 55%, rgba(245, 158, 11, 0.85) 58%, rgba(245, 158, 11, 0.85) 75%, transparent 78%)',
        };
        styles[capturedPawnSq] = {
          ...styles[capturedPawnSq],
          backgroundColor: 'rgba(245, 158, 11, 0.38)',
        };
      } else if (mv.captured) {
        styles[mv.to] = {
          ...styles[mv.to],
          backgroundImage:
            'radial-gradient(circle, transparent 58%, rgba(16, 185, 129, 0.65) 60%, rgba(16, 185, 129, 0.65) 74%, transparent 76%)',
        };
      } else {
        styles[mv.to] = {
          ...styles[mv.to],
          backgroundImage:
            'radial-gradient(circle, rgba(20, 20, 20, 0.28) 22%, transparent 24%)',
        };
      }
    }
  } catch {
    // ignore invalid fen
  }
  return styles;
}

export const REVIEW_ICON_COLORS: Record<
  ReviewTag,
  { bg: string; ring: string; squareTint: string; headline: string }
> = {
  Brilliant: {
    bg: '#1baca6',
    ring: '#5eead4',
    squareTint: 'rgba(27, 172, 166, 0.42)',
    headline: 'is Brilliant!',
  },
  Great: {
    bg: '#5c8bb0',
    ring: '#93c5fd',
    squareTint: 'rgba(92, 139, 176, 0.42)',
    headline: 'is a Great move!',
  },
  Best: {
    bg: '#81b64c',
    ring: '#bef264',
    squareTint: 'rgba(129, 182, 76, 0.36)',
    headline: 'is Best',
  },
  Excellent: {
    bg: '#96bc4b',
    ring: '#d9f99d',
    squareTint: 'rgba(150, 188, 75, 0.32)',
    headline: 'is Excellent',
  },
  Good: {
    bg: '#95af8a',
    ring: '#bbf7d0',
    squareTint: 'rgba(149, 175, 138, 0.28)',
    headline: 'is Good',
  },
  Book: {
    bg: '#a88865',
    ring: '#fcd34d',
    squareTint: 'rgba(168, 136, 101, 0.34)',
    headline: 'is a Book move',
  },
  Inaccuracy: {
    bg: '#f0c15c',
    ring: '#fde68a',
    squareTint: 'rgba(240, 193, 92, 0.38)',
    headline: 'is an Inaccuracy',
  },
  Mistake: {
    bg: '#e6912c',
    ring: '#fdba74',
    squareTint: 'rgba(230, 145, 44, 0.4)',
    headline: 'is a Mistake',
  },
  Miss: {
    bg: '#ee6b5e',
    ring: '#fda4af',
    squareTint: 'rgba(238, 107, 94, 0.42)',
    headline: 'is a Missed Win',
  },
  Blunder: {
    bg: '#ca3431',
    ring: '#fca5a5',
    squareTint: 'rgba(202, 52, 49, 0.45)',
    headline: 'is a Blunder',
  },
};

/**
 * Scroll `child` into view strictly inside `container` without scrolling ancestor containers or the window.
 */
export function scrollChildInsideContainer(
  container: HTMLElement | null,
  child: HTMLElement | null
): void {
  if (!container || !child) return;
  const cRect = container.getBoundingClientRect();
  const elRect = child.getBoundingClientRect();
  const padding = 4;
  if (elRect.top < cRect.top + padding) {
    container.scrollTop -= cRect.top + padding - elRect.top;
  } else if (elRect.bottom > cRect.bottom - padding) {
    container.scrollTop += elRect.bottom - (cRect.bottom - padding);
  }
}
