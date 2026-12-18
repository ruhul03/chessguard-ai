import React from 'react';
import type { WdlWhite } from '../types';

interface EvalBarProps {
  cpWhite: number;
  mateWhite: number | null;
  wdlWhite: WdlWhite;
  orientation?: 'white' | 'black';
}

export function formatEvalLabel(cpWhite: number, mateWhite: number | null): string {
  if (mateWhite !== null && mateWhite !== undefined) {
    return mateWhite > 0 ? `M${mateWhite}` : `-M${Math.abs(mateWhite)}`;
  }
  const pawns = cpWhite / 100;
  if (Math.abs(pawns) < 0.05) return '0.0';
  return pawns > 0 ? `+${pawns.toFixed(1)}` : pawns.toFixed(1);
}

export const EvalBar: React.FC<EvalBarProps> = ({
  cpWhite,
  mateWhite,
  wdlWhite,
  orientation = 'white',
}) => {
  // White visual fill = Win% + 0.5 * Draw%
  const whiteShare = Math.min(98, Math.max(2, wdlWhite.win + 0.5 * wdlWhite.draw));
  const label = formatEvalLabel(cpWhite, mateWhite);
  const whiteAdvantage = (mateWhite !== null ? mateWhite > 0 : cpWhite >= 0);

  return (
    <div className="flex flex-col items-center gap-2 select-none">
      <div className="relative w-8 sm:w-9 h-[380px] sm:h-[460px] rounded-md overflow-hidden border border-stone-700 bg-[#262421] flex flex-col justify-end shadow-inner">
        {/* Black background fills top; White fills bottom (or flipped if orientation === 'black') */}
        {orientation === 'white' ? (
          <>
            <div
              className="w-full bg-stone-900 transition-all duration-300 ease-out"
              style={{ height: `${100 - whiteShare}%` }}
            />
            <div
              className="w-full bg-stone-100 transition-all duration-300 ease-out"
              style={{ height: `${whiteShare}%` }}
            />
          </>
        ) : (
          <>
            <div
              className="w-full bg-stone-100 transition-all duration-300 ease-out"
              style={{ height: `${whiteShare}%` }}
            />
            <div
              className="w-full bg-stone-900 transition-all duration-300 ease-out"
              style={{ height: `${100 - whiteShare}%` }}
            />
          </>
        )}

        <span
          className={`absolute left-1/2 -translate-x-1/2 text-[11px] font-bold px-1 py-0.5 rounded ${
            whiteAdvantage
              ? orientation === 'white'
                ? 'bottom-1.5 text-stone-900 bg-stone-100/90'
                : 'top-1.5 text-stone-900 bg-stone-100/90'
              : orientation === 'white'
                ? 'top-1.5 text-stone-100 bg-stone-900/90'
                : 'bottom-1.5 text-stone-100 bg-stone-900/90'
          }`}
        >
          {label}
        </span>
      </div>

      {/* Compact W / D / L Pill */}
      <div className="w-16 text-center text-[10px] leading-tight text-stone-400">
        <div className="flex justify-between font-medium">
          <span className="text-stone-200">{Math.round(wdlWhite.win)}%</span>
          <span className="text-stone-400">{Math.round(wdlWhite.draw)}%</span>
          <span className="text-stone-500">{Math.round(wdlWhite.loss)}%</span>
        </div>
        <div className="text-[9px] text-stone-500">W / D / L</div>
      </div>
    </div>
  );
};
