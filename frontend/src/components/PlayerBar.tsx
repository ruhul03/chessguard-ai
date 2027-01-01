import React from 'react';

interface PlayerBarProps {
  side: 'white' | 'black';
  name: string;
  elo?: string;
  captured: string[];
  advantage: number;
  clockLabel?: string;
  clockActive?: boolean;
  clockLow?: boolean;
  maxWidthClass?: string;
}

export const PlayerBar: React.FC<PlayerBarProps> = ({
  side,
  name,
  elo,
  captured,
  advantage,
  clockLabel,
  clockActive = false,
  clockLow = false,
  maxWidthClass = 'max-w-[460px]',
}) => {
  return (
    <div
      className={`w-full ${maxWidthClass} flex items-center justify-between px-3 py-1.5 rounded-lg bg-[#211f1c] border border-stone-800 text-xs`}
    >
      <div className="flex items-center gap-2 min-w-0">
        <span
          className={`w-3 h-3 rounded-sm border shrink-0 ${
            side === 'white' ? 'bg-stone-100 border-stone-300' : 'bg-stone-950 border-stone-600'
          }`}
        />
        <span className="font-semibold text-stone-100 truncate">{name}</span>
        {elo && <span className="text-stone-400 shrink-0">({elo})</span>}
        <span className="tracking-tight text-sm leading-none text-stone-300 truncate">
          {captured.join('')}
        </span>
        {advantage > 0 && <span className="text-[11px] font-bold text-stone-400 shrink-0">+{advantage}</span>}
      </div>

      {clockLabel !== undefined && (
        <div
          className={`font-mono font-bold px-2 py-0.5 rounded border text-xs shrink-0 ${
            clockLow
              ? 'bg-red-500/20 border-red-500/50 text-red-300'
              : clockActive
                ? 'bg-emerald-500/20 border-emerald-500/50 text-emerald-200'
                : 'bg-[#161512] border-stone-700 text-stone-300'
          }`}
        >
          {clockLabel}
        </div>
      )}
    </div>
  );
};
