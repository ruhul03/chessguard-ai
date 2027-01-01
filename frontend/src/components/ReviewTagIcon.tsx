import React from 'react';
import type { ReviewTag } from '../types';
import { REVIEW_ICON_COLORS } from '../utils/chessHelpers';

export const ReviewTagIcon: React.FC<{
  tag: ReviewTag;
  size?: number;
  withShadow?: boolean;
  className?: string;
}> = React.memo(({ tag, size = 20, withShadow = false, className = '' }) => {
  const palette = REVIEW_ICON_COLORS[tag];

  const renderGlyph = () => {
    switch (tag) {
      case 'Brilliant':
        return (
          <text
            x="16"
            y="21.5"
            textAnchor="middle"
            fill="#ffffff"
            fontSize="16"
            fontWeight="900"
            fontFamily="system-ui, -apple-system, sans-serif"
            letterSpacing="-0.5"
          >
            !!
          </text>
        );
      case 'Great':
        return (
          <text
            x="16"
            y="22"
            textAnchor="middle"
            fill="#ffffff"
            fontSize="18"
            fontWeight="900"
            fontFamily="system-ui, -apple-system, sans-serif"
          >
            !
          </text>
        );
      case 'Best':
        return (
          <polygon
            points="16,6.5 18.8,12.4 25.3,13.3 20.6,17.8 21.8,24.3 16,21.2 10.2,24.3 11.4,17.8 6.7,13.3 13.2,12.4"
            fill="#ffffff"
          />
        );
      case 'Excellent':
        return (
          <path
            d="M9.5 16.5 L14 21 L23 11.5"
            fill="none"
            stroke="#ffffff"
            strokeWidth="3.2"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        );
      case 'Good':
        return (
          <path
            d="M10.5 16.5 L14.5 20.5 L21.5 12.5"
            fill="none"
            stroke="#ffffff"
            strokeWidth="2.8"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        );
      case 'Book':
        return (
          <path
            d="M8 10.5 C11 9.5 14 10 16 11.5 C18 10 21 9.5 24 10.5 L24 22 C21 21 18 21.5 16 23 C14 21.5 11 21 8 22 Z M16 11.5 L16 23"
            fill="#ffffff"
            fillOpacity="0.92"
            stroke="#a88865"
            strokeWidth="1.2"
            strokeLinejoin="round"
          />
        );
      case 'Inaccuracy':
        return (
          <text
            x="16"
            y="21.5"
            textAnchor="middle"
            fill="#ffffff"
            fontSize="14.5"
            fontWeight="900"
            fontFamily="system-ui, -apple-system, sans-serif"
            letterSpacing="-0.6"
          >
            ?!
          </text>
        );
      case 'Mistake':
        return (
          <text
            x="16"
            y="22"
            textAnchor="middle"
            fill="#ffffff"
            fontSize="18"
            fontWeight="900"
            fontFamily="system-ui, -apple-system, sans-serif"
          >
            ?
          </text>
        );
      case 'Miss':
        return (
          <path
            d="M11 11 L21 21 M21 11 L11 21"
            fill="none"
            stroke="#ffffff"
            strokeWidth="3.3"
            strokeLinecap="round"
          />
        );
      case 'Blunder':
        return (
          <text
            x="16"
            y="21.5"
            textAnchor="middle"
            fill="#ffffff"
            fontSize="15"
            fontWeight="900"
            fontFamily="system-ui, -apple-system, sans-serif"
            letterSpacing="-0.8"
          >
            ??
          </text>
        );
    }
  };

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 32 32"
      className={`shrink-0 select-none ${withShadow ? 'rounded-full shadow-[0_2px_5px_rgba(0,0,0,0.65)]' : ''} ${className}`}
      aria-label={tag}
    >
      <circle cx="16" cy="16" r="14.5" fill={palette.bg} stroke="#ffffff" strokeWidth="1.5" strokeOpacity="0.9" />
      {renderGlyph()}
    </svg>
  );
});
