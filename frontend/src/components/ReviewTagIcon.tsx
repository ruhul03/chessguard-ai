import React from 'react';
import type { ReviewTag } from '../types';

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

export const ReviewTagIcon: React.FC<{
  tag: ReviewTag;
  size?: number;
  withShadow?: boolean;
  className?: string;
}> = ({ tag, size = 20, withShadow = false, className = '' }) => {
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
      className={`shrink-0 select-none ${withShadow ? 'drop-shadow-[0_2px_4px_rgba(0,0,0,0.65)]' : ''} ${className}`}
      aria-label={tag}
    >
      <circle cx="16" cy="16" r="14.5" fill={palette.bg} stroke="#ffffff" strokeWidth="1.5" strokeOpacity="0.9" />
      {renderGlyph()}
    </svg>
  );
};
