import { ReactNode } from 'react';

export type BadgeTone = 'critical' | 'high' | 'medium' | 'low' | 'accent' | 'neutral';

const TONE_CLASSES: Record<BadgeTone, string> = {
  critical: 'bg-critical-soft text-critical border-critical/30',
  high: 'bg-high-soft text-high border-high/30',
  medium: 'bg-medium-soft text-medium border-medium/30',
  low: 'bg-low-soft text-low border-low/30',
  accent: 'bg-accent-soft text-accent border-accent/30',
  neutral: 'bg-subtle text-muted border-line',
};

const VALUE_TO_TONE: Record<string, BadgeTone> = {
  critical: 'critical',
  error: 'critical',
  open: 'critical',
  high: 'high',
  medium: 'medium',
  proxy: 'medium',
  unresolved: 'medium',
  low: 'low',
  ready: 'low',
  online: 'low',
  verified: 'low',
  acknowledged: 'accent',
  aerial: 'accent',
  simulated: 'high',
  offline: 'neutral',
  unavailable: 'neutral',
  false_alarm: 'neutral',
};

export function Badge({
  tone,
  children,
  className = '',
}: {
  tone?: BadgeTone;
  children: ReactNode;
  className?: string;
}) {
  const resolved = tone ?? 'neutral';
  return (
    <span
      className={`inline-flex items-center px-2 py-0.5 rounded-md border text-[12px] font-medium leading-tight whitespace-nowrap ${TONE_CLASSES[resolved]} ${className}`}
    >
      {children}
    </span>
  );
}

export function toneForValue(value: string): BadgeTone {
  return VALUE_TO_TONE[(value || '').toLowerCase()] || 'neutral';
}
