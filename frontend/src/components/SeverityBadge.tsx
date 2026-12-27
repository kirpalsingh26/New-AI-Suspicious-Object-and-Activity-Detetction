const STYLES: Record<string, string> = {
  critical: 'bg-red-500/20 text-red-300 border-red-500/50',
  high: 'bg-orange-500/20 text-orange-300 border-orange-500/50',
  medium: 'bg-amber-500/20 text-amber-300 border-amber-500/50',
  low: 'bg-sky-500/20 text-sky-300 border-sky-500/50',
  ready: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/50',
  online: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/50',
  proxy: 'bg-amber-500/20 text-amber-300 border-amber-500/50',
  unavailable: 'bg-slate-600/30 text-slate-300 border-slate-500/50',
  offline: 'bg-slate-700/40 text-slate-400 border-slate-600/50',
  error: 'bg-red-500/20 text-red-300 border-red-500/50',
  open: 'bg-red-500/20 text-red-300 border-red-500/50',
  acknowledged: 'bg-cyan-500/20 text-cyan-300 border-cyan-500/50',
  verified: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/50',
  false_alarm: 'bg-slate-600/30 text-slate-300 border-slate-500/50',
  unresolved: 'bg-amber-500/20 text-amber-300 border-amber-500/50',
};

export function SeverityBadge({ value }: { value: string }) {
  const key = (value || '').toLowerCase();
  const cls = STYLES[key] || 'bg-slate-700/40 text-slate-300 border-slate-600';
  return (
    <span className={`inline-flex items-center px-2 py-0.5 rounded border text-xs font-semibold uppercase tracking-wide ${cls}`}>
      {value.replace(/_/g, ' ')}
    </span>
  );
}
