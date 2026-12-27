import { Badge, toneForValue } from './ui/Badge';

const LABELS: Record<string, string> = {
  false_alarm: 'False alarm',
  critical: 'Critical',
  high: 'High',
  medium: 'Medium',
  low: 'Low',
  open: 'Open',
  acknowledged: 'Acknowledged',
  verified: 'Verified',
  unresolved: 'Unresolved',
  online: 'Online',
  offline: 'Offline',
  ready: 'Ready',
  proxy: 'Proxy',
  unavailable: 'Unavailable',
  error: 'Error',
  aerial: 'Aerial',
  cctv: 'CCTV',
};

export function SeverityBadge({ value }: { value?: string | null }) {
  const safe = value || 'unknown';
  const key = safe.toLowerCase();
  const label = LABELS[key] || safe.replace(/_/g, ' ');
  return <Badge tone={toneForValue(key)}>{label}</Badge>;
}
