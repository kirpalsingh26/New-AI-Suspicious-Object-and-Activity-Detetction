import { useEffect, useState } from 'react';
import { Activity, AlertTriangle, Camera, Cpu, Radio, ShieldCheck, Users } from 'lucide-react';
import { Alert, apiFetch } from '../api/client';
import { SeverityBadge } from '../components/SeverityBadge';
import { EmptyState, ErrorState, LoadingState } from '../components/StatusBox';

interface Summary {
  total_cameras: number;
  online_cameras: number;
  live_people_count: number;
  open_alerts: number;
  critical_open_alerts: number;
  events_24h: number;
  total_sensors: number;
  simulated_sensors: number;
  avg_fps: number;
  anomaly_threshold: number;
}

export function MainPage({ onNavigate }: { onNavigate: (tab: string) => void }) {
  const [summary, setSummary] = useState<Summary | null>(null);
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const load = async () => {
    setError('');
    try {
      const [s, inc] = await Promise.all([
        apiFetch<Summary>('/api/dashboard/summary'),
        apiFetch<{ items: Alert[] }>('/api/incidents?page=1&page_size=6'),
      ]);
      setSummary(s);
      setAlerts(inc.items);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to load dashboard');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
    const id = window.setInterval(load, 5000);
    return () => window.clearInterval(id);
  }, []);

  if (loading) return <LoadingState label="Loading control room summary..." />;
  if (error) return <ErrorState message={error} onRetry={load} />;
  if (!summary) return null;

  const cards = [
    { label: 'Cameras Online', value: `${summary.online_cameras} / ${summary.total_cameras}`, icon: Camera, color: 'text-cyan-400', action: 'live' },
    { label: 'People Live', value: summary.live_people_count, icon: Users, color: 'text-emerald-400', action: 'activities' },
    { label: 'Open Alerts', value: summary.open_alerts, icon: AlertTriangle, color: summary.critical_open_alerts > 0 ? 'text-red-400' : 'text-amber-400', action: 'incidents' },
    { label: 'Events (24h)', value: summary.events_24h, icon: Activity, color: 'text-indigo-400', action: 'analytics' },
    { label: 'Avg Pipeline FPS', value: summary.avg_fps.toFixed(1), icon: Cpu, color: 'text-sky-400', action: 'models' },
    { label: 'Sensors', value: `${summary.total_sensors} (${summary.simulated_sensors} sim)`, icon: Radio, color: 'text-purple-400', action: 'hardware' },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-white">Control Room Overview</h2>
          <p className="text-xs text-slate-400 mt-0.5">Live telemetry, active alerts, and adaptive anomaly threshold ({summary.anomaly_threshold.toFixed(2)})</p>
        </div>
        <div className="inline-flex items-center gap-2 text-xs text-emerald-300 bg-emerald-950/50 border border-emerald-700/50 px-3 py-1.5 rounded-full">
          <ShieldCheck className="w-4 h-4" /> Real stored metrics only — no simulated detections
        </div>
      </div>

      <div className="grid grid-cols-2 lg:grid-cols-3 xl:grid-cols-6 gap-4">
        {cards.map((c) => (
          <button
            key={c.label}
            onClick={() => onNavigate(c.action)}
            className="text-left bg-slate-900 border border-slate-800 hover:border-slate-600 rounded-xl p-4 transition cursor-pointer"
          >
            <div className="flex items-center justify-between mb-2">
              <span className="text-[11px] uppercase tracking-wider text-slate-400 font-medium">{c.label}</span>
              <c.icon className={`w-4 h-4 ${c.color}`} />
            </div>
            <div className="text-2xl font-bold text-white">{c.value}</div>
          </button>
        ))}
      </div>

      <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-sm font-semibold text-white">Recent Incidents</h3>
          <button onClick={() => onNavigate('incidents')} className="text-xs text-cyan-400 hover:text-cyan-300 cursor-pointer">
            View all incidents →
          </button>
        </div>
        {alerts.length === 0 ? (
          <EmptyState
            title="No incidents recorded yet"
            description="Add a camera or upload a video on Live Surveillance and define a Restricted Zone to trigger alerts."
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="text-left text-xs text-slate-400 border-b border-slate-800">
                  <th className="py-2 pr-3">ID</th>
                  <th className="py-2 pr-3">Event</th>
                  <th className="py-2 pr-3">Severity</th>
                  <th className="py-2 pr-3">Status</th>
                  <th className="py-2 pr-3">Camera</th>
                  <th className="py-2">Time</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {alerts.map((a) => (
                  <tr key={a.id} className="hover:bg-slate-800/40">
                    <td className="py-2.5 pr-3 font-mono text-xs text-slate-400">#{a.id}</td>
                    <td className="py-2.5 pr-3 text-slate-100 font-medium">{a.title}</td>
                    <td className="py-2.5 pr-3"><SeverityBadge value={a.severity} /></td>
                    <td className="py-2.5 pr-3"><SeverityBadge value={a.status} /></td>
                    <td className="py-2.5 pr-3 text-slate-300">Cam {a.camera_id}</td>
                    <td className="py-2.5 text-xs text-slate-400">{new Date(a.created_at).toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
