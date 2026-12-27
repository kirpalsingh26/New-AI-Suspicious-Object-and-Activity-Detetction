import { useEffect, useState } from 'react';
import { apiFetch } from '../api/client';
import { EmptyState, ErrorState, LoadingState } from '../components/StatusBox';

interface AnalyticsData {
  days: number;
  total_events: number;
  total_alerts: number;
  reviewed_alerts: number;
  false_alert_rate: number | null;
  correlated_events: number;
  by_severity: Record<string, number>;
  by_type: Record<string, number>;
  trend_daily: Array<{ date: string; count: number }>;
  heatmap_points: number[][];
  sensor_readings_count: number;
}

export function AnalyticsPage() {
  const [data, setData] = useState<AnalyticsData | null>(null);
  const [days, setDays] = useState(7);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const load = async (d: number) => {
    setLoading(true);
    try {
      const res = await apiFetch<AnalyticsData>(`/api/analytics?days=${d}`);
      setData(res);
      setError('');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed loading analytics');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load(days);
  }, [days]);

  if (loading) return <LoadingState label="Computing analytics from stored data..." />;
  if (error) return <ErrorState message={error} onRetry={() => load(days)} />;
  if (!data) return null;

  const maxDaily = Math.max(1, ...data.trend_daily.map((x) => x.count));
  const maxType = Math.max(1, ...Object.values(data.by_type));

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-white">Analytics & Heatmaps</h2>
          <p className="text-xs text-slate-400">Aggregated directly from SQLite events, operator reviews, and tracked trajectories</p>
        </div>
        <select value={days} onChange={(e) => setDays(Number(e.target.value))} className="bg-slate-900 border border-slate-700 rounded px-3 py-1.5 text-xs text-white">
          <option value={7}>Last 7 days</option>
          <option value={30}>Last 30 days</option>
          <option value={90}>Last 90 days</option>
        </select>
      </div>

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
          <div className="text-[11px] uppercase text-slate-400">Total Events</div>
          <div className="text-2xl font-bold text-white mt-1">{data.total_events}</div>
        </div>
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
          <div className="text-[11px] uppercase text-slate-400">False-Alert Rate</div>
          <div className="text-2xl font-bold text-white mt-1">
            {data.false_alert_rate !== null ? `${(data.false_alert_rate * 100).toFixed(1)}%` : 'N/A'}
          </div>
          <div className="text-[10px] text-slate-500">{data.reviewed_alerts} reviewed alerts</div>
        </div>
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
          <div className="text-[11px] uppercase text-slate-400">Cross-Cam Correlated</div>
          <div className="text-2xl font-bold text-cyan-400 mt-1">{data.correlated_events}</div>
        </div>
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
          <div className="text-[11px] uppercase text-slate-400">Sensor Readings</div>
          <div className="text-2xl font-bold text-purple-400 mt-1">{data.sensor_readings_count}</div>
        </div>
      </div>

      <div className="grid lg:grid-cols-2 gap-5">
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
          <h3 className="text-sm font-semibold text-white mb-4">Daily Event Trend</h3>
          {data.trend_daily.length === 0 ? (
            <EmptyState title="No trend data yet" description="Events will populate this chart as cameras detect activity." />
          ) : (
            <div className="flex items-end gap-2 h-44">
              {data.trend_daily.map((d) => (
                <div key={d.date} className="flex-1 flex flex-col items-center gap-1">
                  <span className="text-[10px] text-slate-300">{d.count}</span>
                  <div className="w-full bg-cyan-500/80 rounded-t" style={{ height: `${(d.count / maxDaily) * 120}px`, minHeight: 4 }} />
                  <span className="text-[10px] text-slate-500">{d.date.slice(5)}</span>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
          <h3 className="text-sm font-semibold text-white mb-4">Events by Type</h3>
          {Object.keys(data.by_type).length === 0 ? (
            <EmptyState title="No categorized events" description="Event types appear here after detection." />
          ) : (
            <div className="space-y-2.5">
              {Object.entries(data.by_type).sort((a, b) => b[1] - a[1]).map(([k, v]) => (
                <div key={k} className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-200">{k.replace(/_/g, ' ')}</span>
                    <span className="text-slate-400 font-mono">{v}</span>
                  </div>
                  <div className="h-2 bg-slate-800 rounded-full overflow-hidden">
                    <div className="h-full bg-amber-400 rounded-full" style={{ width: `${(v / maxType) * 100}%` }} />
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
        <h3 className="text-sm font-semibold text-white mb-3">Movement Heatmap ({data.heatmap_points.length} track points)</h3>
        {data.heatmap_points.length === 0 ? (
          <EmptyState title="No movement points recorded" description="Live person trajectories populate this normalized camera-space heatmap." />
        ) : (
          <svg viewBox="0 0 100 56" className="w-full max-w-3xl bg-slate-950 border border-slate-800 rounded-lg">
            {data.heatmap_points.map((pt, i) => (
              <circle key={i} cx={pt[0] * 100} cy={pt[1] * 56} r="1.4" fill="#f97316" fillOpacity="0.28" />
            ))}
          </svg>
        )}
      </div>
    </div>
  );
}
