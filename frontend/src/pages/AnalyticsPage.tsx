import { useEffect, useState } from 'react';
import { apiFetch } from '../api/client';
import { EmptyState, ErrorState, LoadingState } from '../components/StatusBox';
import { Card, CardHeader } from '../components/ui';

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

  if (loading) return <LoadingState label="Computing analytics from stored data…" />;
  if (error) return <ErrorState message={error} onRetry={() => load(days)} />;
  if (!data) return null;

  const maxDaily = Math.max(1, ...data.trend_daily.map((x) => x.count));
  const maxType = Math.max(1, ...Object.values(data.by_type));

  const kpis = [
    { label: 'Total events', value: data.total_events, sub: `Last ${data.days} days` },
    {
      label: 'False-alert rate',
      value: data.false_alert_rate !== null ? `${(data.false_alert_rate * 100).toFixed(1)}%` : 'N/A',
      sub: `${data.reviewed_alerts} reviewed alert(s)`,
    },
    { label: 'Cross-camera correlated', value: data.correlated_events, sub: 'Shared zone & window' },
    { label: 'Sensor readings', value: data.sensor_readings_count, sub: 'PIR & ultrasonic stored' },
  ];

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="font-display text-[30px] font-semibold text-ink leading-tight">Analytics</h1>
          <p className="text-[14.5px] text-muted mt-1">
            Aggregated directly from stored SQLite events, operator reviews, and tracked trajectories.
          </p>
        </div>
        <select
          aria-label="Date range"
          value={days}
          onChange={(e) => setDays(Number(e.target.value))}
          className="bg-card border border-line rounded-lg px-3 py-2 text-[13.5px] text-ink focus:outline-none focus:border-accent"
        >
          <option value={7}>Last 7 days</option>
          <option value={30}>Last 30 days</option>
          <option value={90}>Last 90 days</option>
        </select>
      </header>

      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        {kpis.map((k) => (
          <Card key={k.label}>
            <div className="text-[13px] font-medium text-muted">{k.label}</div>
            <div className="text-[30px] font-semibold tracking-tight text-ink mt-1.5">{k.value}</div>
            <div className="text-[12.5px] text-muted mt-1">{k.sub}</div>
          </Card>
        ))}
      </div>

      <div className="grid lg:grid-cols-2 gap-6">
        <Card>
          <CardHeader title="Daily event trend" subtitle="Events captured per day" />
          {data.trend_daily.length === 0 ? (
            <EmptyState title="No trend data yet" description="Events will populate this chart as cameras detect activity." />
          ) : (
            <div className="flex items-end gap-3 h-48 pt-4">
              {data.trend_daily.map((d) => (
                <div key={d.date} className="flex-1 flex flex-col items-center gap-1.5">
                  <span className="text-[12px] text-ink font-medium">{d.count}</span>
                  <div
                    className="w-full max-w-[44px] bg-accent rounded-t-md"
                    style={{ height: `${(d.count / maxDaily) * 130}px`, minHeight: 6 }}
                  />
                  <span className="text-[11.5px] text-muted">{d.date.slice(5)}</span>
                </div>
              ))}
            </div>
          )}
        </Card>

        <Card>
          <CardHeader title="Events by type" subtitle="Rule and model distribution" />
          {Object.keys(data.by_type).length === 0 ? (
            <EmptyState title="No categorized events" description="Event types appear here after detection." />
          ) : (
            <div className="space-y-3">
              {Object.entries(data.by_type)
                .sort((a, b) => b[1] - a[1])
                .map(([k, v]) => (
                  <div key={k} className="space-y-1">
                    <div className="flex justify-between text-[13.5px]">
                      <span className="text-ink capitalize">{k.replace(/_/g, ' ')}</span>
                      <span className="text-muted font-mono text-[13px]">{v}</span>
                    </div>
                    <div className="h-2 bg-subtle rounded-full overflow-hidden border border-line/60">
                      <div className="h-full bg-high rounded-full" style={{ width: `${(v / maxType) * 100}%` }} />
                    </div>
                  </div>
                ))}
            </div>
          )}
        </Card>
      </div>

      <Card>
        <CardHeader
          title="Movement heatmap"
          subtitle={`${data.heatmap_points.length} normalized trajectory point(s)`}
        />
        {data.heatmap_points.length === 0 ? (
          <EmptyState
            title="No movement points recorded"
            description="Live person trajectories populate this normalized camera-space heatmap."
          />
        ) : (
          <svg viewBox="0 0 100 56" className="w-full max-w-3xl bg-subtle border border-line rounded-xl">
            {data.heatmap_points.map((pt, i) => (
              <circle key={i} cx={pt[0] * 100} cy={pt[1] * 56} r="1.4" fill="#A94F30" fillOpacity="0.24" />
            ))}
          </svg>
        )}
      </Card>
    </div>
  );
}
