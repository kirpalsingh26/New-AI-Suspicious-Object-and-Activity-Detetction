import { useEffect, useState } from 'react';
import { ArrowRight, CheckCircle2, Cpu, Radio } from 'lucide-react';
import { Alert, apiFetch, authMediaUrl, ModelStatus } from '../api/client';
import { SeverityBadge } from '../components/SeverityBadge';
import { formatIST } from '../utils/time';
import { EmptyState, ErrorState, LoadingState } from '../components/StatusBox';
import {
  Badge,
  Button,
  Card,
  CardHeader,
  Modal,
  Table,
  TableBody,
  TableHead,
  TableRow,
  TableTd,
  TableTh,
} from '../components/ui';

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
  const [models, setModels] = useState<ModelStatus[]>([]);
  const [selectedAlert, setSelectedAlert] = useState<Alert | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const load = async () => {
    setError('');
    try {
      const [s, inc, mods] = await Promise.all([
        apiFetch<Summary>('/api/dashboard/summary'),
        apiFetch<{ items: Alert[] }>('/api/incidents?page=1&page_size=8'),
        apiFetch<ModelStatus[]>('/api/models'),
      ]);
      setSummary(s);
      setAlerts(inc.items);
      setModels(mods);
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

  if (loading) return <LoadingState label="Loading overview…" />;
  if (error) return <ErrorState message={error} onRetry={load} />;
  if (!summary) return null;

  const readyModels = models.filter((m) => m.status === 'ready').length;
  const proxyModels = models.filter((m) => m.status === 'proxy').length;
  const unavailableModels = models.filter((m) => m.status === 'unavailable' || m.status === 'error').length;

  const metrics = [
    {
      label: 'Cameras online',
      value: `${summary.online_cameras} / ${summary.total_cameras}`,
      detail: `${summary.avg_fps.toFixed(1)} avg FPS`,
      target: 'live',
    },
    {
      label: 'People live',
      value: String(summary.live_people_count),
      detail: 'Active across online streams',
      target: 'activities',
    },
    {
      label: 'Open alerts',
      value: String(summary.open_alerts),
      detail:
        summary.critical_open_alerts > 0
          ? `${summary.critical_open_alerts} critical requiring review`
          : 'No unacknowledged critical alerts',
      critical: summary.critical_open_alerts > 0,
      target: 'incidents',
    },
    {
      label: 'Events (24 hours)',
      value: String(summary.events_24h),
      detail: `Anomaly threshold ${summary.anomaly_threshold.toFixed(2)}`,
      target: 'analytics',
    },
  ];

  const ev = selectedAlert?.evidence?.[0];

  return (
    <div className="space-y-8">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="font-display text-[30px] font-semibold text-ink leading-tight">Overview</h1>
          <p className="text-[14.5px] text-muted mt-1">
            Calm view of active cameras, recent alerts, and live model health.
          </p>
        </div>
        <Button variant="primary" onClick={() => onNavigate('live')}>
          Open Live Surveillance
          <ArrowRight className="w-4 h-4" />
        </Button>
      </header>

      {/* 4 Key Numbers */}
      <section aria-label="Key metrics" className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        {metrics.map((m) => (
          <button
            key={m.label}
            type="button"
            onClick={() => onNavigate(m.target)}
            className={`text-left bg-card border rounded-xl p-5 card-shadow hover:border-line-strong ui-transition cursor-pointer ${
              m.critical ? 'border-critical/50' : 'border-line'
            }`}
          >
            <div className="text-[13px] font-medium text-muted">{m.label}</div>
            <div className={`text-[30px] font-semibold tracking-tight mt-1.5 ${m.critical ? 'text-critical' : 'text-ink'}`}>
              {m.value}
            </div>
            <div className="text-[12.5px] text-muted mt-1">{m.detail}</div>
          </button>
        ))}
      </section>

      <div className="grid lg:grid-cols-3 gap-6 items-start">
        {/* Recent Alerts */}
        <Card className="lg:col-span-2">
          <CardHeader
            title="Recent alerts"
            subtitle="Click any row to inspect details and evidence"
            action={
              <Button variant="ghost" size="sm" onClick={() => onNavigate('incidents')}>
                View all
                <ArrowRight className="w-3.5 h-3.5" />
              </Button>
            }
          />
          {alerts.length === 0 ? (
            <EmptyState
              title="No alerts recorded yet"
              description="Add a camera or upload a video in Live Surveillance and configure a restricted zone to start generating alerts."
            />
          ) : (
            <Table>
              <TableHead>
                <tr>
                  <TableTh>Event</TableTh>
                  <TableTh>Severity</TableTh>
                  <TableTh>Status</TableTh>
                  <TableTh>Camera</TableTh>
                  <TableTh>Time</TableTh>
                </tr>
              </TableHead>
              <TableBody>
                {alerts.map((a) => (
                  <TableRow key={a.id} onClick={() => setSelectedAlert(a)} className="cursor-pointer">
                    <TableTd>
                      <div className="font-medium text-ink">{a.title}</div>
                      <div className="text-[12px] text-muted">Alert #{a.id}</div>
                    </TableTd>
                    <TableTd><SeverityBadge value={a.severity} /></TableTd>
                    <TableTd><SeverityBadge value={a.status} /></TableTd>
                    <TableTd className="text-muted">Cam {a.camera_id}</TableTd>
                    <TableTd className="text-[13px] text-muted whitespace-nowrap">
                      {formatIST(a.created_at)}
                    </TableTd>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}
        </Card>

        {/* System Status */}
        <Card>
          <CardHeader
            title="System status"
            subtitle="Measured runtime health — no simulated detections"
          />
          <div className="space-y-4">
            <div className="flex items-start gap-3 pb-4 border-b border-line">
              <CheckCircle2 className="w-4 h-4 text-low shrink-0 mt-0.5" />
              <div className="min-w-0 flex-1">
                <div className="text-[14px] font-medium text-ink">Vision models</div>
                <div className="text-[12.5px] text-muted mt-1 flex flex-wrap gap-1.5">
                  <Badge tone="low">{readyModels} ready</Badge>
                  {proxyModels > 0 && <Badge tone="medium">{proxyModels} proxy</Badge>}
                  {unavailableModels > 0 && <Badge tone="neutral">{unavailableModels} unavailable</Badge>}
                </div>
              </div>
            </div>

            <div className="flex items-start gap-3 pb-4 border-b border-line">
              <Radio className="w-4 h-4 text-accent shrink-0 mt-0.5" />
              <div className="min-w-0 flex-1">
                <div className="text-[14px] font-medium text-ink">Hardware sensors</div>
                <p className="text-[13px] text-muted mt-0.5">
                  {summary.total_sensors} registered
                  {summary.simulated_sensors > 0 ? ` (${summary.simulated_sensors} simulated)` : ''}
                </p>
              </div>
            </div>

            <div className="flex items-start gap-3">
              <Cpu className="w-4 h-4 text-muted shrink-0 mt-0.5" />
              <div className="min-w-0 flex-1">
                <div className="text-[14px] font-medium text-ink">Active pipelines</div>
                <p className="text-[13px] text-muted mt-0.5">
                  {summary.online_cameras} streaming · {summary.avg_fps.toFixed(1)} avg FPS
                </p>
              </div>
            </div>

            <div className="pt-2 space-y-1.5">
              {models.slice(0, 6).map((m) => (
                <div key={m.model_key} className="flex items-center justify-between text-[13px] py-1">
                  <span className="text-ink capitalize">{m.model_key.replace(/_/g, ' ')}</span>
                  <SeverityBadge value={m.status} />
                </div>
              ))}
            </div>

            <Button variant="secondary" size="sm" className="w-full" onClick={() => onNavigate('models')}>
              Inspect all models
            </Button>
          </div>
        </Card>
      </div>

      {/* Incident Details Side Panel */}
      <Modal
        open={Boolean(selectedAlert)}
        onClose={() => setSelectedAlert(null)}
        variant="drawer"
        title={selectedAlert ? selectedAlert.title : 'Incident details'}
        subtitle={selectedAlert ? `Alert #${selectedAlert.id} · Camera ${selectedAlert.camera_id}` : undefined}
      >
        {selectedAlert && (
          <div className="space-y-5">
            <div className="flex flex-wrap items-center gap-2">
              <SeverityBadge value={selectedAlert.severity} />
              <SeverityBadge value={selectedAlert.status} />
              <span className="text-[13px] text-muted">
                Confidence {(selectedAlert.event.confidence * 100).toFixed(0)}%
              </span>
            </div>
            <p className="text-[14px] text-ink leading-relaxed">{selectedAlert.message}</p>
            {ev?.snapshot_path ? (
              <div className="rounded-xl overflow-hidden border border-line bg-subtle">
                <img
                  src={authMediaUrl(`/api/incidents/evidence/${ev.snapshot_path}`)}
                  alt="Alert snapshot"
                  className="w-full max-h-64 object-contain"
                />
              </div>
            ) : (
              <div className="rounded-xl border border-line bg-subtle px-4 py-6 text-center text-[13px] text-muted">
                {selectedAlert.camera_source_type && selectedAlert.camera_source_type !== 'file'
                  ? 'No snapshot (live camera)'
                  : 'No snapshot'}
              </div>
            )}
            <div>
              <div className="text-[12px] font-medium uppercase tracking-wider text-muted mb-1.5">
                Explanation
              </div>
              <pre className="text-[12px] bg-subtle border border-line rounded-lg p-3 overflow-x-auto text-ink">
                {JSON.stringify(selectedAlert.event.explanation_json, null, 2)}
              </pre>
            </div>
            <Button variant="primary" size="sm" onClick={() => { setSelectedAlert(null); onNavigate('incidents'); }}>
              Open in Incidents & Review
            </Button>
          </div>
        )}
      </Modal>
    </div>
  );
}
