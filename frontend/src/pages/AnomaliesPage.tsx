import { useEffect, useState } from 'react';
import { apiFetch, ModelStatus } from '../api/client';
import { SeverityBadge } from '../components/SeverityBadge';
import { EmptyState, ErrorState, LoadingState } from '../components/StatusBox';
import { Badge, Card, CardHeader, Table, TableBody, TableHead, TableRow, TableTd, TableTh } from '../components/ui';
import { formatIST } from '../utils/time';

interface AnomalyItem {
  id: number;
  camera_id: number;
  confidence: number;
  summary_text: string;
  created_at: string;
}

export function AnomaliesPage() {
  const [model, setModel] = useState<ModelStatus | null>(null);
  const [anomalies, setAnomalies] = useState<AnomalyItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const load = async () => {
    try {
      const [models, analytics] = await Promise.all([
        apiFetch<ModelStatus[]>('/api/models'),
        apiFetch<{ recent_anomalies: AnomalyItem[] }>('/api/analytics?days=30'),
      ]);
      setModel(models.find((m) => m.model_key === 'anomaly') || null);
      setAnomalies(analytics.recent_anomalies);
      setError('');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed loading anomaly data');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  if (loading) return <LoadingState label="Loading anomaly detector status…" />;
  if (error) return <ErrorState message={error} onRetry={load} />;

  return (
    <div className="space-y-6">
      <header>
        <h1 className="font-display text-[30px] font-semibold text-ink leading-tight">Anomalies</h1>
        <p className="text-[14.5px] text-muted mt-1">
          LSTM autoencoder sequence scoring with an adaptive threshold calibrated from operator feedback.
        </p>
      </header>

      {model && (
        <Card>
          <div className="flex flex-wrap items-start justify-between gap-6">
            <div className="space-y-2 max-w-2xl">
              <div className="flex flex-wrap items-center gap-2.5">
                <h2 className="text-[16px] font-semibold text-ink">LSTM Autoencoder</h2>
                <SeverityBadge value={model.status} />
              </div>
              <p className="text-[14px] text-muted leading-relaxed">{model.details}</p>
            </div>
            <div className="bg-subtle border border-line rounded-xl px-5 py-3 text-right shrink-0">
              <div className="text-[12px] font-medium uppercase tracking-wider text-muted">Adaptive threshold</div>
              <div className="text-[28px] font-semibold text-accent leading-tight mt-0.5">
                {String(model.metrics_json?.threshold ?? '—')}
              </div>
            </div>
          </div>
        </Card>
      )}

      <Card>
        <CardHeader
          title="Recent anomaly events (30 days)"
          subtitle="Review anomaly alerts on the Incidents page to raise or lower the threshold automatically"
        />
        {anomalies.length === 0 ? (
          <EmptyState
            title="No anomaly events recorded"
            description="Train ml/train/train_anomaly_lstm.py on normal camera sequences to activate live LSTM scoring."
          />
        ) : (
          <Table>
            <TableHead>
              <tr>
                <TableTh>Summary</TableTh>
                <TableTh>Score</TableTh>
                <TableTh>Camera</TableTh>
                <TableTh>Time</TableTh>
              </tr>
            </TableHead>
            <TableBody>
              {anomalies.map((a) => (
                <TableRow key={a.id}>
                  <TableTd className="max-w-lg">{a.summary_text}</TableTd>
                  <TableTd>
                    <Badge tone="medium">{a.confidence.toFixed(2)}</Badge>
                  </TableTd>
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
    </div>
  );
}
