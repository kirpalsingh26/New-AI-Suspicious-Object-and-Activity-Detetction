import { useEffect, useState } from 'react';
import { apiFetch, ModelStatus } from '../api/client';
import { SeverityBadge } from '../components/SeverityBadge';
import { EmptyState, ErrorState, LoadingState } from '../components/StatusBox';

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

  if (loading) return <LoadingState label="Loading anomaly detector status..." />;
  if (error) return <ErrorState message={error} onRetry={load} />;

  return (
    <div className="space-y-5">
      <div>
        <h2 className="text-xl font-bold text-white">Anomalies (LSTM Autoencoder)</h2>
        <p className="text-xs text-slate-400">Sequence reconstruction scoring with adaptive threshold updated by operator feedback</p>
      </div>

      {model && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <span className="text-sm font-semibold text-white">LSTM Autoencoder Status</span>
              <SeverityBadge value={model.status} />
            </div>
            <p className="text-xs text-slate-400 max-w-2xl">{model.details}</p>
          </div>
          <div className="text-right">
            <div className="text-[11px] uppercase text-slate-400">Adaptive Threshold</div>
            <div className="text-2xl font-bold text-cyan-400">
              {String(model.metrics_json?.threshold ?? '—')}
            </div>
          </div>
        </div>
      )}

      <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
        <h3 className="text-sm font-semibold text-white mb-3">Recent Anomaly Events (30 days)</h3>
        {anomalies.length === 0 ? (
          <EmptyState
            title="No anomaly events recorded"
            description="Train ml/train/train_anomaly_lstm.py on normal camera sequences to activate live LSTM scoring. Reviewing anomaly alerts on Incidents adapts the threshold automatically."
          />
        ) : (
          <div className="space-y-2">
            {anomalies.map((a) => (
              <div key={a.id} className="bg-slate-950 border border-slate-800 rounded-lg p-3 flex items-center justify-between gap-3">
                <div>
                  <p className="text-sm text-slate-100">{a.summary_text}</p>
                  <p className="text-[11px] text-slate-500 mt-0.5">Cam {a.camera_id} · {new Date(a.created_at).toLocaleString()}</p>
                </div>
                <span className="text-xs font-mono text-amber-300 bg-amber-950/50 border border-amber-700/50 px-2 py-1 rounded">
                  score {a.confidence.toFixed(2)}
                </span>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
