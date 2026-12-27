import { useEffect, useState } from 'react';
import { apiFetch, ModelStatus } from '../api/client';
import { SeverityBadge } from '../components/SeverityBadge';
import { ErrorState, LoadingState } from '../components/StatusBox';
import { Card } from '../components/ui';

export function ModelPerformancePage() {
  const [models, setModels] = useState<ModelStatus[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const load = async () => {
    try {
      const list = await apiFetch<ModelStatus[]>('/api/models');
      setModels(list);
      setError('');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed loading model statuses');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  if (loading) return <LoadingState label="Inspecting active models…" />;
  if (error) return <ErrorState message={error} onRetry={load} />;

  return (
    <div className="space-y-6">
      <header>
        <h1 className="font-display text-[30px] font-semibold text-ink leading-tight">Model Performance</h1>
        <p className="text-[14.5px] text-muted mt-1">
          Honest runtime status behind common interfaces — missing custom weights are clearly marked proxy or unavailable.
        </p>
      </header>

      <div className="grid md:grid-cols-2 xl:grid-cols-3 gap-5">
        {models.map((m) => (
          <Card key={m.model_key} className="flex flex-col gap-3">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-[15px] font-semibold text-ink capitalize">
                {m.model_key.replace(/_/g, ' ')}
              </h2>
              <SeverityBadge value={m.status} />
            </div>
            <div className="text-[13px] text-muted">
              Provider: <span className="text-ink font-medium">{m.provider}</span> · Version:{' '}
              <span className="text-ink font-medium">{m.version}</span>
            </div>
            <p className="text-[13.5px] text-ink/90 leading-relaxed flex-1">{m.details}</p>
            {m.file_path && (
              <div
                className="text-[11.5px] font-mono text-muted truncate bg-subtle px-2.5 py-1.5 rounded-lg border border-line"
                title={m.file_path}
              >
                {m.file_path}
              </div>
            )}
            {m.metrics_json && Object.keys(m.metrics_json).length > 0 && (
              <pre className="text-[11.5px] bg-subtle border border-line rounded-lg p-3 text-ink overflow-x-auto">
                {JSON.stringify(m.metrics_json, null, 2)}
              </pre>
            )}
          </Card>
        ))}
      </div>
    </div>
  );
}
