import { useEffect, useState } from 'react';
import { apiFetch, ModelStatus } from '../api/client';
import { SeverityBadge } from '../components/SeverityBadge';
import { ErrorState, LoadingState } from '../components/StatusBox';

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

  if (loading) return <LoadingState label="Inspecting active models..." />;
  if (error) return <ErrorState message={error} onRetry={load} />;

  return (
    <div className="space-y-5">
      <div>
        <h2 className="text-xl font-bold text-white">Model Performance & Availability</h2>
        <p className="text-xs text-slate-400">Honest runtime status behind common interfaces — missing custom weights are clearly marked proxy/unavailable, never faked.</p>
      </div>

      <div className="grid md:grid-cols-2 xl:grid-cols-3 gap-4">
        {models.map((m) => (
          <div key={m.model_key} className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-2.5 flex flex-col">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-sm font-bold text-white uppercase tracking-wide">{m.model_key}</h3>
              <SeverityBadge value={m.status} />
            </div>
            <div className="text-xs text-slate-400">
              Provider: <span className="text-slate-200">{m.provider}</span> · Version: <span className="text-slate-200">{m.version}</span>
            </div>
            <p className="text-xs text-slate-300 leading-relaxed flex-1">{m.details}</p>
            {m.file_path && (
              <div className="text-[10px] font-mono text-slate-500 truncate" title={m.file_path}>
                {m.file_path}
              </div>
            )}
            {m.metrics_json && Object.keys(m.metrics_json).length > 0 && (
              <pre className="text-[10px] bg-slate-950 border border-slate-800 rounded p-2 text-cyan-200 overflow-x-auto">
                {JSON.stringify(m.metrics_json, null, 2)}
              </pre>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}
