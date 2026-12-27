import { useEffect, useState } from 'react';
import { Save, Trash2 } from 'lucide-react';
import { apiFetch, User } from '../api/client';
import { ErrorState, LoadingState } from '../components/StatusBox';

interface AuditRow {
  id: number;
  username: string;
  action: string;
  resource_type: string;
  resource_id: string | null;
  created_at: string;
}

export function SettingsPage({ user }: { user: User }) {
  const [config, setConfig] = useState<Record<string, any> | null>(null);
  const [audit, setAudit] = useState<AuditRow[]>([]);
  const [savedMsg, setSavedMsg] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const isAdmin = user.role === 'admin';

  const load = async () => {
    try {
      const cfg = await apiFetch<Record<string, any>>('/api/settings');
      setConfig(cfg);
      if (user.role === 'admin' || user.role === 'operator') {
        const logs = await apiFetch<AuditRow[]>('/api/audit-logs?limit=50');
        setAudit(logs);
      }
      setError('');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed loading settings');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  const savePatch = async () => {
    if (!config) return;
    setSavedMsg('');
    try {
      await apiFetch('/api/settings', {
        method: 'PATCH',
        body: JSON.stringify({
          patch: {
            system: {
              target_fps: Number(config.system.target_fps),
              frame_skip: Number(config.system.frame_skip),
              privacy_blur_faces: Boolean(config.system.privacy_blur_faces),
              alert_cooldown_seconds: Number(config.system.alert_cooldown_seconds),
              evidence_retention_days: Number(config.system.evidence_retention_days),
            },
            models: {
              detector: { confidence: Number(config.models.detector.confidence) },
              anomaly: { threshold: Number(config.models.anomaly.threshold) },
            },
            rules: {
              intrusion: { dwell_seconds: Number(config.rules.intrusion.dwell_seconds) },
              loitering: { dwell_seconds: Number(config.rules.loitering.dwell_seconds) },
              abandoned_object: { still_seconds: Number(config.rules.abandoned_object.still_seconds) },
            },
          },
        }),
      });
      setSavedMsg('Saved to config/settings.yaml');
      load();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed saving settings');
    }
  };

  const cleanupEvidence = async () => {
    try {
      const res = await apiFetch<{ removed: number }>('/api/evidence/cleanup', { method: 'POST' });
      setSavedMsg(`Cleaned up ${res.removed} expired evidence item(s).`);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Cleanup failed');
    }
  };

  if (loading) return <LoadingState label="Loading settings..." />;
  if (error) return <ErrorState message={error} onRetry={load} />;
  if (!config) return null;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-white">Settings & Audit Log</h2>
          <p className="text-xs text-slate-400">Thresholds, privacy blur, retention & cooldown persisted in <code className="text-slate-300">config/settings.yaml</code></p>
        </div>
        {isAdmin && (
          <div className="flex gap-2">
            <button onClick={cleanupEvidence} className="inline-flex items-center gap-1.5 bg-slate-800 hover:bg-slate-700 text-xs text-slate-200 px-3 py-2 rounded-lg cursor-pointer">
              <Trash2 className="w-3.5 h-3.5" /> Cleanup Expired Evidence
            </button>
            <button onClick={savePatch} className="inline-flex items-center gap-1.5 bg-cyan-600 hover:bg-cyan-500 text-xs font-semibold text-white px-4 py-2 rounded-lg cursor-pointer">
              <Save className="w-3.5 h-3.5" /> Save Settings
            </button>
          </div>
        )}
      </div>

      {savedMsg && <div className="text-xs text-emerald-300 bg-emerald-950/50 border border-emerald-700/60 rounded-lg px-3 py-2">{savedMsg}</div>}

      <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-4">
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-3">
          <h3 className="text-xs font-semibold uppercase text-slate-400">System</h3>
          <label className="block text-xs text-slate-300">
            Target FPS
            <input type="number" disabled={!isAdmin} value={config.system.target_fps} onChange={(e) => setConfig({ ...config, system: { ...config.system, target_fps: e.target.value } })} className="mt-1 w-full bg-slate-950 border border-slate-700 rounded px-2.5 py-1.5 text-white" />
          </label>
          <label className="block text-xs text-slate-300">
            Frame Skip (1 = every frame)
            <input type="number" min={1} max={10} disabled={!isAdmin} value={config.system.frame_skip} onChange={(e) => setConfig({ ...config, system: { ...config.system, frame_skip: e.target.value } })} className="mt-1 w-full bg-slate-950 border border-slate-700 rounded px-2.5 py-1.5 text-white" />
          </label>
          <label className="block text-xs text-slate-300">
            Alert Cooldown (seconds)
            <input type="number" disabled={!isAdmin} value={config.system.alert_cooldown_seconds} onChange={(e) => setConfig({ ...config, system: { ...config.system, alert_cooldown_seconds: e.target.value } })} className="mt-1 w-full bg-slate-950 border border-slate-700 rounded px-2.5 py-1.5 text-white" />
          </label>
          <label className="block text-xs text-slate-300">
            Evidence Retention (days)
            <input type="number" disabled={!isAdmin} value={config.system.evidence_retention_days} onChange={(e) => setConfig({ ...config, system: { ...config.system, evidence_retention_days: e.target.value } })} className="mt-1 w-full bg-slate-950 border border-slate-700 rounded px-2.5 py-1.5 text-white" />
          </label>
          <label className="flex items-center gap-2 text-xs text-slate-200 pt-1">
            <input type="checkbox" disabled={!isAdmin} checked={Boolean(config.system.privacy_blur_faces)} onChange={(e) => setConfig({ ...config, system: { ...config.system, privacy_blur_faces: e.target.checked } })} />
            Privacy: blur detected faces by default
          </label>
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-3">
          <h3 className="text-xs font-semibold uppercase text-slate-400">Model Thresholds</h3>
          <label className="block text-xs text-slate-300">
            YOLO Detector Confidence
            <input type="number" step="0.05" min="0.1" max="0.95" disabled={!isAdmin} value={config.models.detector.confidence} onChange={(e) => setConfig({ ...config, models: { ...config.models, detector: { ...config.models.detector, confidence: e.target.value } } })} className="mt-1 w-full bg-slate-950 border border-slate-700 rounded px-2.5 py-1.5 text-white" />
          </label>
          <label className="block text-xs text-slate-300">
            Anomaly LSTM Threshold
            <input type="number" step="0.05" min="0.3" max="0.99" disabled={!isAdmin} value={config.models.anomaly.threshold} onChange={(e) => setConfig({ ...config, models: { ...config.models, anomaly: { ...config.models.anomaly, threshold: e.target.value } } })} className="mt-1 w-full bg-slate-950 border border-slate-700 rounded px-2.5 py-1.5 text-white" />
          </label>
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-3">
          <h3 className="text-xs font-semibold uppercase text-slate-400">Rule Timers</h3>
          <label className="block text-xs text-slate-300">
            Intrusion Dwell (s)
            <input type="number" step="0.5" disabled={!isAdmin} value={config.rules.intrusion.dwell_seconds} onChange={(e) => setConfig({ ...config, rules: { ...config.rules, intrusion: { ...config.rules.intrusion, dwell_seconds: e.target.value } } })} className="mt-1 w-full bg-slate-950 border border-slate-700 rounded px-2.5 py-1.5 text-white" />
          </label>
          <label className="block text-xs text-slate-300">
            Loitering Dwell (s)
            <input type="number" disabled={!isAdmin} value={config.rules.loitering.dwell_seconds} onChange={(e) => setConfig({ ...config, rules: { ...config.rules, loitering: { ...config.rules.loitering, dwell_seconds: e.target.value } } })} className="mt-1 w-full bg-slate-950 border border-slate-700 rounded px-2.5 py-1.5 text-white" />
          </label>
          <label className="block text-xs text-slate-300">
            Abandoned Object Still (s)
            <input type="number" disabled={!isAdmin} value={config.rules.abandoned_object.still_seconds} onChange={(e) => setConfig({ ...config, rules: { ...config.rules, abandoned_object: { ...config.rules.abandoned_object, still_seconds: e.target.value } } })} className="mt-1 w-full bg-slate-950 border border-slate-700 rounded px-2.5 py-1.5 text-white" />
          </label>
        </div>
      </div>

      {(user.role === 'admin' || user.role === 'operator') && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
          <h3 className="text-sm font-semibold text-white mb-3">Recent Audit Log</h3>
          <div className="overflow-x-auto max-h-64 overflow-y-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="text-left text-slate-400 border-b border-slate-800">
                  <th className="py-1.5 pr-3">Time</th>
                  <th className="py-1.5 pr-3">User</th>
                  <th className="py-1.5 pr-3">Action</th>
                  <th className="py-1.5">Resource</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {audit.map((a) => (
                  <tr key={a.id}>
                    <td className="py-1.5 pr-3 text-slate-400">{new Date(a.created_at).toLocaleString()}</td>
                    <td className="py-1.5 pr-3 text-slate-200">{a.username}</td>
                    <td className="py-1.5 pr-3 font-mono text-cyan-300">{a.action}</td>
                    <td className="py-1.5 text-slate-400">{a.resource_type} {a.resource_id ?? ''}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
