import { useEffect, useState } from 'react';
import { Save, Trash2 } from 'lucide-react';
import { apiFetch, User } from '../api/client';
import { ErrorState, LoadingState } from '../components/StatusBox';
import { formatIST } from '../utils/time';
import {
  Button,
  Card,
  CardHeader,
  Table,
  TableBody,
  TableHead,
  TableRow,
  TableTd,
  TableTh,
  Toggle,
} from '../components/ui';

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
              mirror_webcam: Boolean(config.system.mirror_webcam ?? true),
              alert_cooldown_seconds: Number(config.system.alert_cooldown_seconds),
              evidence_retention_days: Number(config.system.evidence_retention_days),
            },
            models: {
              detector: { confidence: Number(config.models.detector.confidence) },
              anomaly: { threshold: Number(config.models.anomaly.threshold) },
              gemini_verifier: {
                enabled: Boolean(config.models.gemini_verifier?.enabled ?? false),
                model: String(config.models.gemini_verifier?.model ?? 'gemini-3.8-flash'),
                max_frames: Math.max(4, Math.min(8, Number(config.models.gemini_verifier?.max_frames ?? 6))),
                daily_call_limit: Number(config.models.gemini_verifier?.daily_call_limit ?? 50),
                per_event_cooldown_seconds: Number(config.models.gemini_verifier?.per_event_cooldown_seconds ?? 30),
                blur_faces_before_upload: Boolean(config.models.gemini_verifier?.blur_faces_before_upload ?? true),
              },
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

  if (loading) return <LoadingState label="Loading settings…" />;
  if (error) return <ErrorState message={error} onRetry={load} />;
  if (!config) return null;

  const inputCls =
    'mt-1.5 w-full bg-page border border-line rounded-lg px-3 py-2 text-[14px] text-ink focus:outline-none focus:border-accent disabled:opacity-60';

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="font-display text-[30px] font-semibold text-ink leading-tight">Settings</h1>
          <p className="text-[14.5px] text-muted mt-1">
            Thresholds, camera mirroring, privacy blur, retention, and cooldown saved to{' '}
            <code className="text-ink bg-subtle px-1 rounded">config/settings.yaml</code>.
          </p>
        </div>
        {isAdmin && (
          <div className="flex flex-wrap gap-2">
            <Button variant="secondary" onClick={cleanupEvidence}>
              <Trash2 className="w-4 h-4" />
              Cleanup expired evidence
            </Button>
            <Button variant="primary" onClick={savePatch}>
              <Save className="w-4 h-4" />
              Save settings
            </Button>
          </div>
        )}
      </header>

      {savedMsg && (
        <div className="text-[13.5px] text-low bg-low-soft border border-low/30 rounded-xl px-4 py-2.5 font-medium">
          {savedMsg}
        </div>
      )}

      <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-5">
        <Card className="space-y-4">
          <CardHeader title="System" className="mb-1" />
          <label className="block text-[13px] font-medium text-ink">
            Target FPS
            <input
              type="number"
              disabled={!isAdmin}
              value={config.system.target_fps}
              onChange={(e) => setConfig({ ...config, system: { ...config.system, target_fps: e.target.value } })}
              className={inputCls}
            />
          </label>
          <label className="block text-[13px] font-medium text-ink">
            Frame skip (1 = every frame)
            <input
              type="number"
              min={1}
              max={10}
              disabled={!isAdmin}
              value={config.system.frame_skip}
              onChange={(e) => setConfig({ ...config, system: { ...config.system, frame_skip: e.target.value } })}
              className={inputCls}
            />
          </label>
          <label className="block text-[13px] font-medium text-ink">
            Alert cooldown (seconds)
            <input
              type="number"
              disabled={!isAdmin}
              value={config.system.alert_cooldown_seconds}
              onChange={(e) =>
                setConfig({ ...config, system: { ...config.system, alert_cooldown_seconds: e.target.value } })
              }
              className={inputCls}
            />
          </label>
          <label className="block text-[13px] font-medium text-ink">
            Evidence retention (days)
            <input
              type="number"
              disabled={!isAdmin}
              value={config.system.evidence_retention_days}
              onChange={(e) =>
                setConfig({ ...config, system: { ...config.system, evidence_retention_days: e.target.value } })
              }
              className={inputCls}
            />
          </label>
          <div className="pt-2 border-t border-line space-y-3">
            <Toggle
              label="Blur detected faces by default"
              disabled={!isAdmin}
              checked={Boolean(config.system.privacy_blur_faces)}
              onChange={(next) => setConfig({ ...config, system: { ...config.system, privacy_blur_faces: next } })}
            />
            <Toggle
              label="Mirror webcam horizontally"
              disabled={!isAdmin}
              checked={Boolean(config.system.mirror_webcam ?? true)}
              onChange={(next) => setConfig({ ...config, system: { ...config.system, mirror_webcam: next } })}
            />
          </div>
        </Card>

        <Card className="space-y-4">
          <CardHeader title="Model thresholds" className="mb-1" />
          <label className="block text-[13px] font-medium text-ink">
            YOLO detector confidence
            <input
              type="number"
              step="0.05"
              min="0.1"
              max="0.95"
              disabled={!isAdmin}
              value={config.models.detector.confidence}
              onChange={(e) =>
                setConfig({
                  ...config,
                  models: { ...config.models, detector: { ...config.models.detector, confidence: e.target.value } },
                })
              }
              className={inputCls}
            />
          </label>
          <label className="block text-[13px] font-medium text-ink">
            Anomaly LSTM threshold
            <input
              type="number"
              step="0.05"
              min="0.3"
              max="0.99"
              disabled={!isAdmin}
              value={config.models.anomaly.threshold}
              onChange={(e) =>
                setConfig({
                  ...config,
                  models: { ...config.models, anomaly: { ...config.models.anomaly, threshold: e.target.value } },
                })
              }
              className={inputCls}
            />
          </label>
        </Card>

        <Card className="space-y-4">
          <CardHeader title="Rule timers" className="mb-1" />
          <label className="block text-[13px] font-medium text-ink">
            Intrusion dwell (seconds)
            <input
              type="number"
              step="0.5"
              disabled={!isAdmin}
              value={config.rules.intrusion.dwell_seconds}
              onChange={(e) =>
                setConfig({
                  ...config,
                  rules: { ...config.rules, intrusion: { ...config.rules.intrusion, dwell_seconds: e.target.value } },
                })
              }
              className={inputCls}
            />
          </label>
          <label className="block text-[13px] font-medium text-ink">
            Loitering dwell (seconds)
            <input
              type="number"
              disabled={!isAdmin}
              value={config.rules.loitering.dwell_seconds}
              onChange={(e) =>
                setConfig({
                  ...config,
                  rules: { ...config.rules, loitering: { ...config.rules.loitering, dwell_seconds: e.target.value } },
                })
              }
              className={inputCls}
            />
          </label>
          <label className="block text-[13px] font-medium text-ink">
            Abandoned object still (seconds)
            <input
              type="number"
              disabled={!isAdmin}
              value={config.rules.abandoned_object.still_seconds}
              onChange={(e) =>
                setConfig({
                  ...config,
                  rules: {
                    ...config.rules,
                    abandoned_object: { ...config.rules.abandoned_object, still_seconds: e.target.value },
                  },
                })
              }
              className={inputCls}
            />
          </label>
        </Card>
      </div>

      <Card className="space-y-4">
        <CardHeader
          title="Gemini second-stage verifier"
          subtitle="Optional async review on 4–8 key frames when a local alert fires. Requires GEMINI_API_KEY in .env."
        />
        <div className="grid md:grid-cols-2 lg:grid-cols-4 gap-4 items-end">
          <div className="pb-1.5">
            <Toggle
              label="Enable Gemini verification"
              disabled={!isAdmin}
              checked={Boolean(config.models.gemini_verifier?.enabled ?? false)}
              onChange={(next) =>
                setConfig({
                  ...config,
                  models: {
                    ...config.models,
                    gemini_verifier: { ...(config.models.gemini_verifier || {}), enabled: next },
                  },
                })
              }
            />
          </div>
          <label className="block text-[13px] font-medium text-ink">
            Model ID
            <input
              type="text"
              disabled={!isAdmin}
              value={config.models.gemini_verifier?.model ?? 'gemini-3.8-flash'}
              onChange={(e) =>
                setConfig({
                  ...config,
                  models: {
                    ...config.models,
                    gemini_verifier: { ...(config.models.gemini_verifier || {}), model: e.target.value },
                  },
                })
              }
              className={inputCls}
            />
          </label>
          <label className="block text-[13px] font-medium text-ink">
            Key frames per event (4–8)
            <input
              type="number"
              min={4}
              max={8}
              disabled={!isAdmin}
              value={config.models.gemini_verifier?.max_frames ?? 6}
              onChange={(e) =>
                setConfig({
                  ...config,
                  models: {
                    ...config.models,
                    gemini_verifier: { ...(config.models.gemini_verifier || {}), max_frames: e.target.value },
                  },
                })
              }
              className={inputCls}
            />
          </label>
          <label className="block text-[13px] font-medium text-ink">
            Daily call limit
            <input
              type="number"
              min={1}
              disabled={!isAdmin}
              value={config.models.gemini_verifier?.daily_call_limit ?? 50}
              onChange={(e) =>
                setConfig({
                  ...config,
                  models: {
                    ...config.models,
                    gemini_verifier: { ...(config.models.gemini_verifier || {}), daily_call_limit: e.target.value },
                  },
                })
              }
              className={inputCls}
            />
          </label>
          <label className="block text-[13px] font-medium text-ink">
            Per-event cooldown (seconds)
            <input
              type="number"
              min={0}
              disabled={!isAdmin}
              value={config.models.gemini_verifier?.per_event_cooldown_seconds ?? 30}
              onChange={(e) =>
                setConfig({
                  ...config,
                  models: {
                    ...config.models,
                    gemini_verifier: {
                      ...(config.models.gemini_verifier || {}),
                      per_event_cooldown_seconds: e.target.value,
                    },
                  },
                })
              }
              className={inputCls}
            />
          </label>
          <div className="pb-1.5">
            <Toggle
              label="Blur faces before upload"
              disabled={!isAdmin}
              checked={Boolean(config.models.gemini_verifier?.blur_faces_before_upload ?? true)}
              onChange={(next) =>
                setConfig({
                  ...config,
                  models: {
                    ...config.models,
                    gemini_verifier: { ...(config.models.gemini_verifier || {}), blur_faces_before_upload: next },
                  },
                })
              }
            />
          </div>
        </div>
      </Card>

      {(user.role === 'admin' || user.role === 'operator') && (
        <Card>
          <CardHeader title="Recent audit log" subtitle="Latest 50 system and operator actions" />
          {audit.length === 0 ? (
            <p className="text-[13.5px] text-muted">No audit entries recorded yet.</p>
          ) : (
            <div className="max-h-72 overflow-y-auto">
              <Table>
                <TableHead>
                  <tr>
                    <TableTh>Time</TableTh>
                    <TableTh>User</TableTh>
                    <TableTh>Action</TableTh>
                    <TableTh>Resource</TableTh>
                  </tr>
                </TableHead>
                <TableBody>
                  {audit.map((a) => (
                    <TableRow key={a.id}>
                      <TableTd className="text-[13px] text-muted whitespace-nowrap">
                        {formatIST(a.created_at)}
                      </TableTd>
                      <TableTd className="font-medium">{a.username}</TableTd>
                      <TableTd className="font-mono text-[13px] text-accent">{a.action}</TableTd>
                      <TableTd className="text-muted text-[13px]">
                        {a.resource_type} {a.resource_id ?? ''}
                      </TableTd>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </div>
          )}
        </Card>
      )}
    </div>
  );
}
