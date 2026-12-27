import { useEffect, useState } from 'react';
import { CheckCircle, Download, HelpCircle, XCircle } from 'lucide-react';
import { Alert, apiFetch, authMediaUrl, User } from '../api/client';
import { SeverityBadge } from '../components/SeverityBadge';
import { EmptyState, ErrorState, LoadingState } from '../components/StatusBox';
import {
  Badge,
  Button,
  Card,
  Modal,
  Table,
  TableBody,
  TableHead,
  TableRow,
  TableTd,
  TableTh,
} from '../components/ui';

export function IncidentsPage({ user }: { user: User }) {
  const [items, setItems] = useState<Alert[]>([]);
  const [total, setTotal] = useState(0);
  const [selected, setSelected] = useState<Alert | null>(null);
  const [severity, setSeverity] = useState('');
  const [statusFilter, setStatusFilter] = useState('');
  const [note, setNote] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const canReview = user.role === 'admin' || user.role === 'operator';

  const load = async () => {
    try {
      const q = new URLSearchParams({ page: '1', page_size: '50' });
      if (severity) q.set('severity', severity);
      if (statusFilter) q.set('status', statusFilter);
      const res = await apiFetch<{ total: number; items: Alert[] }>(`/api/incidents?${q.toString()}`);
      setItems(res.items);
      setTotal(res.total);
      if (selected) {
        const refreshed = res.items.find((a) => a.id === selected.id) || null;
        setSelected(refreshed);
      }
      setError('');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed loading incidents');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, [severity, statusFilter]);

  const handleReview = async (alertId: number, decision: 'verified' | 'false_alarm' | 'unresolved') => {
    try {
      await apiFetch(`/api/incidents/${alertId}/review`, {
        method: 'POST',
        body: JSON.stringify({ decision, notes: note }),
      });
      setNote('');
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Review failed');
    }
  };

  const handleExport = () => {
    window.open(authMediaUrl('/api/incidents/export'), '_blank');
  };

  if (loading) return <LoadingState label="Loading incidents…" />;
  if (error) return <ErrorState message={error} onRetry={load} />;

  const ev = selected?.evidence?.[0];

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="font-display text-[30px] font-semibold text-ink leading-tight">Incidents</h1>
          <p className="text-[14.5px] text-muted mt-1">
            {total} recorded alert(s) with snapshots, H.264 clips, SHA-256 hashes, explanations, and review history.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Filter by severity"
            value={severity}
            onChange={(e) => setSeverity(e.target.value)}
            className="bg-card border border-line rounded-lg px-3 py-2 text-[13.5px] text-ink focus:outline-none focus:border-accent"
          >
            <option value="">All severities</option>
            <option value="critical">Critical</option>
            <option value="high">High</option>
            <option value="medium">Medium</option>
            <option value="low">Low</option>
          </select>
          <select
            aria-label="Filter by status"
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            className="bg-card border border-line rounded-lg px-3 py-2 text-[13.5px] text-ink focus:outline-none focus:border-accent"
          >
            <option value="">All statuses</option>
            <option value="open">Open</option>
            <option value="acknowledged">Acknowledged</option>
            <option value="verified">Verified</option>
            <option value="false_alarm">False alarm</option>
            <option value="unresolved">Unresolved</option>
          </select>
          <Button variant="secondary" onClick={handleExport}>
            <Download className="w-4 h-4" />
            Export CSV
          </Button>
        </div>
      </header>

      <Card>
        {items.length === 0 ? (
          <EmptyState
            title="No incidents match these filters"
            description="Alerts triggered by cameras, restricted zones, weapon rules, or anomalies appear here with full evidence."
          />
        ) : (
          <Table>
            <TableHead>
              <tr>
                <TableTh>Alert</TableTh>
                <TableTh>Type</TableTh>
                <TableTh>Severity</TableTh>
                <TableTh>Status</TableTh>
                <TableTh>AI Review</TableTh>
                <TableTh>Confidence</TableTh>
                <TableTh>Camera</TableTh>
                <TableTh>Time</TableTh>
              </tr>
            </TableHead>
            <TableBody>
              {items.map((a) => (
                <TableRow
                  key={a.id}
                  onClick={() => setSelected(a)}
                  className="cursor-pointer"
                >
                  <TableTd>
                    <div className="font-medium text-ink">{a.title}</div>
                    <div className="text-[12px] text-muted">#{a.id}</div>
                  </TableTd>
                  <TableTd className="text-[13px] text-muted">
                    {a.event.event_type.replace(/_/g, ' ')}
                  </TableTd>
                  <TableTd><SeverityBadge value={a.severity} /></TableTd>
                  <TableTd><SeverityBadge value={a.status} /></TableTd>
                  <TableTd>
                    {a.ai_verdict === 'confirmed' && <Badge tone="low">Confirmed</Badge>}
                    {a.ai_verdict === 'rejected' && <Badge tone="high">Rejected · review</Badge>}
                    {a.ai_verdict === 'uncertain' && <Badge tone="medium">Uncertain · review</Badge>}
                    {a.ai_verdict === 'unavailable' && <Badge tone="neutral">AI review unavailable</Badge>}
                    {!a.ai_verdict && <span className="text-[12.5px] text-muted">—</span>}
                  </TableTd>
                  <TableTd className="font-mono text-[13px] text-ink">
                    {(a.event.confidence * 100).toFixed(0)}%
                  </TableTd>
                  <TableTd className="text-muted">Cam {a.camera_id}</TableTd>
                  <TableTd className="text-[13px] text-muted whitespace-nowrap">
                    {new Date(a.created_at).toLocaleString()}
                  </TableTd>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </Card>

      {/* Side-panel incident detail view */}
      <Modal
        open={Boolean(selected)}
        onClose={() => setSelected(null)}
        variant="drawer"
        title={selected ? selected.title : 'Incident details'}
        subtitle={selected ? `Alert #${selected.id} · Camera ${selected.camera_id} · ${new Date(selected.created_at).toLocaleString()}` : undefined}
      >
        {selected && (
          <div className="space-y-5">
            <div className="flex flex-wrap items-center gap-2">
              <SeverityBadge value={selected.severity} />
              <SeverityBadge value={selected.status} />
              <Badge tone="neutral">{(selected.event.confidence * 100).toFixed(0)}% confidence</Badge>
              {selected.event.is_uncertain && <Badge tone="medium">Review required</Badge>}
            </div>

            <p className="text-[14px] text-ink leading-relaxed">{selected.message}</p>

            {selected.event.correlation_group_id && (
              <div className="text-[12.5px] text-accent bg-accent-soft border border-accent/25 rounded-lg px-3 py-2">
                Cross-camera correlation group: <code className="font-mono">{selected.event.correlation_group_id}</code>
              </div>
            )}

            <div className="grid sm:grid-cols-2 gap-3">
              <div className="border border-line rounded-xl overflow-hidden bg-subtle">
                <div className="px-3 py-1.5 text-[12px] font-medium text-muted border-b border-line bg-card">
                  Snapshot
                </div>
                {ev?.snapshot_path ? (
                  <img
                    src={authMediaUrl(`/api/incidents/evidence/${ev.snapshot_path}`)}
                    alt="Incident snapshot"
                    className="w-full h-44 object-contain bg-[#1F1E1C]"
                  />
                ) : (
                  <div className="h-44 flex items-center justify-center text-[13px] text-muted px-3 text-center">
                    {selected.camera_source_type && selected.camera_source_type !== 'file'
                      ? 'No snapshot (live camera)'
                      : 'No snapshot'}
                  </div>
                )}
              </div>
              <div className="border border-line rounded-xl overflow-hidden bg-subtle">
                <div className="px-3 py-1.5 text-[12px] font-medium text-muted border-b border-line bg-card">
                  Evidence clip ({ev?.clip_status || 'none'})
                </div>
                {ev?.clip_path ? (
                  <video
                    src={authMediaUrl(`/api/incidents/evidence/${ev.clip_path}`)}
                    controls
                    className="w-full h-44 bg-[#1F1E1C]"
                  />
                ) : (
                  <div className="h-44 flex items-center justify-center text-[12.5px] text-muted px-3 text-center">
                    {ev?.clip_status === 'pending'
                      ? 'Encoding 5s pre / 10s post H.264 clip…'
                      : 'Clip unavailable'}
                  </div>
                )}
              </div>
            </div>

            {ev?.sha256_hash && (
              <div className="text-[11.5px] text-muted bg-subtle border border-line rounded-lg px-3 py-2 font-mono break-all">
                SHA-256: {ev.sha256_hash}
              </div>
            )}

            <div className="border border-line rounded-xl p-4 bg-subtle/60 space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-[12px] font-medium uppercase tracking-wider text-muted">
                  Gemini second-stage review
                </span>
                <div className="flex items-center gap-1.5">
                  {selected.ai_verdict === 'confirmed' && <Badge tone="low">Confirmed</Badge>}
                  {selected.ai_verdict === 'rejected' && <Badge tone="high">Rejected</Badge>}
                  {selected.ai_verdict === 'uncertain' && <Badge tone="medium">Uncertain</Badge>}
                  {selected.ai_verdict === 'unavailable' && <Badge tone="neutral">AI review unavailable</Badge>}
                  {selected.ai_disagreement && <Badge tone="critical">Disagreement — review</Badge>}
                  {!selected.ai_verdict && <Badge tone="neutral">Not run</Badge>}
                </div>
              </div>
              {selected.ai_review_json ? (
                <div className="space-y-1.5 text-[13.5px] text-ink">
                  {selected.ai_review_json.status === 'unavailable' ? (
                    <p className="text-muted">AI review unavailable — {selected.ai_review_json.reason}</p>
                  ) : (
                    <>
                      {selected.ai_review_json.description && <p>{selected.ai_review_json.description}</p>}
                      {selected.ai_review_json.reason && (
                        <p className="text-muted text-[13px]">Reason: {selected.ai_review_json.reason}</p>
                      )}
                      {selected.ai_review_json.visible_objects && selected.ai_review_json.visible_objects.length > 0 && (
                        <p className="text-[12.5px] text-muted">
                          Visible objects: {selected.ai_review_json.visible_objects.join(', ')}
                        </p>
                      )}
                      <p className="text-[11.5px] text-muted">
                        Model: {selected.ai_review_json.model} · {selected.ai_review_json.frames_sent} frame(s) ·{' '}
                        {selected.ai_review_json.latency_ms} ms
                        {selected.ai_review_json.faces_blurred_before_upload ? ' · faces blurred' : ''}
                      </p>
                    </>
                  )}
                </div>
              ) : (
                <p className="text-[13px] text-muted">
                  Local alert shown immediately. Gemini second-stage review runs asynchronously only when enabled in Settings.
                </p>
              )}
            </div>

            <div>
              <div className="text-[12px] font-medium uppercase tracking-wider text-muted mb-1.5">
                Rule / model explanation
              </div>
              <pre className="text-[12px] bg-subtle border border-line rounded-lg p-3 overflow-x-auto text-ink">
                {JSON.stringify(selected.event.explanation_json, null, 2)}
              </pre>
            </div>

            {canReview && (
              <div className="border-t border-line pt-4 space-y-3">
                <label className="block text-[13px] font-medium text-ink">Operator review</label>
                <input
                  value={note}
                  onChange={(e) => setNote(e.target.value)}
                  placeholder="Optional review note…"
                  className="w-full bg-page border border-line rounded-lg px-3 py-2 text-[13.5px] text-ink focus:outline-none focus:border-accent"
                />
                <div className="flex flex-wrap gap-2">
                  <Button variant="primary" size="sm" onClick={() => handleReview(selected.id, 'verified')}>
                    <CheckCircle className="w-3.5 h-3.5" />
                    Verified
                  </Button>
                  <Button variant="secondary" size="sm" onClick={() => handleReview(selected.id, 'false_alarm')}>
                    <XCircle className="w-3.5 h-3.5" />
                    False alarm
                  </Button>
                  <Button variant="secondary" size="sm" onClick={() => handleReview(selected.id, 'unresolved')}>
                    <HelpCircle className="w-3.5 h-3.5" />
                    Unresolved
                  </Button>
                </div>
              </div>
            )}

            {selected.reviews.length > 0 && (
              <div className="border-t border-line pt-4 space-y-2">
                <div className="text-[12px] font-medium uppercase tracking-wider text-muted">Review history</div>
                <div className="space-y-2">
                  {selected.reviews.map((r) => (
                    <div key={r.id} className="bg-subtle border border-line rounded-lg px-3 py-2 text-[13px] flex items-center justify-between gap-3">
                      <span className="text-ink">
                        <strong className="font-medium">{r.username}</strong> → {r.decision.replace('_', ' ')}
                        {r.notes ? `: ${r.notes}` : ''}
                      </span>
                      <span className="text-[12px] text-muted whitespace-nowrap">
                        {new Date(r.created_at).toLocaleString()}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </Modal>
    </div>
  );
}
