import { useEffect, useState } from 'react';
import { CheckCircle, Download, HelpCircle, XCircle } from 'lucide-react';
import { Alert, apiFetch, authMediaUrl, User } from '../api/client';
import { SeverityBadge } from '../components/SeverityBadge';
import { EmptyState, ErrorState, LoadingState } from '../components/StatusBox';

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
      } else if (res.items.length > 0) {
        setSelected(res.items[0]);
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

  if (loading) return <LoadingState label="Loading incidents..." />;
  if (error) return <ErrorState message={error} onRetry={load} />;

  const ev = selected?.evidence?.[0];

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-white">Incidents & Evidence ({total})</h2>
          <p className="text-xs text-slate-400">Snapshots, H.264 clips (5s pre / 10s post), SHA-256 integrity hash, rule explanation & operator review</p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <select value={severity} onChange={(e) => setSeverity(e.target.value)} className="bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5 text-xs text-white">
            <option value="">All severities</option>
            <option value="critical">Critical</option>
            <option value="high">High</option>
            <option value="medium">Medium</option>
            <option value="low">Low</option>
          </select>
          <select value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)} className="bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5 text-xs text-white">
            <option value="">All statuses</option>
            <option value="open">Open</option>
            <option value="acknowledged">Acknowledged</option>
            <option value="verified">Verified</option>
            <option value="false_alarm">False alarm</option>
            <option value="unresolved">Unresolved</option>
          </select>
          <button onClick={handleExport} className="inline-flex items-center gap-1.5 bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs text-slate-100 px-3 py-1.5 rounded-lg cursor-pointer">
            <Download className="w-3.5 h-3.5" /> Export CSV
          </button>
        </div>
      </div>

      {items.length === 0 ? (
        <EmptyState title="No incidents match filters" description="Events triggered by cameras, zones, weapons, or rules appear here with full evidence." />
      ) : (
        <div className="grid lg:grid-cols-5 gap-5">
          <div className="lg:col-span-2 space-y-2 max-h-[72vh] overflow-y-auto pr-1">
            {items.map((a) => (
              <div
                key={a.id}
                onClick={() => setSelected(a)}
                className={`p-3 rounded-lg border cursor-pointer space-y-1.5 ${
                  selected?.id === a.id ? 'bg-slate-800 border-cyan-500/70' : 'bg-slate-900 border-slate-800 hover:border-slate-700'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-semibold text-white truncate">#{a.id} {a.title}</span>
                  <SeverityBadge value={a.severity} />
                </div>
                <div className="flex items-center justify-between text-[11px] text-slate-400">
                  <span>Cam {a.camera_id} · {a.event.event_type}</span>
                  <SeverityBadge value={a.status} />
                </div>
                <div className="text-[11px] text-slate-500">{new Date(a.created_at).toLocaleString()}</div>
              </div>
            ))}
          </div>

          <div className="lg:col-span-3">
            {selected ? (
              <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-4">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-2">
                      <h3 className="text-lg font-bold text-white">{selected.title}</h3>
                      <SeverityBadge value={selected.severity} />
                      <SeverityBadge value={selected.status} />
                    </div>
                    <p className="text-xs text-slate-300 mt-1">{selected.message}</p>
                    {selected.event.correlation_group_id && (
                      <p className="text-[11px] text-cyan-300 mt-1">Cross-camera correlation group: <code className="font-mono">{selected.event.correlation_group_id}</code></p>
                    )}
                  </div>
                  <div className="text-right text-xs text-slate-400">
                    <div>Confidence: <strong className="text-white">{(selected.event.confidence * 100).toFixed(0)}%</strong></div>
                    {selected.event.is_uncertain && <div className="text-amber-300 font-medium">Uncertain — human review</div>}
                  </div>
                </div>

                {/* Evidence media */}
                <div className="grid sm:grid-cols-2 gap-3">
                  <div className="bg-slate-950 border border-slate-800 rounded-lg overflow-hidden">
                    <div className="px-2.5 py-1 text-[11px] text-slate-400 border-b border-slate-800">Snapshot</div>
                    {ev?.snapshot_path ? (
                      <img src={authMediaUrl(`/api/incidents/evidence/${ev.snapshot_path}`)} alt="Incident snapshot" className="w-full h-44 object-contain bg-black" />
                    ) : (
                      <div className="h-44 flex items-center justify-center text-xs text-slate-500">No snapshot</div>
                    )}
                  </div>
                  <div className="bg-slate-950 border border-slate-800 rounded-lg overflow-hidden">
                    <div className="px-2.5 py-1 text-[11px] text-slate-400 border-b border-slate-800">Evidence Clip ({ev?.clip_status || 'none'})</div>
                    {ev?.clip_path ? (
                      <video src={authMediaUrl(`/api/incidents/evidence/${ev.clip_path}`)} controls className="w-full h-44 bg-black" />
                    ) : (
                      <div className="h-44 flex items-center justify-center text-xs text-slate-500 px-3 text-center">
                        {ev?.clip_status === 'pending' ? 'Encoding 5s-pre / 10s-post H.264 clip...' : 'Clip unavailable'}
                      </div>
                    )}
                  </div>
                </div>

                {ev?.sha256_hash && (
                  <div className="text-[11px] text-slate-400 bg-slate-950 border border-slate-800 rounded px-3 py-1.5 font-mono truncate">
                    SHA-256: {ev.sha256_hash}
                  </div>
                )}

                <div>
                  <div className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold mb-1">Rule / Model Explanation</div>
                  <pre className="text-[11px] bg-slate-950 border border-slate-800 rounded p-3 overflow-x-auto text-cyan-200">
                    {JSON.stringify(selected.event.explanation_json, null, 2)}
                  </pre>
                </div>

                {canReview && (
                  <div className="border-t border-slate-800 pt-4 space-y-2">
                    <input
                      value={note}
                      onChange={(e) => setNote(e.target.value)}
                      placeholder="Optional operator review note..."
                      className="w-full bg-slate-950 border border-slate-700 rounded px-3 py-1.5 text-xs text-white"
                    />
                    <div className="flex flex-wrap gap-2">
                      <button onClick={() => handleReview(selected.id, 'verified')} className="inline-flex items-center gap-1.5 bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold px-3 py-1.5 rounded cursor-pointer">
                        <CheckCircle className="w-3.5 h-3.5" /> Mark Verified
                      </button>
                      <button onClick={() => handleReview(selected.id, 'false_alarm')} className="inline-flex items-center gap-1.5 bg-slate-700 hover:bg-slate-600 text-white text-xs font-semibold px-3 py-1.5 rounded cursor-pointer">
                        <XCircle className="w-3.5 h-3.5" /> Mark False Alarm
                      </button>
                      <button onClick={() => handleReview(selected.id, 'unresolved')} className="inline-flex items-center gap-1.5 bg-amber-600 hover:bg-amber-500 text-white text-xs font-semibold px-3 py-1.5 rounded cursor-pointer">
                        <HelpCircle className="w-3.5 h-3.5" /> Mark Unresolved
                      </button>
                    </div>
                  </div>
                )}

                {selected.reviews.length > 0 && (
                  <div className="border-t border-slate-800 pt-3 space-y-1.5">
                    <div className="text-[11px] uppercase text-slate-400 font-semibold">Review History</div>
                    {selected.reviews.map((r) => (
                      <div key={r.id} className="text-xs text-slate-300 flex items-center justify-between bg-slate-950 px-2.5 py-1.5 rounded border border-slate-800">
                        <span><strong>{r.username}</strong> → {r.decision.replace('_', ' ')}{r.notes ? `: ${r.notes}` : ''}</span>
                        <span className="text-[11px] text-slate-500">{new Date(r.created_at).toLocaleString()}</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              <EmptyState title="Select an incident" description="Click an incident on the left to inspect evidence and submit a review." />
            )}
          </div>
        </div>
      )}
    </div>
  );
}
