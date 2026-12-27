import { useEffect, useState } from 'react';
import { Download, FileSpreadsheet, FileText } from 'lucide-react';
import { apiFetch, authMediaUrl } from '../api/client';
import { formatTimecode } from './ABLoopTimeline';
import { SeverityBadge } from './SeverityBadge';
import { EmptyState, ErrorState, LoadingState } from './StatusBox';
import { Badge, Button, Modal } from './ui';

interface ReportEvent {
  alert_id: number;
  event_id: number;
  timestamp: string;
  media_time_s: number | null;
  event_type: string;
  label: string;
  track_ids: number[];
  severity: string;
  confidence: number;
  rule_or_model: string;
  operator_status: string;
  summary: string;
  snapshot_path: string | null;
  gemini_review: {
    verdict: string;
    disagreement: boolean;
    description: string;
    reason: string;
    status: string;
  } | null;
}

interface ReportData {
  header: {
    report_id: string;
    camera_id: number;
    camera_name: string;
    source_type: string;
    detector_mode: string;
    scope: string;
    generated_at: string;
    date: string;
    time_range: string;
    duration_s: number;
    duration_label: string;
  };
  summary: {
    total_events: number;
    unique_tracked_ids: number;
    tracked_ids_note: string;
    peak_people_count: number;
    events_by_type: Record<string, number>;
    events_by_severity: Record<string, number>;
    operator_status_counts: Record<string, number>;
    objects_detected: string[];
    possible_weapons_detected: string[];
  };
  events: ReportEvent[];
  system_info: {
    fps: number;
    models: Array<{ model_key: string; provider: string; version: string; status: string }>;
    unavailable_or_proxy_features: string[];
  };
  limitations: string[];
}

export function ReportDrawer({
  open,
  onClose,
  cameraId,
  isFile,
  hasAbLoop,
  onSeekTo,
}: {
  open: boolean;
  onClose: () => void;
  cameraId: number;
  isFile: boolean;
  hasAbLoop: boolean;
  onSeekTo?: (sec: number) => void;
}) {
  const [scope, setScope] = useState<'session' | 'video' | 'ab_loop'>(
    hasAbLoop ? 'ab_loop' : isFile ? 'video' : 'session'
  );
  const [report, setReport] = useState<ReportData | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!open) return;
    setScope(hasAbLoop ? 'ab_loop' : isFile ? 'video' : 'session');
  }, [open, cameraId, isFile, hasAbLoop]);

  useEffect(() => {
    if (!open) return;
    let active = true;
    const load = async () => {
      setLoading(true);
      setError('');
      try {
        const res = await apiFetch<ReportData>(`/api/cameras/${cameraId}/report?scope=${scope}&format=json`);
        if (active) setReport(res);
      } catch (e) {
        if (active) setError(e instanceof Error ? e.message : 'Failed generating report');
      } finally {
        if (active) setLoading(false);
      }
    };
    load();
    return () => {
      active = false;
    };
  }, [open, cameraId, scope]);

  const download = (fmt: 'pdf' | 'csv') => {
    const url = authMediaUrl(`/api/cameras/${cameraId}/report?scope=${scope}&format=${fmt}`);
    window.open(url, '_blank');
  };

  return (
    <Modal
      open={open}
      onClose={onClose}
      variant="drawer"
      title="Surveillance Report"
      subtitle={report ? `${report.header.report_id} · ${report.header.camera_name}` : 'Preview stored detections and export'}
    >
      <div className="space-y-5">
        {/* Scope & Export Controls */}
        <div className="flex flex-wrap items-center justify-between gap-2 pb-4 border-b border-line">
          <div className="flex flex-wrap gap-1.5">
            {([
              { id: 'session', label: 'Current session', show: true },
              { id: 'video', label: 'Full video', show: isFile },
              { id: 'ab_loop', label: 'A–B loop range', show: isFile && hasAbLoop },
            ] as const)
              .filter((x) => x.show)
              .map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setScope(opt.id)}
                  className={`px-2.5 py-1 rounded-md text-[12.5px] font-medium border ui-transition cursor-pointer ${
                    scope === opt.id
                      ? 'bg-accent text-white border-accent'
                      : 'bg-subtle text-muted border-line hover:text-ink'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
          </div>
          <div className="flex items-center gap-1.5">
            <Button variant="secondary" size="sm" onClick={() => download('csv')} disabled={!report}>
              <FileSpreadsheet className="w-3.5 h-3.5" />
              CSV
            </Button>
            <Button variant="primary" size="sm" onClick={() => download('pdf')} disabled={!report}>
              <FileText className="w-3.5 h-3.5" />
              <Download className="w-3 h-3" />
              PDF
            </Button>
          </div>
        </div>

        {loading && <LoadingState label="Building report from stored data…" />}
        {error && <ErrorState message={error} />}

        {!loading && report && (
          <div className="space-y-5 text-[13.5px]">
            {/* Header details */}
            <div className="grid grid-cols-2 gap-3 bg-subtle border border-line rounded-xl p-3.5 text-[12.5px]">
              <div>
                <div className="text-muted">Date</div>
                <div className="font-medium text-ink">{report.header.date}</div>
              </div>
              <div>
                <div className="text-muted">Time range</div>
                <div className="font-medium text-ink">{report.header.time_range}</div>
              </div>
              <div>
                <div className="text-muted">Duration</div>
                <div className="font-medium text-ink font-mono">{report.header.duration_label}</div>
              </div>
              <div>
                <div className="text-muted">Source / mode</div>
                <div className="font-medium text-ink capitalize">
                  {report.header.source_type} ({report.header.detector_mode})
                </div>
              </div>
            </div>

            {/* Summary numbers */}
            <div className="space-y-2">
              <div className="grid grid-cols-3 gap-2.5">
                <div className="bg-card border border-line rounded-lg p-3 text-center">
                  <div className="text-[11px] uppercase tracking-wider text-muted">Events</div>
                  <div className="text-[22px] font-semibold text-ink">{report.summary.total_events}</div>
                </div>
                <div className="bg-card border border-line rounded-lg p-3 text-center">
                  <div className="text-[11px] uppercase tracking-wider text-muted">Tracked IDs*</div>
                  <div className="text-[22px] font-semibold text-ink">{report.summary.unique_tracked_ids}</div>
                </div>
                <div className="bg-card border border-line rounded-lg p-3 text-center">
                  <div className="text-[11px] uppercase tracking-wider text-muted">Peak people</div>
                  <div className="text-[22px] font-semibold text-ink">{report.summary.peak_people_count}</div>
                </div>
              </div>
              <p className="text-[11.5px] text-muted">* {report.summary.tracked_ids_note}</p>
            </div>

            {/* Objects & weapons */}
            <div className="space-y-1.5 text-[13px]">
              <div>
                <span className="font-medium text-ink">Objects detected: </span>
                <span className="text-muted">
                  {report.summary.objects_detected.length ? report.summary.objects_detected.join(', ') : 'None recorded'}
                </span>
              </div>
              <div>
                <span className="font-medium text-ink">Possible weapons: </span>
                <span className="text-muted">
                  {report.summary.possible_weapons_detected.length
                    ? report.summary.possible_weapons_detected.join(', ')
                    : 'None recorded'}
                </span>
              </div>
              {Object.keys(report.summary.events_by_severity).length > 0 && (
                <div className="flex flex-wrap gap-1.5 pt-1">
                  {Object.entries(report.summary.events_by_severity).map(([k, v]) => (
                    <Badge key={k} tone={k === 'critical' ? 'critical' : k === 'high' ? 'high' : k === 'medium' ? 'medium' : 'low'}>
                      {k}: {v}
                    </Badge>
                  ))}
                </div>
              )}
            </div>

            {/* Event timeline */}
            <div className="space-y-2.5">
              <div className="text-[12px] font-medium uppercase tracking-wider text-muted">
                Event timeline {isFile && report.events.length > 0 ? '(click to jump)' : ''}
              </div>
              {report.events.length === 0 ? (
                <EmptyState
                  title="No events recorded"
                  description="No alerts or suspicious events were stored for this scope."
                />
              ) : (
                <div className="space-y-3">
                  {report.events.map((e) => {
                    const clickable = isFile && e.media_time_s !== null && onSeekTo;
                    return (
                      <div
                        key={e.event_id}
                        onClick={() => clickable && onSeekTo(e.media_time_s!)}
                        className={`border border-line rounded-xl p-3 bg-card space-y-2 ${
                          clickable ? 'hover:border-accent cursor-pointer ui-transition' : ''
                        }`}
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="font-medium text-ink">
                            #{e.alert_id} {e.label}
                          </div>
                          <div className="flex items-center gap-1.5">
                            <SeverityBadge value={e.severity} />
                            <SeverityBadge value={e.operator_status} />
                          </div>
                        </div>

                        <div className="text-[12px] text-muted flex flex-wrap gap-x-3 gap-y-0.5">
                          <span className="font-mono">
                            {e.media_time_s !== null ? formatTimecode(e.media_time_s) : new Date(e.timestamp).toLocaleTimeString()}
                          </span>
                          <span>Tracks: {e.track_ids.length ? e.track_ids.map((id) => `#${id}`).join(', ') : '—'}</span>
                          <span>{(e.confidence * 100).toFixed(0)}%</span>
                          <span>{e.rule_or_model}</span>
                        </div>

                        {e.snapshot_path && (
                          <img
                            src={authMediaUrl(`/api/incidents/evidence/${e.snapshot_path}`)}
                            alt={`Snapshot for alert ${e.alert_id}`}
                            className="w-full max-h-40 object-contain rounded-lg bg-[#1F1E1C] border border-line"
                          />
                        )}

                        {e.gemini_review && (
                          <div className="text-[12px] bg-subtle border border-line rounded-lg px-2.5 py-1.5">
                            <span className="font-medium text-ink">Gemini review: </span>
                            <span className="text-muted">{e.gemini_review.verdict}</span>
                            {e.gemini_review.disagreement && (
                              <span className="ml-1.5 text-critical font-medium">· Disagreement</span>
                            )}
                            {e.gemini_review.reason && <div className="text-muted mt-0.5">{e.gemini_review.reason}</div>}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </div>

            {/* System info */}
            <div className="border-t border-line pt-4 space-y-2">
              <div className="text-[12px] font-medium uppercase tracking-wider text-muted">
                System info · {report.system_info.fps} FPS
              </div>
              <div className="flex flex-wrap gap-1.5">
                {report.system_info.models.map((m) => (
                  <Badge key={m.model_key} tone={m.status === 'ready' ? 'low' : m.status === 'proxy' ? 'medium' : 'neutral'}>
                    {m.model_key}: {m.status}
                  </Badge>
                ))}
              </div>
              {report.system_info.unavailable_or_proxy_features.length > 0 && (
                <p className="text-[12px] text-muted">
                  Unavailable / proxy: {report.system_info.unavailable_or_proxy_features.join(', ')}
                </p>
              )}
            </div>

            {/* Limitations */}
            <div className="border-t border-line pt-4 space-y-1">
              <div className="text-[12px] font-medium uppercase tracking-wider text-muted">Limitations</div>
              <ul className="list-disc pl-4 text-[12px] text-muted space-y-0.5">
                {report.limitations.map((lim, i) => (
                  <li key={i}>{lim}</li>
                ))}
              </ul>
            </div>
          </div>
        )}
      </div>
    </Modal>
  );
}
