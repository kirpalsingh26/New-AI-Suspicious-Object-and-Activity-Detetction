import { useCallback, useEffect, useState } from 'react';
import { FileSpreadsheet, FileText } from 'lucide-react';
import { apiFetch, authMediaUrl } from '../api/client';
import { formatTimecode } from './ABLoopTimeline';
import { SeverityBadge } from './SeverityBadge';
import { formatISTTime } from '../utils/time';
import { EmptyState, ErrorState, LoadingState } from './StatusBox';
import { Badge, Button, Card, CardHeader, Table, TableBody, TableHead, TableRow, TableTd, TableTh } from './ui';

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
  gemini_review: {
    verdict: string;
    disagreement: boolean;
    description: string;
    reason: string;
    status: string;
  } | null;
}

interface GroupedWeapon {
  group_id: number;
  type: string;
  holder_id: number | null;
  holder_label: string;
  first_seen_s: number | null;
  last_seen_s: number | null;
  best_confidence: number;
  detections_count: number;
  review_required: boolean;
  severity: string;
  display_text: string;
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
    critical_alerts: number;
    unique_tracked_ids: number;
    tracked_ids_note: string;
    peak_people_count: number;
    events_by_type: Record<string, number>;
    events_by_severity: Record<string, number>;
    objects_detected: string[];
    possible_weapons?: GroupedWeapon[];
    possible_weapons_detected: string[];
  };
  events: ReportEvent[];
  deep_analysis?: {
    job_id: string;
    total_frames: number;
    gemini_status: string;
    final_objects: Array<{
      object_id: number;
      final_label: string;
      confidence: number;
      status: string;
      local_label: string;
      gemini_label: string;
      reason: string;
    }>;
  } | null;
  system_info: {
    fps: number;
    models: Array<{ model_key: string; provider: string; version: string; status: string }>;
    unavailable_or_proxy_features: string[];
  };
  limitations: string[];
}

export function InlineSurveillanceReport({
  cameraId,
  isFile,
  hasAbLoop,
  onSeekTo,
}: {
  cameraId: number;
  isFile: boolean;
  hasAbLoop: boolean;
  onSeekTo?: (sec: number) => void;
}) {
  const [scope, setScope] = useState<'session' | 'video' | 'ab_loop'>(
    hasAbLoop ? 'ab_loop' : isFile ? 'video' : 'session'
  );
  const [report, setReport] = useState<ReportData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  // Reset scope when camera changes
  useEffect(() => {
    setScope(hasAbLoop ? 'ab_loop' : isFile ? 'video' : 'session');
  }, [cameraId, isFile, hasAbLoop]);

  const load = useCallback(async (silent = false) => {
    if (!silent) setLoading(true);
    try {
      const res = await apiFetch<ReportData>(`/api/cameras/${cameraId}/report?scope=${scope}&format=json`);
      setReport(res);
      setError('');
    } catch (e) {
      if (!silent) setError(e instanceof Error ? e.message : 'Failed loading surveillance report');
    } finally {
      if (!silent) setLoading(false);
    }
  }, [cameraId, scope]);

  // Auto-update as events happen on live stream or uploaded video
  useEffect(() => {
    load(false);
    const id = window.setInterval(() => load(true), 2500);
    return () => window.clearInterval(id);
  }, [load]);

  const download = (fmt: 'pdf' | 'csv') => {
    window.open(authMediaUrl(`/api/cameras/${cameraId}/report?scope=${scope}&format=${fmt}`), '_blank');
  };

  return (
    <section aria-label="Surveillance report" className="w-full">
      <Card padding="lg" className="space-y-6">
        {/* Report header with scope selector + compact PDF/CSV buttons */}
        <div className="flex flex-wrap items-start justify-between gap-4 pb-4 border-b border-line">
          <div>
            <h2 className="font-display text-[22px] font-semibold text-ink leading-tight">
              Surveillance Report
            </h2>
            <p className="text-[13px] text-muted mt-1">
              {report
                ? `${report.header.camera_name} · ${report.header.time_range} · Duration ${report.header.duration_label} · Auto-updating`
                : 'Text-only summary from stored detections (no images).'}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <div className="flex flex-wrap gap-1">
              {([
                { id: 'session', label: 'Session', show: true },
                { id: 'video', label: 'Full video', show: isFile },
                { id: 'ab_loop', label: 'A–B loop', show: isFile && hasAbLoop },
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
            <Button variant="secondary" size="sm" onClick={() => download('csv')} disabled={!report}>
              <FileSpreadsheet className="w-3.5 h-3.5" />
              CSV
            </Button>
            <Button variant="secondary" size="sm" onClick={() => download('pdf')} disabled={!report}>
              <FileText className="w-3.5 h-3.5" />
              PDF
            </Button>
          </div>
        </div>

        {loading && !report && <LoadingState label="Loading report…" />}
        {error && !report && <ErrorState message={error} onRetry={() => load(false)} />}

        {report && (
          <>
            {/* 1. Summary cards: tracked IDs, peak people, total events, critical alerts */}
            <div className="space-y-2">
              <div className="grid grid-cols-2 lg:grid-cols-4 gap-3.5">
                <div className="bg-subtle/70 border border-line rounded-xl p-4">
                  <div className="text-[12.5px] font-medium text-muted">Tracked IDs*</div>
                  <div className="text-[28px] font-semibold text-ink mt-1">{report.summary.unique_tracked_ids}</div>
                </div>
                <div className="bg-subtle/70 border border-line rounded-xl p-4">
                  <div className="text-[12.5px] font-medium text-muted">Peak people</div>
                  <div className="text-[28px] font-semibold text-ink mt-1">{report.summary.peak_people_count}</div>
                </div>
                <div className="bg-subtle/70 border border-line rounded-xl p-4">
                  <div className="text-[12.5px] font-medium text-muted">Total events</div>
                  <div className="text-[28px] font-semibold text-ink mt-1">{report.summary.total_events}</div>
                </div>
                <div className={`border rounded-xl p-4 ${report.summary.critical_alerts > 0 ? 'bg-critical-soft border-critical/40' : 'bg-subtle/70 border-line'}`}>
                  <div className="text-[12.5px] font-medium text-muted">Critical alerts</div>
                  <div className={`text-[28px] font-semibold mt-1 ${report.summary.critical_alerts > 0 ? 'text-critical' : 'text-ink'}`}>
                    {report.summary.critical_alerts}
                  </div>
                </div>
              </div>
              <p className="text-[12px] text-muted">* {report.summary.tracked_ids_note}</p>
            </div>

            {/* 2. Event table (no images; clickable on uploaded videos) */}
            <div>
              <CardHeader
                title="Event table"
                subtitle={
                  isFile && report.events.length > 0
                    ? 'Click any row to jump to that timestamp in the video'
                    : 'All unique events for the selected scope (loop replays are excluded)'
                }
              />
              {report.events.length === 0 ? (
                <EmptyState
                  title="No events recorded"
                  description="No alerts or suspicious events were stored for this scope."
                />
              ) : (
                <Table>
                  <TableHead>
                    <tr>
                      <TableTh>Time</TableTh>
                      <TableTh>Event</TableTh>
                      <TableTh>Track ID</TableTh>
                      <TableTh>Severity</TableTh>
                      <TableTh>Confidence</TableTh>
                      <TableTh>Status</TableTh>
                    </tr>
                  </TableHead>
                  <TableBody>
                    {report.events.map((e) => {
                      const clickable = Boolean(isFile && e.media_time_s !== null && onSeekTo);
                      return (
                        <TableRow
                          key={e.event_id}
                          onClick={() => clickable && onSeekTo!(e.media_time_s!)}
                          className={clickable ? 'cursor-pointer' : ''}
                        >
                          <TableTd className="font-mono text-[13px] text-muted whitespace-nowrap">
                            {e.media_time_s !== null
                              ? formatTimecode(e.media_time_s)
                              : formatISTTime(e.timestamp)}
                          </TableTd>
                          <TableTd>
                            <div className="font-medium text-ink">{e.label}</div>
                            <div className="text-[12px] text-muted">
                              {e.rule_or_model}
                              {e.gemini_review && (
                                <>
                                  {' · '}Gemini: <span className="font-medium text-ink">{e.gemini_review.verdict}</span>
                                  {e.gemini_review.disagreement && (
                                    <span className="text-critical font-medium"> (disagreement)</span>
                                  )}
                                </>
                              )}
                            </div>
                          </TableTd>
                          <TableTd className="font-mono text-[13px] text-ink whitespace-nowrap">
                            {e.track_ids.length ? e.track_ids.map((id) => `#${id}`).join(', ') : '—'}
                          </TableTd>
                          <TableTd><SeverityBadge value={e.severity} /></TableTd>
                          <TableTd className="font-mono text-[13px] text-ink">
                            {(e.confidence * 100).toFixed(0)}%
                          </TableTd>
                          <TableTd><SeverityBadge value={e.operator_status} /></TableTd>
                        </TableRow>
                      );
                    })}
                  </TableBody>
                </Table>
              )}
            </div>

            {/* 3. Detected objects and possible weapons */}
            <div className="grid md:grid-cols-2 gap-4 pt-4 border-t border-line">
              <div className="space-y-2">
                <h3 className="text-[14px] font-semibold text-ink">Detected objects</h3>
                {report.summary.objects_detected.length === 0 ? (
                  <p className="text-[13px] text-muted">None recorded</p>
                ) : (
                  <div className="flex flex-wrap gap-1.5">
                    {report.summary.objects_detected.map((obj) => (
                      <Badge key={obj} tone="neutral">{obj}</Badge>
                    ))}
                  </div>
                )}
              </div>
              <div className="space-y-2">
                <h3 className="text-[14px] font-semibold text-ink">
                  Possible weapons
                  <span className="text-muted font-normal text-[12.5px]"> (1 entry per physical object)</span>
                </h3>
                {report.summary.possible_weapons && report.summary.possible_weapons.length > 0 ? (
                  <div className="space-y-2">
                    {report.summary.possible_weapons.map((w) => (
                      <div
                        key={w.group_id}
                        className="border border-line rounded-lg px-3 py-2 bg-subtle/50 flex flex-wrap items-center justify-between gap-2 text-[13px]"
                      >
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="font-semibold text-ink">{w.type}</span>
                          <Badge tone={w.review_required ? 'high' : w.severity === 'critical' ? 'critical' : 'high'}>
                            {w.review_required ? 'Review' : w.severity}
                          </Badge>
                          <span className="text-muted">{w.holder_label}</span>
                        </div>
                        <div className="text-[12.5px] font-mono text-muted">
                          {w.first_seen_s !== null && w.last_seen_s !== null
                            ? `${formatTimecode(w.first_seen_s)}–${formatTimecode(w.last_seen_s)}`
                            : '—'}
                          {' · '}
                          <span className="text-ink font-medium">{(w.best_confidence * 100).toFixed(0)}%</span>
                        </div>
                      </div>
                    ))}
                  </div>
                ) : report.summary.possible_weapons_detected.length === 0 ? (
                  <p className="text-[13px] text-muted">None recorded</p>
                ) : (
                  <div className="flex flex-wrap gap-1.5">
                    {report.summary.possible_weapons_detected.map((w) => (
                      <Badge key={w} tone="high">{w}</Badge>
                    ))}
                  </div>
                )}
              </div>
            </div>

            {/* 4. Deep analysis summary (text-only, if completed) */}
            {report.deep_analysis && (
              <div className="pt-4 border-t border-line space-y-2">
                <h3 className="text-[14px] font-semibold text-ink">
                  Deep Analysis Verdict <span className="text-muted font-normal text-[13px]">· {report.deep_analysis.total_frames} frames · Gemini: {report.deep_analysis.gemini_status}</span>
                </h3>
                {report.deep_analysis.final_objects.length === 0 ? (
                  <p className="text-[13px] text-muted">No weapon or suspect object confirmed.</p>
                ) : (
                  <div className="flex flex-wrap gap-2">
                    {report.deep_analysis.final_objects.map((o) => (
                      <Badge key={o.object_id} tone={o.status === 'confirmed' ? 'low' : 'high'}>
                        {o.final_label} · {(o.confidence * 100).toFixed(0)}% · {o.status} (local: {o.local_label} / gemini: {o.gemini_label})
                      </Badge>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* 5. System info and limitations */}
            <div className="grid md:grid-cols-2 gap-6 pt-4 border-t border-line">
              <div className="space-y-2">
                <h3 className="text-[14px] font-semibold text-ink">
                  System info <span className="text-muted font-normal text-[13px]">· {report.system_info.fps} FPS</span>
                </h3>
                <div className="flex flex-wrap gap-1.5">
                  {report.system_info.models.map((m) => (
                    <Badge
                      key={m.model_key}
                      tone={m.status === 'ready' ? 'low' : m.status === 'proxy' ? 'medium' : 'neutral'}
                    >
                      {m.model_key}: {m.status}
                    </Badge>
                  ))}
                </div>
                {report.system_info.unavailable_or_proxy_features.length > 0 && (
                  <p className="text-[12.5px] text-muted">
                    Unavailable / proxy: {report.system_info.unavailable_or_proxy_features.join(', ')}
                  </p>
                )}
              </div>

              <div className="space-y-2">
                <h3 className="text-[14px] font-semibold text-ink">Limitations</h3>
                <ul className="list-disc pl-4 text-[12.5px] text-muted space-y-1">
                  {report.limitations.map((lim, i) => (
                    <li key={i}>{lim}</li>
                  ))}
                </ul>
              </div>
            </div>
          </>
        )}
      </Card>
    </section>
  );
}
