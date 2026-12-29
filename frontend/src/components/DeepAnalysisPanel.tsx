import { useCallback, useEffect, useState } from 'react';
import { ScanSearch } from 'lucide-react';
import { apiFetch } from '../api/client';
import { formatTimecode } from './ABLoopTimeline';
import { Badge, Button, Card, CardHeader } from './ui';

interface EvidenceThumb {
  frame_idx: number;
  time_s: number;
  data_url: string;
}

interface DeepObject {
  object_id: number;
  final_label: string;
  holder_id: number | null;
  confidence: number;
  status: 'confirmed' | 'needs review';
  local_label: string;
  local_confidence: number;
  gemini_label: string;
  gemini_confidence: number | null;
  reason: string;
  gemini_note?: string;
}

interface DeepTimelineRow {
  time_s: number;
  object: string;
  action: string;
  confidence: number;
  status: 'confirmed' | 'needs review';
  local_label: string;
  gemini_label: string;
  reason: string;
  evidence_frames: EvidenceThumb[];
}

interface DeepPerson {
  person_id: number;
  frames_seen: number;
  final_label: string;
  confidence: number;
  status: 'confirmed' | 'needs review';
  local_label: string;
  gemini_label: string;
  reason: string;
}

interface DeepState {
  status: 'idle' | 'queued' | 'running' | 'completed' | 'cancelled' | 'error';
  job_id?: string;
  pass_num?: number;
  stage?: string;
  progress_pct?: number;
  current_frame?: number;
  total_frames?: number;
  gemini_status?: string;
  gemini_summary?: string | null;
  local_only?: boolean;
  cached?: boolean;
  queue_position?: number;
  queue_length?: number;
  final_objects: DeepObject[];
  final_persons?: DeepPerson[];
  timeline: DeepTimelineRow[];
  error?: string | null;
}

function formatDeepAnalysisError(error: unknown, fallback: string): string {
  const msg = error instanceof Error ? error.message : fallback;
  if (msg.trim().toLowerCase() === 'not found') {
    return 'Deep Analysis route is missing on the running backend server (404 Not Found). Restart the backend to load the latest API routes.';
  }
  return msg;
}

export function DeepAnalysisPanel({
  cameraId,
  canEdit,
  onSeekTo,
}: {
  cameraId: number;
  canEdit: boolean;
  onSeekTo?: (sec: number) => void;
}) {
  const [state, setState] = useState<DeepState | null>(null);
  const [starting, setStarting] = useState(false);
  const [err, setErr] = useState('');
  const [activeThumb, setActiveThumb] = useState<EvidenceThumb | null>(null);

  const poll = useCallback(async () => {
    try {
      const res = await apiFetch<DeepState>(`/api/cameras/${cameraId}/deep-analysis`);
      setState(res);
      setErr('');
    } catch (e) {
      const msg = formatDeepAnalysisError(e, 'Failed checking Deep Analysis status');
      if (msg.includes('route is missing') || msg.toLowerCase().includes('camera not found')) {
        setErr(msg);
      }
    }
  }, [cameraId]);

  useEffect(() => {
    poll();
    setActiveThumb(null);
  }, [poll]);

  useEffect(() => {
    if (state?.status !== 'running' && state?.status !== 'queued') return;
    const id = window.setInterval(poll, 1000);
    return () => window.clearInterval(id);
  }, [state?.status, poll]);

  const startDeep = async (force = false) => {
    setStarting(true);
    setErr('');
    try {
      const res = await apiFetch<DeepState>(
        `/api/cameras/${cameraId}/deep-analysis?use_gemini=true&force=${force}`,
        { method: 'POST' }
      );
      setState(res);
    } catch (e) {
      setErr(formatDeepAnalysisError(e, 'Failed starting Deep Analysis'));
    } finally {
      setStarting(false);
    }
  };

  const cancelDeep = async () => {
    setErr('');
    try {
      const res = await apiFetch<DeepState>(`/api/cameras/${cameraId}/deep-analysis/cancel`, {
        method: 'POST',
      });
      setState(res);
    } catch (e) {
      setErr(formatDeepAnalysisError(e, 'Failed cancelling Deep Analysis'));
    }
  };

  const running = state?.status === 'running';
  const queued = state?.status === 'queued';
  const active = running || queued;

  return (
    <Card padding="lg" className="space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="font-display text-[20px] font-semibold text-ink">Deep Analysis (4-pass)</h2>
          <p className="text-[13px] text-muted mt-0.5">
            Runs automatically on video upload with queue, cancel, and SHA-256 caching. Finishes with local models if Gemini is off or over its daily limit. No image files saved.
          </p>
        </div>
        {canEdit && (
          <div className="flex items-center gap-2">
            {active && (
              <Button variant="secondary" size="sm" onClick={cancelDeep}>
                Cancel
              </Button>
            )}
            <Button
              variant="primary"
              size="sm"
              onClick={() => startDeep(state?.status === 'completed')}
              disabled={active || starting}
            >
              <ScanSearch className="w-4 h-4" />
              {queued
                ? `Queued (#${state?.queue_position || 1})`
                : running
                ? 'Analyzing…'
                : starting
                ? 'Starting…'
                : state?.status === 'completed'
                ? 'Re-run Deep Analysis'
                : 'Deep Analysis'}
            </Button>
          </div>
        )}
      </div>

      {err && <p className="text-[13px] text-critical">{err}</p>}
      {state?.status === 'error' && <p className="text-[13px] text-critical">Error: {state.error}</p>}
      {state?.status === 'cancelled' && (
        <p className="text-[13px] text-muted">Deep Analysis was cancelled.</p>
      )}

      {queued && (
        <div className="text-[13px] bg-subtle/60 border border-line rounded-lg px-3.5 py-2.5 flex items-center justify-between gap-2">
          <span className="text-ink font-medium">
            {state.stage || `Queued (#${state.queue_position ?? 1} in line)…`}
          </span>
          <Badge tone="neutral">Queue: {state.queue_length ?? 1}</Badge>
        </div>
      )}

      {running && (
        <div className="space-y-2">
          <div className="flex items-center justify-between text-[13px]">
            <span className="text-ink font-medium">{state.stage || 'Running…'}</span>
            <span className="font-mono text-muted">{state.progress_pct ?? 0}%</span>
          </div>
          <div className="w-full h-2.5 bg-subtle border border-line rounded-full overflow-hidden">
            <div
              className="h-full bg-accent ui-transition"
              style={{ width: `${Math.max(2, Math.min(100, state.progress_pct ?? 0))}%` }}
            />
          </div>
        </div>
      )}

      {state?.status === 'completed' && (
        <div className="space-y-5">
          <div className="flex flex-wrap items-center gap-2 text-[12.5px] text-muted">
            <Badge tone={state.gemini_status === 'completed' ? 'low' : 'high'}>
              Gemini: {state.gemini_status || 'unavailable'}
            </Badge>
            {state.cached && <Badge tone="neutral">Reused saved result</Badge>}
            {state.local_only && <Badge tone="high">Local models only</Badge>}
            <span>{state.total_frames ?? 0} frames analyzed (no skipping)</span>
          </div>

          {state.local_only && (
            <p className="text-[12.5px] text-ink bg-subtle/70 border border-high/30 rounded-lg px-3.5 py-2">
              {state.gemini_status || 'Finished with local models only — Gemini was disabled or over its daily limit.'}
            </p>
          )}

          {state.gemini_summary && (
            <p className="text-[13.5px] text-ink bg-subtle/60 border border-line rounded-lg px-3.5 py-2.5">
              {state.gemini_summary}
            </p>
          )}

          {/* Final label per person */}
          {state.final_persons && state.final_persons.length > 0 && (
            <div>
              <CardHeader title="Final label per person" subtitle="One answer per person; 'needs review' when unsure" />
              <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-3">
                {state.final_persons.map((p) => (
                  <div key={p.person_id} className="border border-line rounded-xl p-3 bg-subtle/50 space-y-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold text-ink text-[14px]">Person #{p.person_id}</span>
                      <Badge tone={p.status === 'confirmed' ? 'low' : 'high'}>{p.status}</Badge>
                    </div>
                    <div className="text-[13px] text-ink font-medium">{p.final_label}</div>
                    <div className="text-[12px] text-muted">
                      Local: {p.local_label} · Gemini: {p.gemini_label} · {p.frames_seen} frames
                    </div>
                    <p className="text-[11.5px] text-muted">{p.reason}</p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Final Answer: one label per object across the whole video */}
          <div>
            <CardHeader title="Final verdict (one answer per object)" />
            {state.final_objects.length === 0 ? (
              <p className="text-[13px] text-muted">No weapon or suspect object detected across the video.</p>
            ) : (
              <div className="grid sm:grid-cols-2 gap-3">
                {state.final_objects.map((o) => (
                  <div key={o.object_id} className="border border-line rounded-xl p-3.5 bg-subtle/50 space-y-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold text-ink text-[15px]">{o.final_label}</span>
                      <Badge tone={o.status === 'confirmed' ? 'low' : 'high'}>{o.status}</Badge>
                    </div>
                    <div className="text-[12.5px] text-muted">
                      Confidence: {(o.confidence * 100).toFixed(0)}%
                      {o.holder_id !== null && ` · holder #${o.holder_id}`}
                    </div>
                    <div className="text-[12px] text-muted">
                      Local: <span className="text-ink font-medium">{o.local_label}</span> ({(o.local_confidence * 100).toFixed(0)}%)
                      {' · '}Gemini: <span className="text-ink font-medium">{o.gemini_label}</span>
                      {o.gemini_confidence !== null && ` (${(o.gemini_confidence * 100).toFixed(0)}%)`}
                    </div>
                    <p className="text-[12px] text-muted">{o.reason}</p>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Evidence Timeline (frames kept strictly in memory) */}
          <div>
            <CardHeader title="Deep analysis timeline" subtitle="Click any timestamp to seek, or click a thumbnail to inspect" />
            {state.timeline.length === 0 ? (
              <p className="text-[13px] text-muted">No key events detected.</p>
            ) : (
              <div className="space-y-3">
                {state.timeline.map((row, idx) => (
                  <div key={idx} className="border border-line rounded-xl p-3.5 space-y-2.5 bg-card">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2">
                        <button
                          type="button"
                          onClick={() => onSeekTo?.(row.time_s)}
                          className="font-mono text-[13px] font-medium text-accent hover:underline cursor-pointer"
                        >
                          {formatTimecode(row.time_s)}
                        </button>
                        <span className="font-medium text-ink text-[13.5px]">{row.object}</span>
                        <span className="text-muted text-[13px]">— {row.action}</span>
                      </div>
                      <div className="flex items-center gap-2">
                        <span className="font-mono text-[12.5px] text-muted">{(row.confidence * 100).toFixed(0)}%</span>
                        <Badge tone={row.status === 'confirmed' ? 'low' : 'high'}>{row.status}</Badge>
                      </div>
                    </div>
                    <p className="text-[12px] text-muted">{row.reason}</p>
                    {row.evidence_frames && row.evidence_frames.length > 0 && (
                      <div className="flex flex-wrap gap-2">
                        {row.evidence_frames.map((ef) => (
                          <button
                            key={ef.frame_idx}
                            type="button"
                            onClick={() => setActiveThumb(ef)}
                            className="group relative border border-line rounded-lg overflow-hidden cursor-pointer hover:border-accent"
                          >
                            <img
                              src={ef.data_url}
                              alt={`Evidence at ${ef.time_s}s`}
                              className="h-20 w-auto object-cover block"
                            />
                            <span className="absolute bottom-0 inset-x-0 bg-black/60 text-white text-[10px] font-mono px-1">
                              {ef.time_s.toFixed(2)}s
                            </span>
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>

          {activeThumb && (
            <div className="border border-line rounded-xl p-3 bg-subtle/60 space-y-2">
              <div className="flex items-center justify-between text-[13px]">
                <span className="font-medium text-ink font-mono">
                  Evidence frame #{activeThumb.frame_idx} · {activeThumb.time_s.toFixed(2)}s (in-memory only)
                </span>
                <Button variant="secondary" size="sm" onClick={() => setActiveThumb(null)}>
                  Close preview
                </Button>
              </div>
              <img
                src={activeThumb.data_url}
                alt={`Full preview at ${activeThumb.time_s}s`}
                className="max-h-[420px] w-auto mx-auto rounded-lg border border-line"
              />
            </div>
          )}
        </div>
      )}
    </Card>
  );
}
