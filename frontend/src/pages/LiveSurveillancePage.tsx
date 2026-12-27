import { ChangeEvent, FormEvent, useEffect, useState } from 'react';
import { FileText, Plus, Trash2, Upload, Video, VideoOff } from 'lucide-react';
import { Alert, apiFetch, authMediaUrl, Camera, User } from '../api/client';
import { ABLoopTimeline, PlaybackState } from '../components/ABLoopTimeline';
import { ReportDrawer } from '../components/ReportDrawer';
import { SeverityBadge } from '../components/SeverityBadge';
import { EmptyState, ErrorState, LoadingState } from '../components/StatusBox';
import { Badge, Button, Card, CardHeader, Modal, Toggle } from '../components/ui';

interface LiveState {
  camera_id: number;
  status: string;
  fps?: number;
  inference_ms?: number;
  crowd_count?: number;
  last_error?: string;
  playback?: PlaybackState;
  tracks?: Array<{
    track_id: number;
    class_name: string;
    confidence: number;
    activity: string;
    speed_hps: number;
    face_status: string;
    hands_raised: boolean;
  }>;
  weapons?: Array<{
    class_name: string;
    group_type: string;
    length_class: string;
    consecutive_hits: number;
    window_size: number;
    source_model: string;
  }>;
}

const TOGGLE_LABELS: Array<{ key: keyof OverlayToggles; label: string }> = [
  { key: 'boxes', label: 'Boxes' },
  { key: 'ids', label: 'Track IDs' },
  { key: 'skeleton', label: 'Skeleton' },
  { key: 'hands', label: 'Hands' },
  { key: 'zones', label: 'Zones' },
  { key: 'trails', label: 'Trails' },
  { key: 'blur_faces', label: 'Blur faces' },
];

interface OverlayToggles {
  boxes: boolean;
  ids: boolean;
  skeleton: boolean;
  hands: boolean;
  zones: boolean;
  trails: boolean;
  blur_faces: boolean;
}

export function LiveSurveillancePage({ user }: { user: User }) {
  const [cameras, setCameras] = useState<Camera[]>([]);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [liveState, setLiveState] = useState<LiveState | null>(null);
  const [recentAlerts, setRecentAlerts] = useState<Alert[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [showAdd, setShowAdd] = useState(false);
  const [showReport, setShowReport] = useState(false);

  const [newName, setNewName] = useState('');
  const [newType, setNewType] = useState<'webcam' | 'rtsp' | 'file'>('webcam');
  const [newUri, setNewUri] = useState('0');
  const [newZoneGroup, setNewZoneGroup] = useState('default');
  const [newDetectorMode, setNewDetectorMode] = useState<'cctv' | 'aerial'>('cctv');
  const [uploading, setUploading] = useState(false);

  const [toggles, setToggles] = useState<OverlayToggles>({
    boxes: true,
    ids: true,
    skeleton: true,
    hands: true,
    zones: true,
    trails: true,
    blur_faces: false,
  });

  const canEdit = user.role === 'admin' || user.role === 'operator';

  const loadCameras = async () => {
    setError('');
    try {
      const [list, inc] = await Promise.all([
        apiFetch<Camera[]>('/api/cameras'),
        apiFetch<{ items: Alert[] }>('/api/incidents?page=1&page_size=10'),
      ]);
      setCameras(list);
      setRecentAlerts(inc.items);
      if (selectedId === null && list.length > 0) setSelectedId(list[0].id);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to load cameras');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadCameras();
  }, []);

  useEffect(() => {
    if (selectedId === null) return;
    const poll = async () => {
      try {
        const [st, inc] = await Promise.all([
          apiFetch<LiveState>(`/api/cameras/${selectedId}/state`),
          apiFetch<{ items: Alert[] }>('/api/incidents?page=1&page_size=10'),
        ]);
        setLiveState(st);
        setRecentAlerts(inc.items);
      } catch {
        // ignore transient poll error
      }
    };
    poll();
    const id = window.setInterval(poll, 450);
    return () => window.clearInterval(id);
  }, [selectedId]);

  const handleAddCamera = async (e: FormEvent) => {
    e.preventDefault();
    try {
      const cam = await apiFetch<Camera>('/api/cameras', {
        method: 'POST',
        body: JSON.stringify({
          name: newName,
          source_type: newType,
          source_uri: newUri,
          zone_group: newZoneGroup,
          detector_mode: newDetectorMode,
          enabled: true,
        }),
      });
      setShowAdd(false);
      setNewName('');
      await loadCameras();
      setSelectedId(cam.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed adding camera');
    }
  };

  const handleUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    setError('');
    try {
      const form = new FormData();
      form.append('file', file);
      const cam = await apiFetch<Camera>(`/api/cameras/upload?name=${encodeURIComponent(file.name)}`, {
        method: 'POST',
        body: form,
      });
      await loadCameras();
      setSelectedId(cam.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Upload failed');
    } finally {
      setUploading(false);
      e.target.value = '';
    }
  };

  const handleSwitchMode = async (cam: Camera, mode: 'cctv' | 'aerial') => {
    try {
      await apiFetch(`/api/cameras/${cam.id}`, {
        method: 'PATCH',
        body: JSON.stringify({ detector_mode: mode }),
      });
      await loadCameras();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed switching detector mode');
    }
  };

  const handleDelete = async (id: number) => {
    try {
      await apiFetch(`/api/cameras/${id}`, { method: 'DELETE' });
      const next = cameras.filter((c) => c.id !== id);
      setCameras(next);
      setSelectedId(next.length ? next[0].id : null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Delete failed');
    }
  };

  if (loading) return <LoadingState label="Loading cameras…" />;

  const query = Object.entries(toggles)
    .map(([k, v]) => `${k}=${v}`)
    .join('&');
  const streamUrl = selectedId !== null ? authMediaUrl(`/api/cameras/${selectedId}/stream?${query}`) : '';
  const selectedCam = cameras.find((c) => c.id === selectedId) || null;

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="font-display text-[30px] font-semibold text-ink leading-tight">Live Surveillance</h1>
          <p className="text-[14.5px] text-muted mt-1">
            Monitor webcam, uploaded video, or RTSP streams with per-camera CCTV or Aerial (drone) detection.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {selectedCam && (
            <Button variant="secondary" onClick={() => setShowReport(true)}>
              <FileText className="w-4 h-4" />
              Generate Report
            </Button>
          )}
          {canEdit && (
            <>
              <label className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-[14px] font-medium bg-card text-ink border border-line hover:bg-subtle hover:border-line-strong ui-transition cursor-pointer">
                <Upload className="w-4 h-4 text-muted" />
                {uploading ? 'Uploading…' : 'Upload video'}
                <input type="file" accept="video/*" className="hidden" onChange={handleUpload} disabled={uploading} />
              </label>
              <Button variant="primary" onClick={() => setShowAdd(true)}>
                <Plus className="w-4 h-4" />
                Add camera
              </Button>
            </>
          )}
        </div>
      </header>

      {error && <ErrorState message={error} onRetry={loadCameras} />}

      {cameras.length === 0 ? (
        <Card>
          <EmptyState
            title="No cameras connected"
            description="Upload a sample video file or add your webcam (source 0) or an RTSP stream to begin live monitoring."
          />
        </Card>
      ) : (
        <div className="grid xl:grid-cols-[minmax(0,1fr)_320px] gap-6 items-start">
          {/* Left: Large video + camera pills + simple toggles */}
          <div className="space-y-4 min-w-0">
            {/* Camera switcher strip */}
            <div className="flex flex-wrap items-center gap-2">
              {cameras.map((cam) => {
                const active = cam.id === selectedId;
                return (
                  <div
                    key={cam.id}
                    className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-lg border text-[13px] ui-transition ${
                      active
                        ? 'bg-card border-accent text-ink font-medium card-shadow'
                        : 'bg-subtle/80 border-line text-muted hover:text-ink hover:bg-card'
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => setSelectedId(cam.id)}
                      className="inline-flex items-center gap-2 cursor-pointer"
                    >
                      {cam.status === 'online' ? (
                        <Video className="w-3.5 h-3.5 text-low" />
                      ) : (
                        <VideoOff className="w-3.5 h-3.5 text-muted" />
                      )}
                      <span>{cam.name}</span>
                      <Badge tone={cam.detector_mode === 'aerial' ? 'accent' : 'neutral'}>
                        {cam.detector_mode === 'aerial' ? 'Aerial' : 'CCTV'}
                      </Badge>
                    </button>
                    {user.role === 'admin' && (
                      <button
                        type="button"
                        onClick={() => handleDelete(cam.id)}
                        aria-label={`Delete ${cam.name}`}
                        className="text-muted hover:text-critical ui-transition cursor-pointer"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    )}
                  </div>
                );
              })}
            </div>

            {/* Video Card */}
            <Card padding="none" className="overflow-hidden">
              <div className="px-5 py-3 border-b border-line flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap items-center gap-2.5 text-[13px]">
                  <span className="font-semibold text-ink text-[15px]">{selectedCam?.name}</span>
                  <SeverityBadge value={liveState?.status || 'offline'} />
                  {liveState?.fps !== undefined && (
                    <span className="text-muted">{liveState.fps.toFixed(1)} FPS</span>
                  )}
                  {liveState?.inference_ms !== undefined && (
                    <span className="text-muted">{liveState.inference_ms} ms</span>
                  )}
                </div>
                {selectedCam && canEdit && (
                  <select
                    aria-label="Detector mode"
                    value={selectedCam.detector_mode}
                    onChange={(e) => handleSwitchMode(selectedCam, e.target.value as 'cctv' | 'aerial')}
                    className="bg-page border border-line rounded-lg px-2.5 py-1 text-[13px] text-ink focus:outline-none focus:border-accent"
                  >
                    <option value="cctv">Standard (CCTV / Webcam)</option>
                    <option value="aerial">Aerial (drone)</option>
                  </select>
                )}
              </div>

              <div className="bg-[#1F1E1C] aspect-video flex items-center justify-center relative">
                {selectedCam && liveState?.status === 'online' ? (
                  <img src={streamUrl} alt={selectedCam.name} className="w-full h-full object-contain" />
                ) : (
                  <div className="text-center px-6 py-10">
                    <VideoOff className="w-9 h-9 text-[#A7A299] mx-auto mb-2" />
                    <p className="text-[14px] text-[#FAF9F5] font-medium">Camera offline or waiting for frames</p>
                    <p className="text-[13px] text-[#A7A299] mt-1">
                      {liveState?.last_error || 'Automatic reconnect is active.'}
                    </p>
                  </div>
                )}
              </div>

              {/* A-B Loop & Trim Timeline (uploaded video files only) */}
              {selectedCam?.source_type === 'file' && (
                <ABLoopTimeline
                  cameraId={selectedCam.id}
                  playback={liveState?.playback}
                  onUpdate={(next) =>
                    setLiveState((prev) => (prev ? { ...prev, playback: next } : prev))
                  }
                />
              )}

              {/* Simple Overlay Toggles */}
              <div className="px-5 py-3.5 bg-subtle/50 border-t border-line flex flex-wrap gap-x-6 gap-y-2.5">
                {TOGGLE_LABELS.map((item) => (
                  <Toggle
                    key={item.key}
                    label={item.label}
                    checked={toggles[item.key]}
                    onChange={(next) => setToggles((prev) => ({ ...prev, [item.key]: next }))}
                  />
                ))}
              </div>
            </Card>

            {/* Compact active tracks strip */}
            <Card padding="sm">
              <div className="flex items-center justify-between mb-2">
                <h2 className="text-[14px] font-semibold text-ink">
                  Active detections ({liveState?.tracks?.length || 0})
                </h2>
                {liveState?.weapons && liveState.weapons.length > 0 && (
                  <Badge tone="critical">{liveState.weapons.length} weapon candidate(s)</Badge>
                )}
              </div>
              {!liveState?.tracks?.length ? (
                <p className="text-[13px] text-muted">No objects currently detected on this camera.</p>
              ) : (
                <div className="flex flex-wrap gap-2">
                  {liveState.tracks.map((t) => (
                    <div
                      key={t.track_id}
                      className="text-[12.5px] bg-subtle border border-line rounded-lg px-2.5 py-1 text-ink"
                    >
                      <span className="font-medium">#{t.track_id} {t.class_name}</span>{' '}
                      <span className="text-muted">· {t.activity} · {(t.confidence * 100).toFixed(0)}%</span>
                    </div>
                  ))}
                </div>
              )}
            </Card>
          </div>

          {/* Right: Narrow alert list */}
          <Card className="xl:sticky xl:top-6">
            <CardHeader
              title="Recent alerts"
              subtitle="Live feed across cameras"
            />
            {recentAlerts.length === 0 ? (
              <p className="text-[13px] text-muted py-4">No alerts triggered yet.</p>
            ) : (
              <div className="divide-y divide-line">
                {recentAlerts.map((a) => (
                  <div key={a.id} className="py-3 first:pt-0 last:pb-0 space-y-1">
                    <div className="flex items-start justify-between gap-2">
                      <span className="text-[13.5px] font-medium text-ink leading-snug">{a.title}</span>
                      <SeverityBadge value={a.severity} />
                    </div>
                    <p className="text-[12.5px] text-muted line-clamp-2">{a.message}</p>
                    <div className="text-[11.5px] text-muted flex items-center justify-between pt-0.5">
                      <span>Cam {a.camera_id}</span>
                      <span>{new Date(a.created_at).toLocaleTimeString()}</span>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </Card>
        </div>
      )}

      {selectedCam && (
        <ReportDrawer
          open={showReport}
          onClose={() => setShowReport(false)}
          cameraId={selectedCam.id}
          isFile={selectedCam.source_type === 'file'}
          hasAbLoop={
            liveState?.playback?.loop_start_s != null &&
            liveState?.playback?.loop_end_s != null
          }
          onSeekTo={async (sec) => {
            try {
              const next = await apiFetch<PlaybackState>(`/api/cameras/${selectedCam.id}/playback`, {
                method: 'POST',
                body: JSON.stringify({ action: 'seek', time_s: sec }),
              });
              setLiveState((prev) => (prev ? { ...prev, playback: next } : prev));
            } catch {
              // ignore seek error
            }
          }}
        />
      )}

      {/* Add Camera Modal */}
      <Modal
        open={showAdd}
        onClose={() => setShowAdd(false)}
        title="Add camera"
        subtitle="Connect a local webcam, video file, or RTSP/IP camera"
      >
        <form onSubmit={handleAddCamera} className="space-y-4">
          <div>
            <label className="block text-[13px] font-medium text-ink mb-1">Camera name</label>
            <input
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
              required
              placeholder="e.g. Front entrance"
              className="w-full bg-page border border-line rounded-lg px-3 py-2 text-[14px] text-ink focus:outline-none focus:border-accent"
            />
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-[13px] font-medium text-ink mb-1">Source type</label>
              <select
                value={newType}
                onChange={(e) => setNewType(e.target.value as 'webcam' | 'rtsp' | 'file')}
                className="w-full bg-page border border-line rounded-lg px-3 py-2 text-[14px] text-ink focus:outline-none focus:border-accent"
              >
                <option value="webcam">Webcam</option>
                <option value="rtsp">RTSP / IP camera</option>
                <option value="file">Local video file</option>
              </select>
            </div>
            <div>
              <label className="block text-[13px] font-medium text-ink mb-1">Detector mode</label>
              <select
                value={newDetectorMode}
                onChange={(e) => setNewDetectorMode(e.target.value as 'cctv' | 'aerial')}
                className="w-full bg-page border border-line rounded-lg px-3 py-2 text-[14px] text-ink focus:outline-none focus:border-accent"
              >
                <option value="cctv">Standard (CCTV / Webcam)</option>
                <option value="aerial">Aerial (drone)</option>
              </select>
            </div>
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-[13px] font-medium text-ink mb-1">URI or index</label>
              <input
                value={newUri}
                onChange={(e) => setNewUri(e.target.value)}
                required
                placeholder="0 or rtsp://…"
                className="w-full bg-page border border-line rounded-lg px-3 py-2 text-[14px] text-ink focus:outline-none focus:border-accent"
              />
            </div>
            <div>
              <label className="block text-[13px] font-medium text-ink mb-1">Zone group</label>
              <input
                value={newZoneGroup}
                onChange={(e) => setNewZoneGroup(e.target.value)}
                placeholder="lobby"
                className="w-full bg-page border border-line rounded-lg px-3 py-2 text-[14px] text-ink focus:outline-none focus:border-accent"
              />
            </div>
          </div>
          <div className="flex justify-end gap-2 pt-2">
            <Button variant="secondary" onClick={() => setShowAdd(false)}>Cancel</Button>
            <Button type="submit" variant="primary">Save & start camera</Button>
          </div>
        </form>
      </Modal>
    </div>
  );
}
