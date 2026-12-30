import { ChangeEvent, FormEvent, useEffect, useState } from 'react';
import { MouseEvent as ReactMouseEvent, useRef, WheelEvent } from 'react';
import { Eye, Image as ImageIcon, Play, Plus, RefreshCw, RotateCcw, Square, Trash2, Upload, Video, VideoOff, X, ZoomIn, ZoomOut } from 'lucide-react';
import { apiFetch, authMediaUrl, Camera, User } from '../api/client';
import { ABLoopTimeline, PlaybackState } from '../components/ABLoopTimeline';
import { DeepAnalysisPanel } from '../components/DeepAnalysisPanel';
import { ErrorBoundary } from '../components/ErrorBoundary';
import { InlineSurveillanceReport } from '../components/InlineSurveillanceReport';
import { SeverityBadge } from '../components/SeverityBadge';
import { EmptyState, ErrorState, LoadingState } from '../components/StatusBox';
import { Badge, Button, Card, Modal, Toggle } from '../components/ui';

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
    object_id: number | null;
    confidence: number;
    consecutive_hits: number;
    window_size: number;
    source_model: string;
    class_scores: Record<string, number>;
    review_required: boolean;
  }>;
  raw_weapon_candidates?: Array<{
    bbox: number[];
    class_name: string;
    canonical_class: string;
    confidence: number;
    source: string;
    model: string;
    object_id: number | null;
  }>;
  live_gemini?: LiveGeminiState;
}

interface LiveGeminiPersonRow {
  holder: string;
  track_id: number | null;
  local_weapon: string;
  local_bucket: string;
  weapon: 'none' | 'gun' | 'knife' | 'other' | 'uncertain';
  action: string;
  reason: string;
  disagreement: boolean;
}

interface LiveGeminiState {
  enabled: boolean;
  status: 'off' | 'idle' | 'sending' | 'completed' | 'unavailable';
  display: string;
  sending?: boolean;
  trigger_reason?: string | null;
  last_checked_at?: string | null;
  persons: LiveGeminiPersonRow[];
  disagreements_count: number;
  summary?: string;
  reason?: string;
  frames_sent?: number;
  latency_ms?: number | null;
  interval_s?: number;
  cooldown_s?: number;
  calls_used: number;
  daily_limit: number;
  remaining_calls: number;
}

interface PhotoAnalysisResult {
  filename: string;
  width: number;
  height: number;
  detector_mode: string;
  inference_ms: number;
  people_count: number;
  suppressed_coco_count: number;
  weapon_model: string;
  weapon_model_status: string;
  annotated_image_data_url: string;
  detections?: Array<{ class_name: string; confidence: number; bbox?: number[] }>;
  weapons?: Array<{
    class_name: string;
    group_type?: string;
    length_class?: string;
    confidence: number;
    object_id?: number | null;
    linked_track_id?: number | null;
    linked_hand?: string | null;
    source_model?: string;
    class_scores?: Record<string, number>;
    review_required?: boolean;
    severity?: string;
  }>;
  raw_weapon_candidates?: Array<{
    bbox?: number[];
    class_name: string;
    canonical_class?: string;
    confidence: number;
    source?: string;
    model?: string;
    object_id?: number | null;
  }>;
  summary?: {
    total_objects: number;
    people_count: number;
    weapon_count: number;
    highest_severity: string;
    object_counts: Record<string, number>;
  };
}

const MAX_PHOTO_BYTES = 20 * 1024 * 1024;
const SUPPORTED_PHOTO_RE = /\.(jpe?g|png|webp|bmp)$/i;
const HEIC_PHOTO_RE = /\.(heic|heif)$/i;

function fmtPct(value: unknown, digits = 1): string {
  const n = typeof value === 'number' ? value : Number(value);
  return Number.isFinite(n) ? `${(n * 100).toFixed(digits)}%` : '—';
}

function PhotoAnalysisView({
  photoResult,
  onClear,
}: {
  photoResult: PhotoAnalysisResult;
  onClear: () => void;
}) {
  const weapons = Array.isArray(photoResult.weapons) ? photoResult.weapons : [];
  const detections = Array.isArray(photoResult.detections) ? photoResult.detections : [];
  const rawCandidates = Array.isArray(photoResult.raw_weapon_candidates)
    ? photoResult.raw_weapon_candidates
    : [];

  const objectCounts: Record<string, number> =
    photoResult.summary?.object_counts ??
    detections.reduce<Record<string, number>>((acc, d) => {
      const key = d?.class_name || 'unknown';
      acc[key] = (acc[key] || 0) + 1;
      return acc;
    }, {});
  const peopleCount = photoResult.summary?.people_count ?? photoResult.people_count ?? 0;
  const totalObjects = photoResult.summary?.total_objects ?? detections.length;
  const highestSeverity =
    photoResult.summary?.highest_severity ??
    (weapons.some((w) => (w.severity || '').toLowerCase() === 'critical')
      ? 'critical'
      : weapons.length > 0
      ? 'high'
      : 'none');
  const sortedCounts = Object.entries(objectCounts).sort((a, b) => b[1] - a[1]);

  return (
    <div className="space-y-4">
      <Card padding="lg" className="space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-line pb-3">
          <div>
            <h2 className="font-display text-[20px] font-semibold text-ink">
              Photo Analysis: {photoResult.filename || 'Uploaded photo'}
            </h2>
            <p className="text-[13px] text-muted mt-0.5">
              {photoResult.width ?? '—'}×{photoResult.height ?? '—'} ·{' '}
              {Number.isFinite(photoResult.inference_ms) ? `${photoResult.inference_ms} ms` : '—'} · weapon model:{' '}
              {photoResult.weapon_model || 'unavailable'} ({photoResult.weapon_model_status || 'unknown'})
              {(photoResult.suppressed_coco_count ?? 0) > 0 &&
                ` · overrode ${photoResult.suppressed_coco_count} cell phone/remote box(es)`}
            </p>
          </div>
          <Button variant="secondary" size="sm" onClick={onClear}>
            <X className="w-3.5 h-3.5" />
            Clear photo
          </Button>
        </div>

        <div className="grid lg:grid-cols-3 gap-5 items-start">
          <div className="lg:col-span-2 bg-subtle/60 border border-line rounded-xl overflow-hidden flex items-center justify-center">
            {photoResult.annotated_image_data_url ? (
              <img
                src={photoResult.annotated_image_data_url}
                alt={`Analyzed photo ${photoResult.filename || ''}`}
                className="w-full max-h-[580px] object-contain"
              />
            ) : (
              <p className="text-[13px] text-muted py-16 px-6">No preview image returned.</p>
            )}
          </div>

          <div className="space-y-4">
            <div>
              <h3 className="text-[13.5px] font-semibold text-ink mb-2">
                Possible weapons ({weapons.length})
              </h3>
              {weapons.length === 0 ? (
                <p className="text-[13px] text-muted">No weapons detected above threshold.</p>
              ) : (
                <div className="space-y-2">
                  {weapons.map((w, i) => (
                    <div key={i} className="border border-line rounded-lg p-2.5 bg-subtle/50 space-y-1">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-medium text-ink text-[13.5px]">{w.class_name || 'possible weapon'}</span>
                        <SeverityBadge value={w.severity || 'high'} />
                      </div>
                      <div className="text-[12px] text-muted">
                        {fmtPct(w.confidence)} · object #{w.object_id ?? '—'} ·{' '}
                        {w.linked_track_id != null
                          ? `holder #${w.linked_track_id} (${w.linked_hand || 'hand'})`
                          : 'unlinked'}{' '}
                        · {w.source_model || 'detector'}
                        {w.review_required && ' · review required'}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div>
              <h3 className="text-[13.5px] font-semibold text-ink mb-2">
                Detections ({detections.length}) · People ({peopleCount})
              </h3>
              {detections.length === 0 ? (
                <p className="text-[13px] text-muted">No objects detected in this photo.</p>
              ) : (
                <div className="flex flex-wrap gap-1.5">
                  {detections.map((d, i) => (
                    <Badge key={i} tone="neutral">
                      {d.class_name || 'object'} {fmtPct(d.confidence, 0)}
                    </Badge>
                  ))}
                </div>
              )}
            </div>

            <details className="border border-line rounded-lg p-2.5">
              <summary className="cursor-pointer text-[12.5px] font-medium text-ink">
                Raw weapon boxes ({rawCandidates.length})
              </summary>
              <div className="mt-2 space-y-1">
                {rawCandidates.length === 0 ? (
                  <p className="text-[11.5px] text-muted">No raw weapon candidate boxes recorded.</p>
                ) : (
                  rawCandidates.map((candidate, i) => (
                    <div key={i} className="text-[11.5px] text-muted">
                      {candidate.class_name || 'unknown'} → {candidate.canonical_class || candidate.class_name || 'unknown'} ·{' '}
                      {fmtPct(candidate.confidence)} · {candidate.source || 'detector'} · object #
                      {candidate.object_id ?? '—'} · box [
                      {(Array.isArray(candidate.bbox) ? candidate.bbox : []).map((v) => Math.round(Number(v))).join(', ')}]
                    </div>
                  ))
                )}
              </div>
            </details>
          </div>
        </div>
      </Card>

      {/* Simple text-only report for single photo */}
      <Card padding="lg" className="space-y-4">
        <div className="border-b border-line pb-3">
          <h2 className="font-display text-[20px] font-semibold text-ink">Photo Report</h2>
          <p className="text-[13px] text-muted mt-0.5">
            Single-image detection summary for {photoResult.filename || 'uploaded photo'}. Video timeline, loop, and FPS metrics do not apply to still photos.
          </p>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          <div className="bg-subtle/60 border border-line rounded-xl p-3.5">
            <div className="text-[12px] text-muted">People detected</div>
            <div className="text-[22px] font-semibold text-ink mt-0.5">{peopleCount}</div>
          </div>
          <div className="bg-subtle/60 border border-line rounded-xl p-3.5">
            <div className="text-[12px] text-muted">Objects detected</div>
            <div className="text-[22px] font-semibold text-ink mt-0.5">{totalObjects}</div>
          </div>
          <div className="bg-subtle/60 border border-line rounded-xl p-3.5">
            <div className="text-[12px] text-muted">Possible weapons</div>
            <div className="text-[22px] font-semibold text-ink mt-0.5">{weapons.length}</div>
          </div>
          <div className="bg-subtle/60 border border-line rounded-xl p-3.5">
            <div className="text-[12px] text-muted">Highest severity</div>
            <div className="mt-1.5">
              {highestSeverity === 'none' ? (
                <Badge tone="neutral">None</Badge>
              ) : (
                <SeverityBadge value={highestSeverity} />
              )}
            </div>
          </div>
        </div>

        {sortedCounts.length === 0 && weapons.length === 0 ? (
          <p className="text-[13.5px] text-muted">
            No objects or possible weapons were detected in this image.
          </p>
        ) : (
          <div className="grid md:grid-cols-2 gap-4">
            <div className="border border-line rounded-xl p-4 space-y-2">
              <h3 className="text-[13.5px] font-semibold text-ink">Detected objects breakdown</h3>
              {sortedCounts.length === 0 ? (
                <p className="text-[13px] text-muted">None detected.</p>
              ) : (
                <ul className="space-y-1 text-[13px]">
                  {sortedCounts.map(([cls, count]) => (
                    <li key={cls} className="flex items-center justify-between border-b border-line/60 last:border-b-0 py-1">
                      <span className="text-ink">{cls}</span>
                      <span className="text-muted font-medium">{count}</span>
                    </li>
                  ))}
                </ul>
              )}
            </div>

            <div className="border border-line rounded-xl p-4 space-y-2">
              <h3 className="text-[13.5px] font-semibold text-ink">Weapon findings</h3>
              {weapons.length === 0 ? (
                <p className="text-[13px] text-muted">No weapon candidates detected.</p>
              ) : (
                <ul className="space-y-1.5 text-[13px]">
                  {weapons.map((w, i) => (
                    <li key={i} className="flex items-center justify-between gap-2 border-b border-line/60 last:border-b-0 py-1">
                      <span className="text-ink">
                        {w.class_name || 'possible weapon'} ({fmtPct(w.confidence)})
                      </span>
                      <SeverityBadge value={w.severity || 'high'} />
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>
        )}

        <p className="text-[12px] text-muted border-t border-line pt-3">
          System info: mode {photoResult.detector_mode || 'cctv'} · weapon model {photoResult.weapon_model || 'unavailable'} ({photoResult.weapon_model_status || 'unknown'}) · inference {Number.isFinite(photoResult.inference_ms) ? `${photoResult.inference_ms} ms` : '—'}. Single-frame detections can be false positives or misses and require human review.
        </p>
      </Card>
    </div>
  );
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

interface DiscoveredWebcam {
  index: number;
  name: string;
  unique_id: string;
  width: number;
  height: number;
  resolution: string;
  available: boolean;
  in_use: boolean;
  error: string;
}

interface DiscoverResponse {
  cameras: DiscoveredWebcam[];
  permission_denied: boolean;
  permission_message: string;
  platform: string;
}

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
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [showAdd, setShowAdd] = useState(false);

  const [newName, setNewName] = useState('');
  const [newType, setNewType] = useState<'webcam' | 'rtsp' | 'file'>('webcam');
  const [newUri, setNewUri] = useState('0');
  const [newZoneGroup, setNewZoneGroup] = useState('default');
  const [newDetectorMode, setNewDetectorMode] = useState<'cctv' | 'aerial'>('cctv');
  const [discoveredCams, setDiscoveredCams] = useState<DiscoveredWebcam[]>([]);
  const [discoverLoading, setDiscoverLoading] = useState(false);
  const [discoverPermDenied, setDiscoverPermDenied] = useState(false);
  const [discoverPermMsg, setDiscoverPermMsg] = useState('');
  const [selectedWebcamIdx, setSelectedWebcamIdx] = useState<number | null>(null);
  const [previewUrl, setPreviewUrl] = useState('');
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState('');
  const [uploading, setUploading] = useState(false);
  const [analyzingPhoto, setAnalyzingPhoto] = useState(false);
  const [photoError, setPhotoError] = useState('');
  const [photoResult, setPhotoResult] = useState<PhotoAnalysisResult | null>(null);
  const [liveGeminiBusy, setLiveGeminiBusy] = useState(false);
  const [liveGeminiErr, setLiveGeminiErr] = useState('');

  const [toggles, setToggles] = useState<OverlayToggles>({
    boxes: true,
    ids: true,
    skeleton: true,
    hands: true,
    zones: true,
    trails: true,
    blur_faces: false,
  });

  // Video zoom & pan (up to 4x). Transform applies directly to the MJPEG <img> so detection boxes stay aligned.
  const [videoZoom, setVideoZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const panDragRef = useRef<{ startX: number; startY: number; origX: number; origY: number } | null>(null);
  const resetZoom = () => {
    setVideoZoom(1);
    setPan({ x: 0, y: 0 });
  };
  const clampZoom = (z: number) => Math.max(1, Math.min(4, Number(z.toFixed(2))));
  const handleWheelZoom = (e: WheelEvent<HTMLDivElement>) => {
    if (!selectedCam || liveState?.status !== 'online') return;
    e.preventDefault();
    const next = clampZoom(videoZoom + (e.deltaY < 0 ? 0.25 : -0.25));
    setVideoZoom(next);
    if (next === 1) setPan({ x: 0, y: 0 });
  };
  const handlePanStart = (e: ReactMouseEvent<HTMLDivElement>) => {
    if (videoZoom <= 1) return;
    panDragRef.current = { startX: e.clientX, startY: e.clientY, origX: pan.x, origY: pan.y };
  };
  const handlePanMove = (e: ReactMouseEvent<HTMLDivElement>) => {
    if (!panDragRef.current) return;
    setPan({
      x: panDragRef.current.origX + (e.clientX - panDragRef.current.startX),
      y: panDragRef.current.origY + (e.clientY - panDragRef.current.startY),
    });
  };
  const handlePanEnd = () => {
    panDragRef.current = null;
  };

  const canEdit = user.role === 'admin' || user.role === 'operator';

  const loadCameras = async () => {
    setError('');
    try {
      const list = await apiFetch<Camera[]>('/api/cameras');
      setCameras(list);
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
    if (selectedId === null || photoResult !== null) return;
    const poll = async () => {
      try {
        const st = await apiFetch<LiveState>(`/api/cameras/${selectedId}/state`);
        setLiveState(st);
      } catch {
        // ignore transient poll error
      }
    };
    poll();
    const id = window.setInterval(poll, 450);
    return () => window.clearInterval(id);
  }, [selectedId, photoResult]);

  const discoverWebcams = async () => {
    setDiscoverLoading(true);
    setPreviewUrl('');
    setPreviewError('');
    try {
      const res = await apiFetch<DiscoverResponse>('/api/cameras/discover?probe=true');
      setDiscoveredCams(res.cameras || []);
      setDiscoverPermDenied(Boolean(res.permission_denied));
      setDiscoverPermMsg(res.permission_message || '');
      if (res.cameras?.length > 0) {
        const firstAvailable = res.cameras.find((c) => c.available) || res.cameras[0];
        setSelectedWebcamIdx((prev) => {
          if (prev !== null && res.cameras.some((c) => c.index === prev)) return prev;
          return firstAvailable.index;
        });
        setNewUri(String(firstAvailable.index));
      } else {
        setSelectedWebcamIdx(null);
      }
    } catch (err) {
      setDiscoverPermMsg(err instanceof Error ? err.message : 'Failed discovering local cameras');
    } finally {
      setDiscoverLoading(false);
    }
  };

  useEffect(() => {
    if (showAdd && newType === 'webcam') {
      discoverWebcams();
    } else if (!showAdd) {
      setPreviewUrl('');
      setPreviewError('');
    }
  }, [showAdd, newType]);

  const handlePreviewWebcam = async () => {
    if (selectedWebcamIdx === null) return;
    setPreviewLoading(true);
    setPreviewError('');
    setPreviewUrl('');
    try {
      const url = authMediaUrl(`/api/cameras/discover/${selectedWebcamIdx}/preview?t=${Date.now()}`);
      const resp = await fetch(url);
      if (!resp.ok) {
        let detail = `Preview failed (${resp.status})`;
        try {
          const data = await resp.json();
          if (data?.detail) detail = String(data.detail);
        } catch {
          // ignore non-json error body
        }
        setPreviewError(detail);
        return;
      }
      const blob = await resp.blob();
      const objUrl = URL.createObjectURL(blob);
      setPreviewUrl((prev) => {
        if (prev.startsWith('blob:')) URL.revokeObjectURL(prev);
        return objUrl;
      });
    } catch (err) {
      setPreviewError(err instanceof Error ? err.message : 'Preview failed');
    } finally {
      setPreviewLoading(false);
    }
  };

  const handleAddCamera = async (e: FormEvent) => {
    e.preventDefault();
    try {
      let sourceUri = newUri;
      let camName = newName.trim();
      let calibrationJson: Record<string, unknown> | undefined = undefined;

      if (newType === 'webcam') {
        const chosen = discoveredCams.find((c) => c.index === selectedWebcamIdx);
        if (!chosen) {
          setError('Please select a camera from the dropdown (or click Refresh).');
          return;
        }
        sourceUri = String(chosen.index);
        if (!camName) camName = chosen.name;
        calibrationJson = {
          webcam_identity: {
            index: chosen.index,
            name: chosen.name,
            unique_id: chosen.unique_id || '',
          },
        };
      }

      const cam = await apiFetch<Camera>('/api/cameras', {
        method: 'POST',
        body: JSON.stringify({
          name: camName || 'Camera',
          source_type: newType,
          source_uri: sourceUri,
          zone_group: newZoneGroup,
          detector_mode: newDetectorMode,
          enabled: true,
          calibration_json: calibrationJson,
        }),
      });
      setPreviewUrl((prev) => {
        if (prev.startsWith('blob:')) URL.revokeObjectURL(prev);
        return '';
      });
      setShowAdd(false);
      setNewName('');
      await loadCameras();
      setSelectedId(cam.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed adding camera');
    }
  };

  const handleStopCamera = async (id: number) => {
    try {
      await apiFetch(`/api/cameras/${id}/stop`, { method: 'POST' });
      await loadCameras();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed stopping camera');
    }
  };

  const handleStartCamera = async (id: number) => {
    try {
      await apiFetch(`/api/cameras/${id}/start`, { method: 'POST' });
      await loadCameras();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed starting camera');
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

  const handlePhotoUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setPhotoError('');
    setError('');
    if (HEIC_PHOTO_RE.test(file.name) || file.type === 'image/heic' || file.type === 'image/heif') {
      setPhotoError('HEIC/HEIF photos are not supported. Please convert to JPG, PNG, or WEBP and upload again.');
      e.target.value = '';
      return;
    }
    if (!SUPPORTED_PHOTO_RE.test(file.name)) {
      setPhotoError('Unsupported image format. Please upload a JPG, PNG, WEBP, or BMP photo.');
      e.target.value = '';
      return;
    }
    if (file.size === 0) {
      setPhotoError('Selected photo file is empty.');
      e.target.value = '';
      return;
    }
    if (file.size > MAX_PHOTO_BYTES) {
      setPhotoError('Photo is too large (max 20 MB). Please resize or compress it and try again.');
      e.target.value = '';
      return;
    }
    setAnalyzingPhoto(true);
    try {
      const form = new FormData();
      form.append('file', file);
      const res = await apiFetch<PhotoAnalysisResult>(
        `/api/cameras/analyze-photo?blur_faces=${toggles.blur_faces}`,
        { method: 'POST', body: form }
      );
      setPhotoResult(res);
    } catch (err) {
      setPhotoError(err instanceof Error ? err.message : 'Photo analysis failed');
    } finally {
      setAnalyzingPhoto(false);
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

  const handleToggleLiveGemini = async (enabled: boolean) => {
    if (selectedId === null) return;
    setLiveGeminiBusy(true);
    setLiveGeminiErr('');
    try {
      const next = await apiFetch<LiveGeminiState>(`/api/cameras/${selectedId}/live-gemini`, {
        method: 'POST',
        body: JSON.stringify({ enabled }),
      });
      setLiveState((prev) => (prev ? { ...prev, live_gemini: next } : prev));
    } catch (err) {
      setLiveGeminiErr(err instanceof Error ? err.message : 'Failed toggling Live Gemini check');
    } finally {
      setLiveGeminiBusy(false);
    }
  };

  const handleIntervalLiveGemini = async (interval_s: number) => {
    if (selectedId === null) return;
    const enabled = Boolean(liveState?.live_gemini?.enabled);
    try {
      const next = await apiFetch<LiveGeminiState>(`/api/cameras/${selectedId}/live-gemini`, {
        method: 'POST',
        body: JSON.stringify({ enabled, interval_s }),
      });
      setLiveState((prev) => (prev ? { ...prev, live_gemini: next } : prev));
    } catch (err) {
      setLiveGeminiErr(err instanceof Error ? err.message : 'Failed updating interval');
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
        {canEdit && (
          <div className="flex flex-wrap items-center gap-2">
            <label className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-[14px] font-medium bg-card text-ink border border-line hover:bg-subtle hover:border-line-strong ui-transition cursor-pointer">
              <ImageIcon className="w-4 h-4 text-muted" />
              {analyzingPhoto ? 'Analyzing…' : 'Upload photo'}
              <input type="file" accept="image/*" className="hidden" onChange={handlePhotoUpload} disabled={analyzingPhoto} />
            </label>
            <label className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-[14px] font-medium bg-card text-ink border border-line hover:bg-subtle hover:border-line-strong ui-transition cursor-pointer">
              <Upload className="w-4 h-4 text-muted" />
              {uploading ? 'Uploading…' : 'Upload video'}
              <input type="file" accept="video/*" className="hidden" onChange={handleUpload} disabled={uploading} />
            </label>
            <Button variant="primary" onClick={() => setShowAdd(true)}>
              <Plus className="w-4 h-4" />
              Add camera
            </Button>
          </div>
        )}
      </header>

      {error && <ErrorState message={error} onRetry={loadCameras} />}
      {photoError && <ErrorState title="Photo upload failed" message={photoError} />}

      {photoResult ? (
        <ErrorBoundary title="Photo display error" onReset={() => setPhotoResult(null)}>
          <PhotoAnalysisView photoResult={photoResult} onClear={() => setPhotoResult(null)} />
        </ErrorBoundary>
      ) : (
        <>
          {cameras.length === 0 ? (
            <Card>
              <EmptyState
                title="No cameras connected"
                description="Upload a sample video file or add your webcam (source 0) or an RTSP stream to begin live monitoring."
              />
            </Card>
          ) : (
            <div className="space-y-4 min-w-0">
          {/* Full-width video + camera pills + simple toggles */}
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
                      onClick={() => { setSelectedId(cam.id); resetZoom(); }}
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
                <div className="flex flex-wrap items-center gap-2">
                  {/* Video zoom controls (up to 4x) */}
                  <div className="inline-flex items-center gap-1 bg-page border border-line rounded-lg px-1.5 py-0.5 text-[12px]">
                    <button
                      type="button"
                      aria-label="Zoom out video"
                      onClick={() => {
                        const nz = clampZoom(videoZoom - 0.5);
                        setVideoZoom(nz);
                        if (nz === 1) setPan({ x: 0, y: 0 });
                      }}
                      className="p-1 text-muted hover:text-ink cursor-pointer"
                    >
                      <ZoomOut className="w-3.5 h-3.5" />
                    </button>
                    <span className="font-mono text-ink min-w-[34px] text-center">{videoZoom.toFixed(1)}×</span>
                    <button
                      type="button"
                      aria-label="Zoom in video"
                      onClick={() => setVideoZoom(clampZoom(videoZoom + 0.5))}
                      className="p-1 text-muted hover:text-ink cursor-pointer"
                    >
                      <ZoomIn className="w-3.5 h-3.5" />
                    </button>
                    {videoZoom > 1 && (
                      <button
                        type="button"
                        onClick={resetZoom}
                        className="inline-flex items-center gap-1 pl-1.5 pr-1 border-l border-line text-muted hover:text-ink cursor-pointer"
                      >
                        <RotateCcw className="w-3 h-3" />
                        Reset
                      </button>
                    )}
                  </div>
                  {selectedCam && canEdit && (
                    <>
                      {selectedCam.enabled ? (
                        <Button
                          size="sm"
                          variant="secondary"
                          onClick={() => handleStopCamera(selectedCam.id)}
                          title="Stop and release camera"
                        >
                          <Square className="w-3.5 h-3.5" />
                          Stop
                        </Button>
                      ) : (
                        <Button
                          size="sm"
                          variant="primary"
                          onClick={() => handleStartCamera(selectedCam.id)}
                          title="Start camera"
                        >
                          <Play className="w-3.5 h-3.5" />
                          Start
                        </Button>
                      )}
                      <select
                        aria-label="Detector mode"
                        value={selectedCam.detector_mode}
                        onChange={(e) => handleSwitchMode(selectedCam, e.target.value as 'cctv' | 'aerial')}
                        className="bg-page border border-line rounded-lg px-2.5 py-1 text-[13px] text-ink focus:outline-none focus:border-accent"
                      >
                        <option value="cctv">Standard (CCTV)</option>
                        <option value="aerial">Aerial</option>
                      </select>
                    </>
                  )}
                </div>
              </div>

              <div
                onWheel={handleWheelZoom}
                onMouseDown={handlePanStart}
                onMouseMove={handlePanMove}
                onMouseUp={handlePanEnd}
                onMouseLeave={handlePanEnd}
                className={`bg-[#1F1E1C] aspect-video flex items-center justify-center relative overflow-hidden select-none ${
                  videoZoom > 1 ? 'cursor-grab active:cursor-grabbing' : ''
                }`}
              >
                {selectedCam && liveState?.status === 'online' ? (
                  <img
                    src={streamUrl}
                    alt={selectedCam.name}
                    draggable={false}
                    style={{
                      transform: `translate(${pan.x}px, ${pan.y}px) scale(${videoZoom})`,
                      transformOrigin: 'center center',
                    }}
                    className="w-full h-full object-contain"
                  />
                ) : (
                  <div className="text-center px-6 py-10 max-w-md">
                    <VideoOff className="w-9 h-9 text-[#A7A299] mx-auto mb-2" />
                    <p className="text-[15px] text-[#FAF9F5] font-medium">
                      {liveState?.status === 'disconnected' || liveState?.last_error === 'Camera disconnected'
                        ? 'Camera disconnected'
                        : 'Camera offline or waiting for frames'}
                    </p>
                    <p className="text-[13px] text-[#A7A299] mt-1">
                      {liveState?.status === 'disconnected' || liveState?.last_error === 'Camera disconnected'
                        ? 'Your chosen webcam is unplugged. Waiting to reconnect automatically — built-in camera will NOT be used.'
                        : liveState?.last_error || 'Automatic reconnect is active.'}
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

            {/* Feature 1: Live Gemini Camera Check (OFF by default, zero saved snapshots) */}
            {selectedCam && (
              <Card padding="sm" className="space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex flex-wrap items-center gap-3">
                    <Toggle
                      label="Live Gemini Check"
                      checked={Boolean(liveState?.live_gemini?.enabled)}
                      onChange={handleToggleLiveGemini}
                    />
                    {liveState?.live_gemini?.enabled && (
                      <Badge tone={liveState.live_gemini.status === 'unavailable' ? 'critical' : 'high'}>
                        {liveState.live_gemini.status === 'unavailable'
                          ? 'AI unavailable'
                          : liveState.live_gemini.sending
                          ? 'Sending frames to Gemini…'
                          : 'Sending frames to Gemini'}
                      </Badge>
                    )}
                    {liveState?.live_gemini && liveState.live_gemini.disagreements_count > 0 && (
                      <Badge tone="critical">
                        {liveState.live_gemini.disagreements_count} disagreement(s)
                      </Badge>
                    )}
                  </div>
                  <div className="flex flex-wrap items-center gap-3 text-[12px] text-muted">
                    {canEdit && (
                      <label className="inline-flex items-center gap-1.5">
                        Interval
                        <select
                          aria-label="Live Gemini interval"
                          value={Math.round(liveState?.live_gemini?.interval_s ?? 15)}
                          onChange={(e) => handleIntervalLiveGemini(Number(e.target.value))}
                          disabled={liveGeminiBusy}
                          className="bg-page border border-line rounded-md px-2 py-0.5 text-[12px] text-ink"
                        >
                          <option value={10}>10s</option>
                          <option value={15}>15s</option>
                          <option value={30}>30s</option>
                          <option value={60}>60s</option>
                        </select>
                      </label>
                    )}
                    <span className="font-mono">
                      Remaining calls: <strong className="text-ink">{liveState?.live_gemini?.remaining_calls ?? '—'}</strong>
                      /{liveState?.live_gemini?.daily_limit ?? '—'}
                    </span>
                    <span className="text-[11.5px]">Cooldown {liveState?.live_gemini?.cooldown_s ?? 12}s · No live snapshots saved</span>
                  </div>
                </div>

                {liveGeminiErr && <p className="text-[12.5px] text-critical">{liveGeminiErr}</p>}

                {liveState?.live_gemini?.enabled && liveState.live_gemini.status === 'unavailable' && (
                  <p className="text-[12.5px] text-critical bg-critical/5 border border-critical/20 rounded-lg px-3 py-2">
                    AI unavailable — {liveState.live_gemini.reason || 'Gemini check failed'}. Local detection continues uninterrupted.
                  </p>
                )}

                {liveState?.live_gemini?.enabled && liveState.live_gemini.persons?.length > 0 && (
                  <div className="overflow-x-auto">
                    <table className="w-full text-[12.5px] border-collapse">
                      <thead>
                        <tr className="border-b border-line text-left text-muted">
                          <th className="py-1.5 pr-3 font-medium">Person</th>
                          <th className="py-1.5 pr-3 font-medium">Local Result</th>
                          <th className="py-1.5 pr-3 font-medium">Gemini Result</th>
                          <th className="py-1.5 pr-3 font-medium">Action</th>
                          <th className="py-1.5 pr-3 font-medium">Reason</th>
                          <th className="py-1.5 font-medium">Status</th>
                        </tr>
                      </thead>
                      <tbody>
                        {liveState.live_gemini.persons.map((row, idx) => (
                          <tr
                            key={`${row.holder}-${idx}`}
                            className={`border-b border-line/60 last:border-b-0 ${
                              row.disagreement ? 'bg-critical/5' : ''
                            }`}
                          >
                            <td className="py-1.5 pr-3 font-medium text-ink">{row.holder}</td>
                            <td className="py-1.5 pr-3 text-ink">{row.local_weapon}</td>
                            <td className="py-1.5 pr-3 font-medium text-ink">{row.weapon}</td>
                            <td className="py-1.5 pr-3 text-muted">{row.action}</td>
                            <td className="py-1.5 pr-3 text-muted max-w-[320px]">{row.reason}</td>
                            <td className="py-1.5">
                              {row.disagreement ? (
                                <Badge tone="critical">Disagreement</Badge>
                              ) : (
                                <Badge tone="low">Agree</Badge>
                              )}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                    <div className="text-[11px] text-muted mt-1.5">
                      Last trigger: {liveState.live_gemini.trigger_reason || '—'} · Frames sent: {liveState.live_gemini.frames_sent ?? 0}
                      {liveState.live_gemini.latency_ms != null && ` · ${liveState.live_gemini.latency_ms} ms`}
                    </div>
                  </div>
                )}

                {liveState?.live_gemini?.enabled &&
                  liveState.live_gemini.status !== 'unavailable' &&
                  (!liveState.live_gemini.persons || liveState.live_gemini.persons.length === 0) && (
                    <p className="text-[12px] text-muted">
                      Waiting for a person, possible weapon, or periodic interval to send a short frame burst (never every frame).
                    </p>
                  )}
              </Card>
            )}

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
                      <span className="text-muted">{t.activity ? ` · ${t.activity}` : ''} · {(t.confidence * 100).toFixed(0)}%</span>
                    </div>
                  ))}
                </div>
              )}
              {liveState?.weapons && liveState.weapons.length > 0 && (
                <div className="mt-3 space-y-1.5">
                  {liveState.weapons.map((w, index) => (
                    <div key={`${w.object_id}-${index}`} className="text-[12.5px] text-ink">
                      <span className="font-medium">Weapon object #{w.object_id ?? '—'}: {w.class_name}</span>
                      <span className="text-muted"> · {(w.confidence * 100).toFixed(1)}% · {w.consecutive_hits}/{w.window_size} frames</span>
                      {w.review_required && <Badge tone="neutral">Review</Badge>}
                    </div>
                  ))}
                </div>
              )}
              <details className="mt-3 border-t border-line pt-2">
                <summary className="cursor-pointer text-[12.5px] font-medium text-muted">
                  Raw weapon boxes ({liveState?.raw_weapon_candidates?.length || 0})
                </summary>
                <div className="mt-2 space-y-1">
                  {(liveState?.raw_weapon_candidates || []).map((candidate, index) => (
                    <div key={index} className="text-[11.5px] text-muted">
                      {candidate.class_name} → {candidate.canonical_class} · {(candidate.confidence * 100).toFixed(1)}% · {candidate.source} · object #{candidate.object_id ?? '—'} · box [{candidate.bbox.map((v) => Math.round(v)).join(', ')}]
                    </div>
                  ))}
                  {!liveState?.raw_weapon_candidates?.length && (
                    <p className="text-[11.5px] text-muted">No weapon boxes in this frame.</p>
                  )}
                </div>
              </details>
            </Card>
        </div>
      )}

      {/* Deep Analysis (uploaded videos only — leaves live mode untouched) */}
      {selectedCam?.source_type === 'file' && (
        <DeepAnalysisPanel
          cameraId={selectedCam.id}
          canEdit={canEdit}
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

          {/* Full-width Inline Surveillance Report (always visible, auto-updating, no images) */}
          {selectedCam && (
            <InlineSurveillanceReport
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
        </>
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
              required={newType !== 'webcam'}
              placeholder={newType === 'webcam' ? 'Optional (auto-filled from camera)' : 'e.g. Front entrance'}
              className="w-full bg-page border border-line rounded-lg px-3 py-2 text-[14px] text-ink focus:outline-none focus:border-accent"
            />
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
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
                <option value="cctv">Standard (CCTV)</option>
                <option value="aerial">Aerial</option>
              </select>
            </div>
          </div>

          {newType === 'webcam' ? (
            <div className="space-y-3">
              <div>
                <div className="flex items-center justify-between mb-1">
                  <label className="block text-[13px] font-medium text-ink">Camera</label>
                  <div className="flex items-center gap-1.5">
                    <Button type="button" size="sm" variant="secondary" onClick={discoverWebcams} disabled={discoverLoading}>
                      <RefreshCw className={`w-3.5 h-3.5 ${discoverLoading ? 'animate-spin' : ''}`} />
                      {discoverLoading ? 'Scanning…' : 'Refresh'}
                    </Button>
                    <Button
                      type="button"
                      size="sm"
                      variant="secondary"
                      onClick={handlePreviewWebcam}
                      disabled={previewLoading || selectedWebcamIdx === null}
                    >
                      <Eye className="w-3.5 h-3.5" />
                      {previewLoading ? 'Loading…' : 'Preview'}
                    </Button>
                  </div>
                </div>
                <select
                  aria-label="Camera"
                  value={selectedWebcamIdx ?? ''}
                  onChange={(e) => {
                    const idx = Number(e.target.value);
                    setSelectedWebcamIdx(Number.isFinite(idx) ? idx : null);
                    setNewUri(String(idx));
                    setPreviewUrl((prev) => {
                      if (prev.startsWith('blob:')) URL.revokeObjectURL(prev);
                      return '';
                    });
                    setPreviewError('');
                  }}
                  className="w-full bg-page border border-line rounded-lg px-3 py-2 text-[14px] text-ink focus:outline-none focus:border-accent"
                >
                  {discoveredCams.length === 0 ? (
                    <option value="">
                      {discoverLoading ? 'Scanning attached cameras…' : 'No cameras found'}
                    </option>
                  ) : (
                    discoveredCams.map((cam) => (
                      <option key={`${cam.index}-${cam.unique_id || cam.name}`} value={cam.index}>
                        {cam.name} · {cam.resolution} (index {cam.index}){cam.in_use ? ' [in use]' : !cam.available ? ' [unavailable]' : ''}
                      </option>
                    ))
                  )}
                </select>
              </div>

              {discoverPermDenied && (
                <div className="text-[12.5px] text-critical bg-critical-soft border border-critical/30 rounded-lg px-3 py-2">
                  {discoverPermMsg || 'macOS camera permission is missing. Allow Camera access in System Settings → Privacy & Security → Camera.'}
                </div>
              )}

              {previewError && (
                <div className="text-[12.5px] text-critical bg-critical-soft border border-critical/30 rounded-lg px-3 py-2">
                  {previewError}
                </div>
              )}

              {previewUrl && (
                <div className="rounded-xl overflow-hidden border border-line bg-[#1A1917]">
                  <img src={previewUrl} alt="Webcam preview" className="w-full max-h-[220px] object-contain mx-auto block" />
                  <div className="px-3 py-1.5 text-[11.5px] text-[#A7A299] flex items-center justify-between bg-black/50">
                    <span>Preview only — camera released automatically &amp; no snapshot saved</span>
                    <button
                      type="button"
                      onClick={() =>
                        setPreviewUrl((prev) => {
                          if (prev.startsWith('blob:')) URL.revokeObjectURL(prev);
                          return '';
                        })
                      }
                      className="text-white hover:underline cursor-pointer"
                    >
                      Hide
                    </button>
                  </div>
                </div>
              )}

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
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <label className="block text-[13px] font-medium text-ink mb-1">URI or path</label>
                <input
                  value={newUri}
                  onChange={(e) => setNewUri(e.target.value)}
                  required
                  placeholder={newType === 'rtsp' ? 'rtsp://…' : '/path/to/video.mp4'}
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
          )}
          <div className="flex justify-end gap-2 pt-2">
            <Button variant="secondary" onClick={() => setShowAdd(false)}>Cancel</Button>
            <Button type="submit" variant="primary">Save & start camera</Button>
          </div>
        </form>
      </Modal>
    </div>
  );
}
