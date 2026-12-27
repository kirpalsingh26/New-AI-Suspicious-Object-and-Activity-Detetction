import { ChangeEvent, FormEvent, useEffect, useState } from 'react';
import { Plus, Trash2, Upload, Video, VideoOff } from 'lucide-react';
import { apiFetch, authMediaUrl, Camera, User } from '../api/client';
import { SeverityBadge } from '../components/SeverityBadge';
import { EmptyState, ErrorState, LoadingState } from '../components/StatusBox';

interface LiveState {
  camera_id: number;
  status: string;
  fps?: number;
  inference_ms?: number;
  crowd_count?: number;
  last_error?: string;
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
  const [uploading, setUploading] = useState(false);

  const [toggles, setToggles] = useState({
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
    if (selectedId === null) return;
    const poll = async () => {
      try {
        const st = await apiFetch<LiveState>(`/api/cameras/${selectedId}/state`);
        setLiveState(st);
      } catch {
        // ignore transient poll error
      }
    };
    poll();
    const id = window.setInterval(poll, 1000);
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

  if (loading) return <LoadingState label="Loading cameras..." />;

  const query = Object.entries(toggles)
    .map(([k, v]) => `${k}=${v}`)
    .join('&');
  const streamUrl = selectedId !== null ? authMediaUrl(`/api/cameras/${selectedId}/stream?${query}`) : '';
  const selectedCam = cameras.find((c) => c.id === selectedId) || null;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-white">Live Surveillance</h2>
          <p className="text-xs text-slate-400">Webcam, uploaded video file, or RTSP/IP camera streams with live overlay toggles</p>
        </div>
        {canEdit && (
          <div className="flex items-center gap-2">
            <label className="inline-flex items-center gap-1.5 bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-100 text-xs font-medium px-3 py-2 rounded-lg cursor-pointer">
              <Upload className="w-4 h-4 text-cyan-400" />
              {uploading ? 'Uploading...' : 'Upload Video'}
              <input type="file" accept="video/*" className="hidden" onChange={handleUpload} disabled={uploading} />
            </label>
            <button
              onClick={() => setShowAdd(!showAdd)}
              className="inline-flex items-center gap-1.5 bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-semibold px-3 py-2 rounded-lg cursor-pointer"
            >
              <Plus className="w-4 h-4" /> Add Camera
            </button>
          </div>
        )}
      </div>

      {error && <ErrorState message={error} onRetry={loadCameras} />}

      {showAdd && (
        <form onSubmit={handleAddCamera} className="bg-slate-900 border border-slate-700 rounded-xl p-4 grid sm:grid-cols-6 gap-3 items-end">
          <div>
            <label className="block text-[11px] text-slate-400 mb-1">Name</label>
            <input value={newName} onChange={(e) => setNewName(e.target.value)} required placeholder="Front Door" className="w-full bg-slate-950 border border-slate-700 rounded px-2.5 py-1.5 text-sm text-white" />
          </div>
          <div>
            <label className="block text-[11px] text-slate-400 mb-1">Source Type</label>
            <select value={newType} onChange={(e) => setNewType(e.target.value as 'webcam' | 'rtsp' | 'file')} className="w-full bg-slate-950 border border-slate-700 rounded px-2.5 py-1.5 text-sm text-white">
              <option value="webcam">Webcam</option>
              <option value="rtsp">RTSP / IP Cam</option>
              <option value="file">Local File Path</option>
            </select>
          </div>
          <div>
            <label className="block text-[11px] text-slate-400 mb-1">URI / Index</label>
            <input value={newUri} onChange={(e) => setNewUri(e.target.value)} required placeholder="0 or rtsp://..." className="w-full bg-slate-950 border border-slate-700 rounded px-2.5 py-1.5 text-sm text-white" />
          </div>
          <div>
            <label className="block text-[11px] text-slate-400 mb-1">Zone Group</label>
            <input value={newZoneGroup} onChange={(e) => setNewZoneGroup(e.target.value)} placeholder="lobby" className="w-full bg-slate-950 border border-slate-700 rounded px-2.5 py-1.5 text-sm text-white" />
          </div>
          <div>
            <label className="block text-[11px] text-slate-400 mb-1">Detector Mode</label>
            <select value={newDetectorMode} onChange={(e) => setNewDetectorMode(e.target.value as 'cctv' | 'aerial')} className="w-full bg-slate-950 border border-slate-700 rounded px-2.5 py-1.5 text-sm text-white">
              <option value="cctv">Standard (CCTV / Webcam)</option>
              <option value="aerial">Aerial (drone)</option>
            </select>
          </div>
          <button type="submit" className="bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-semibold px-3 py-2 rounded cursor-pointer">Save & Start</button>
        </form>
      )}

      {cameras.length === 0 ? (
        <EmptyState title="No cameras configured" description="Upload a test video file or add a webcam (index 0) / RTSP camera to begin live detection." />
      ) : (
        <div className="grid lg:grid-cols-4 gap-5">
          {/* Camera List */}
          <div className="space-y-2 lg:col-span-1">
            {cameras.map((cam) => (
              <div
                key={cam.id}
                onClick={() => setSelectedId(cam.id)}
                className={`p-3 rounded-lg border cursor-pointer flex items-center justify-between gap-2 ${
                  selectedId === cam.id ? 'bg-slate-800 border-cyan-500/70' : 'bg-slate-900 border-slate-800 hover:border-slate-700'
                }`}
              >
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5">
                    {cam.status === 'online' ? <Video className="w-3.5 h-3.5 text-emerald-400 shrink-0" /> : <VideoOff className="w-3.5 h-3.5 text-slate-500 shrink-0" />}
                    <span className="text-sm font-medium text-white truncate">{cam.name}</span>
                  </div>
                  <div className="text-[11px] text-slate-400 mt-0.5 flex items-center gap-2">
                    <span className="uppercase">{cam.source_type}</span>
                    <span className={`px-1 rounded text-[10px] font-semibold ${cam.detector_mode === 'aerial' ? 'bg-indigo-500/20 text-indigo-300 border border-indigo-500/40' : 'bg-slate-800 text-slate-300'}`}>
                      {cam.detector_mode === 'aerial' ? 'AERIAL' : 'CCTV'}
                    </span>
                    <span>group: {cam.zone_group}</span>
                  </div>
                </div>
                <div className="flex items-center gap-1.5 shrink-0">
                  <SeverityBadge value={cam.status} />
                  {user.role === 'admin' && (
                    <button onClick={(e) => { e.stopPropagation(); handleDelete(cam.id); }} className="text-slate-500 hover:text-red-400 p-1 cursor-pointer" title="Delete camera">
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  )}
                </div>
              </div>
            ))}
          </div>

          {/* Stream + Overlays */}
          <div className="lg:col-span-3 space-y-4">
            <div className="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden">
              <div className="px-4 py-2.5 border-b border-slate-800 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-xs text-slate-300">
                  <span className="font-semibold text-white">{selectedCam?.name}</span>
                  <SeverityBadge value={liveState?.status || 'offline'} />
                  {selectedCam && canEdit && (
                    <select
                      value={selectedCam.detector_mode}
                      onChange={(e) => handleSwitchMode(selectedCam, e.target.value as 'cctv' | 'aerial')}
                      className="bg-slate-950 border border-slate-700 rounded px-2 py-0.5 text-[11px] text-cyan-200"
                      title="Select detector mode for this camera"
                    >
                      <option value="cctv">Standard (CCTV / Webcam)</option>
                      <option value="aerial">Aerial (drone)</option>
                    </select>
                  )}
                  {liveState?.fps !== undefined && <span className="text-slate-400">{liveState.fps.toFixed(1)} FPS</span>}
                  {liveState?.inference_ms !== undefined && <span className="text-slate-400">{liveState.inference_ms} ms</span>}
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {(Object.keys(toggles) as Array<keyof typeof toggles>).map((k) => (
                    <button
                      key={k}
                      onClick={() => setToggles((prev) => ({ ...prev, [k]: !prev[k] }))}
                      className={`text-[11px] px-2 py-1 rounded border cursor-pointer capitalize ${
                        toggles[k] ? 'bg-cyan-500/20 text-cyan-300 border-cyan-500/50' : 'bg-slate-950 text-slate-500 border-slate-700'
                      }`}
                    >
                      {k.replace('_', ' ')}
                    </button>
                  ))}
                </div>
              </div>

              <div className="bg-black aspect-video flex items-center justify-center relative">
                {selectedCam && liveState?.status === 'online' ? (
                  <img src={streamUrl} alt={selectedCam.name} className="w-full h-full object-contain" />
                ) : (
                  <div className="text-center p-6">
                    <VideoOff className="w-10 h-10 text-slate-600 mx-auto mb-2" />
                    <p className="text-sm text-slate-300">Camera Offline / Waiting for frames</p>
                    <p className="text-xs text-slate-500 mt-1">{liveState?.last_error || 'Auto-reconnect active'}</p>
                  </div>
                )}
              </div>
            </div>

            {/* Live Track Summary */}
            <div className="grid md:grid-cols-2 gap-4">
              <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
                <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
                  Active Tracks ({liveState?.tracks?.length || 0})
                </h4>
                {!liveState?.tracks?.length ? (
                  <p className="text-xs text-slate-500">No active detections on this camera.</p>
                ) : (
                  <div className="space-y-1.5 max-h-48 overflow-y-auto">
                    {liveState.tracks.map((t) => (
                      <div key={t.track_id} className="flex items-center justify-between text-xs bg-slate-950 px-2.5 py-1.5 rounded border border-slate-800">
                        <span className="text-slate-100 font-medium">#{t.track_id} {t.class_name} ({(t.confidence * 100).toFixed(0)}%)</span>
                        <span className="text-slate-400">{t.activity} · {t.speed_hps.toFixed(1)} h/s · face: {t.face_status}</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
              <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
                <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
                  Weapon Candidates ({liveState?.weapons?.length || 0})
                </h4>
                {!liveState?.weapons?.length ? (
                  <p className="text-xs text-slate-500">No weapon candidates detected.</p>
                ) : (
                  <div className="space-y-1.5">
                    {liveState.weapons.map((w, i) => (
                      <div key={i} className="text-xs bg-red-950/30 border border-red-800/50 rounded px-2.5 py-1.5 text-red-200 flex justify-between">
                        <span>{w.class_name} ({w.group_type}/{w.length_class}) [{w.source_model}]</span>
                        <span className="font-mono">{w.consecutive_hits}/{w.window_size}</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
