import { MouseEvent, useEffect, useState } from 'react';
import { Trash2, Undo2 } from 'lucide-react';
import { apiFetch, authMediaUrl, Camera, User, Zone } from '../api/client';
import { EmptyState, ErrorState, LoadingState } from '../components/StatusBox';

export function RestrictedZonesPage({ user }: { user: User }) {
  const [cameras, setCameras] = useState<Camera[]>([]);
  const [selectedCam, setSelectedCam] = useState<number | null>(null);
  const [zones, setZones] = useState<Zone[]>([]);
  const [points, setPoints] = useState<number[][]>([]);
  const [name, setName] = useState('');
  const [zoneType, setZoneType] = useState<'restricted' | 'monitored' | 'entry'>('restricted');
  const [color, setColor] = useState('#ef4444');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const canEdit = user.role === 'admin' || user.role === 'operator';

  const load = async (camId?: number | null) => {
    try {
      const cams = await apiFetch<Camera[]>('/api/cameras');
      setCameras(cams);
      const activeCam = camId ?? selectedCam ?? (cams[0]?.id ?? null);
      setSelectedCam(activeCam);
      if (activeCam !== null) {
        const z = await apiFetch<Zone[]>(`/api/zones?camera_id=${activeCam}`);
        setZones(z);
      } else {
        setZones([]);
      }
      setError('');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed loading zones');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  const handleSvgClick = (e: MouseEvent<SVGSVGElement>) => {
    if (!canEdit) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const y = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    setPoints((prev) => [...prev, [Number(x.toFixed(3)), Number(y.toFixed(3))]]);
  };

  const handleSaveZone = async () => {
    if (selectedCam === null || points.length < 3 || !name.trim()) return;
    try {
      await apiFetch('/api/zones', {
        method: 'POST',
        body: JSON.stringify({
          camera_id: selectedCam,
          name: name.trim(),
          zone_type: zoneType,
          polygon_json: points,
          color,
          enabled: true,
        }),
      });
      setPoints([]);
      setName('');
      await load(selectedCam);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed creating zone');
    }
  };

  const handleDelete = async (zoneId: number) => {
    try {
      await apiFetch(`/api/zones/${zoneId}`, { method: 'DELETE' });
      await load(selectedCam);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed deleting zone');
    }
  };

  const handleAddNightSchedule = async (zoneId: number) => {
    try {
      await apiFetch(`/api/zones/${zoneId}/schedules`, {
        method: 'POST',
        body: JSON.stringify({ name: 'Night Watch (20:00–07:00)', days_of_week: [0, 1, 2, 3, 4, 5, 6], start_time: '20:00', end_time: '07:00', enabled: true }),
      });
      await load(selectedCam);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed adding schedule');
    }
  };

  if (loading) return <LoadingState label="Loading restricted zones..." />;
  if (error) return <ErrorState message={error} onRetry={() => load()} />;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-white">Restricted Zones & Schedules</h2>
          <p className="text-xs text-slate-400">Click directly on the camera canvas to plot polygon vertices (minimum 3 points)</p>
        </div>
        {cameras.length > 0 && (
          <select
            value={selectedCam ?? ''}
            onChange={(e) => {
              const cid = Number(e.target.value);
              setSelectedCam(cid);
              setPoints([]);
              load(cid);
            }}
            className="bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white"
          >
            {cameras.map((c) => (
              <option key={c.id} value={c.id}>{c.name} ({c.status})</option>
            ))}
          </select>
        )}
      </div>

      {cameras.length === 0 ? (
        <EmptyState title="No cameras available" description="Add a camera on Live Surveillance first before drawing restricted zones." />
      ) : (
        <div className="grid lg:grid-cols-3 gap-5">
          <div className="lg:col-span-2 bg-slate-900 border border-slate-800 rounded-xl overflow-hidden">
            <div className="relative aspect-video bg-slate-950">
              {selectedCam !== null && (
                <img
                  src={authMediaUrl(`/api/cameras/${selectedCam}/snapshot?zones=false`)}
                  alt="Zone canvas"
                  className="w-full h-full object-contain opacity-85"
                  onError={(e) => { (e.currentTarget as HTMLImageElement).style.opacity = '0.15'; }}
                />
              )}
              <svg viewBox="0 0 100 100" preserveAspectRatio="none" onClick={handleSvgClick} className="absolute inset-0 w-full h-full cursor-crosshair">
                {zones.map((z) => (
                  <polygon
                    key={z.id}
                    points={z.polygon_json.map((p) => `${p[0] * 100},${p[1] * 100}`).join(' ')}
                    fill={z.color}
                    fillOpacity="0.22"
                    stroke={z.color}
                    strokeWidth="0.6"
                  />
                ))}
                {points.length > 0 && (
                  <polyline
                    points={points.map((p) => `${p[0] * 100},${p[1] * 100}`).join(' ')}
                    fill="none"
                    stroke="#22d3ee"
                    strokeWidth="0.7"
                  />
                )}
                {points.map((p, i) => (
                  <circle key={i} cx={p[0] * 100} cy={p[1] * 100} r="1.2" fill="#22d3ee" />
                ))}
              </svg>
            </div>
            {canEdit && (
              <div className="p-4 border-t border-slate-800 flex flex-wrap items-center gap-2">
                <input
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder="Zone name (e.g. Server Rack)"
                  className="bg-slate-950 border border-slate-700 rounded px-2.5 py-1.5 text-sm text-white flex-1 min-w-[160px]"
                />
                <select value={zoneType} onChange={(e) => setZoneType(e.target.value as 'restricted' | 'monitored' | 'entry')} className="bg-slate-950 border border-slate-700 rounded px-2.5 py-1.5 text-sm text-white">
                  <option value="restricted">Restricted</option>
                  <option value="monitored">Monitored</option>
                  <option value="entry">Entry</option>
                </select>
                <input type="color" value={color} onChange={(e) => setColor(e.target.value)} className="w-9 h-8 rounded bg-transparent cursor-pointer" />
                <button onClick={() => setPoints((p) => p.slice(0, -1))} className="inline-flex items-center gap-1 text-xs bg-slate-800 hover:bg-slate-700 text-slate-200 px-2.5 py-1.5 rounded cursor-pointer">
                  <Undo2 className="w-3.5 h-3.5" /> Undo
                </button>
                <button
                  onClick={handleSaveZone}
                  disabled={points.length < 3 || !name.trim()}
                  className="bg-cyan-600 hover:bg-cyan-500 disabled:opacity-40 text-white text-xs font-semibold px-3 py-1.5 rounded cursor-pointer"
                >
                  Save Zone ({points.length} pts)
                </button>
              </div>
            )}
          </div>

          <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-3">
            <h3 className="text-sm font-semibold text-white">Configured Zones ({zones.length})</h3>
            {zones.length === 0 ? (
              <p className="text-xs text-slate-500">No zones drawn yet for this camera.</p>
            ) : (
              zones.map((z) => (
                <div key={z.id} className="bg-slate-950 border border-slate-800 rounded-lg p-3 space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2 min-w-0">
                      <span className="w-3 h-3 rounded-full shrink-0" style={{ backgroundColor: z.color }} />
                      <span className="text-sm font-medium text-white truncate">{z.name}</span>
                    </div>
                    {canEdit && (
                      <button onClick={() => handleDelete(z.id)} className="text-slate-500 hover:text-red-400 cursor-pointer">
                        <Trash2 className="w-4 h-4" />
                      </button>
                    )}
                  </div>
                  <div className="text-[11px] text-slate-400 uppercase">{z.zone_type} · {z.polygon_json.length} vertices</div>
                  <div className="space-y-1">
                    {z.schedules.length === 0 ? (
                      <div className="text-[11px] text-slate-500">Active 24/7 (no schedule restriction)</div>
                    ) : (
                      z.schedules.map((s) => (
                        <div key={s.id} className="text-[11px] text-cyan-300">{s.name}: {s.start_time}–{s.end_time}</div>
                      ))
                    )}
                    {canEdit && (
                      <button onClick={() => handleAddNightSchedule(z.id)} className="text-[11px] text-cyan-400 hover:underline cursor-pointer">
                        + Add night schedule (20:00–07:00)
                      </button>
                    )}
                  </div>
                </div>
              ))
            )}
          </div>
        </div>
      )}
    </div>
  );
}
