import { MouseEvent, useEffect, useState } from 'react';
import { Trash2, Undo2 } from 'lucide-react';
import { apiFetch, authMediaUrl, Camera, User, Zone } from '../api/client';
import { EmptyState, ErrorState, LoadingState } from '../components/StatusBox';
import { Badge, Button, Card, CardHeader } from '../components/ui';

export function RestrictedZonesPage({ user }: { user: User }) {
  const [cameras, setCameras] = useState<Camera[]>([]);
  const [selectedCam, setSelectedCam] = useState<number | null>(null);
  const [zones, setZones] = useState<Zone[]>([]);
  const [points, setPoints] = useState<number[][]>([]);
  const [name, setName] = useState('');
  const [zoneType, setZoneType] = useState<'restricted' | 'monitored' | 'entry'>('restricted');
  const [color, setColor] = useState('#B3261E');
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
        body: JSON.stringify({
          name: 'Night Watch (20:00–07:00)',
          days_of_week: [0, 1, 2, 3, 4, 5, 6],
          start_time: '20:00',
          end_time: '07:00',
          enabled: true,
        }),
      });
      await load(selectedCam);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed adding schedule');
    }
  };

  if (loading) return <LoadingState label="Loading restricted zones…" />;
  if (error) return <ErrorState message={error} onRetry={() => load()} />;

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="font-display text-[30px] font-semibold text-ink leading-tight">Restricted Zones</h1>
          <p className="text-[14.5px] text-muted mt-1">
            Click directly on the camera canvas to plot polygon vertices (minimum 3 points) and attach schedules.
          </p>
        </div>
        {cameras.length > 0 && (
          <select
            aria-label="Select camera"
            value={selectedCam ?? ''}
            onChange={(e) => {
              const cid = Number(e.target.value);
              setSelectedCam(cid);
              setPoints([]);
              load(cid);
            }}
            className="bg-card border border-line rounded-lg px-3 py-2 text-[13.5px] text-ink focus:outline-none focus:border-accent"
          >
            {cameras.map((c) => (
              <option key={c.id} value={c.id}>{c.name} ({c.status})</option>
            ))}
          </select>
        )}
      </header>

      {cameras.length === 0 ? (
        <Card>
          <EmptyState
            title="No cameras available"
            description="Add a camera on Live Surveillance first before drawing restricted zones."
          />
        </Card>
      ) : (
        <div className="grid lg:grid-cols-3 gap-6 items-start">
          <Card padding="none" className="lg:col-span-2 overflow-hidden">
            <div className="relative aspect-video bg-[#1F1E1C]">
              {selectedCam !== null && (
                <img
                  src={authMediaUrl(`/api/cameras/${selectedCam}/snapshot?zones=false`)}
                  alt="Zone canvas"
                  className="w-full h-full object-contain opacity-90"
                  onError={(e) => {
                    (e.currentTarget as HTMLImageElement).style.opacity = '0.15';
                  }}
                />
              )}
              <svg
                viewBox="0 0 100 100"
                preserveAspectRatio="none"
                onClick={handleSvgClick}
                className="absolute inset-0 w-full h-full cursor-crosshair"
              >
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
                    stroke="#FAF9F5"
                    strokeWidth="0.7"
                  />
                )}
                {points.map((p, i) => (
                  <circle key={i} cx={p[0] * 100} cy={p[1] * 100} r="1.2" fill="#A94F30" stroke="#FAF9F5" strokeWidth="0.3" />
                ))}
              </svg>
            </div>
            {canEdit && (
              <div className="p-4 bg-subtle/50 border-t border-line flex flex-wrap items-center gap-2.5">
                <input
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder="Zone name (e.g. Server rack)"
                  className="bg-card border border-line rounded-lg px-3 py-1.5 text-[13.5px] text-ink flex-1 min-w-[160px] focus:outline-none focus:border-accent"
                />
                <select
                  aria-label="Zone type"
                  value={zoneType}
                  onChange={(e) => setZoneType(e.target.value as 'restricted' | 'monitored' | 'entry')}
                  className="bg-card border border-line rounded-lg px-2.5 py-1.5 text-[13.5px] text-ink focus:outline-none focus:border-accent"
                >
                  <option value="restricted">Restricted</option>
                  <option value="monitored">Monitored</option>
                  <option value="entry">Entry</option>
                </select>
                <input
                  type="color"
                  aria-label="Zone color"
                  value={color}
                  onChange={(e) => setColor(e.target.value)}
                  className="w-9 h-8 rounded-md border border-line bg-card p-0.5 cursor-pointer"
                />
                <Button variant="secondary" size="sm" onClick={() => setPoints((p) => p.slice(0, -1))}>
                  <Undo2 className="w-3.5 h-3.5" />
                  Undo
                </Button>
                <Button
                  variant="primary"
                  size="sm"
                  onClick={handleSaveZone}
                  disabled={points.length < 3 || !name.trim()}
                >
                  Save zone ({points.length} pts)
                </Button>
              </div>
            )}
          </Card>

          <Card>
            <CardHeader title={`Configured zones (${zones.length})`} />
            {zones.length === 0 ? (
              <p className="text-[13.5px] text-muted">No zones drawn yet for this camera.</p>
            ) : (
              <div className="space-y-3">
                {zones.map((z) => (
                  <div key={z.id} className="bg-subtle/70 border border-line rounded-xl p-3.5 space-y-2">
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2 min-w-0">
                        <span className="w-3 h-3 rounded-full shrink-0 border border-ink/10" style={{ backgroundColor: z.color }} />
                        <span className="text-[14px] font-medium text-ink truncate">{z.name}</span>
                      </div>
                      {canEdit && (
                        <button
                          type="button"
                          onClick={() => handleDelete(z.id)}
                          aria-label={`Delete ${z.name}`}
                          className="text-muted hover:text-critical ui-transition cursor-pointer"
                        >
                          <Trash2 className="w-4 h-4" />
                        </button>
                      )}
                    </div>
                    <div className="flex items-center gap-2 text-[12px] text-muted">
                      <Badge tone={z.zone_type === 'restricted' ? 'critical' : 'neutral'}>{z.zone_type}</Badge>
                      <span>{z.polygon_json.length} vertices</span>
                    </div>
                    <div className="space-y-1 pt-0.5">
                      {z.schedules.length === 0 ? (
                        <div className="text-[12.5px] text-muted">Active 24/7 (no schedule limit)</div>
                      ) : (
                        z.schedules.map((s) => (
                          <div key={s.id} className="text-[12.5px] text-accent font-medium">
                            {s.name}: {s.start_time}–{s.end_time}
                          </div>
                        ))
                      )}
                      {canEdit && (
                        <button
                          type="button"
                          onClick={() => handleAddNightSchedule(z.id)}
                          className="text-[12.5px] text-accent hover:underline font-medium cursor-pointer"
                        >
                          + Add night schedule (20:00–07:00)
                        </button>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </Card>
        </div>
      )}
    </div>
  );
}
