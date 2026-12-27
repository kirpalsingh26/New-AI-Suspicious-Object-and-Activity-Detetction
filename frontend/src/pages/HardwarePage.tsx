import { useEffect, useState } from 'react';
import { Radio, Zap } from 'lucide-react';
import { apiFetch, Camera, Sensor, SensorReading, User } from '../api/client';
import { SeverityBadge } from '../components/SeverityBadge';
import { EmptyState, ErrorState, LoadingState } from '../components/StatusBox';

export function HardwarePage({ user }: { user: User }) {
  const [sensors, setSensors] = useState<Sensor[]>([]);
  const [readings, setReadings] = useState<SensorReading[]>([]);
  const [cameras, setCameras] = useState<Camera[]>([]);
  const [simZone, setSimZone] = useState('default');
  const [simCamId, setSimCamId] = useState<string>('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [simulating, setSimulating] = useState(false);

  const canEdit = user.role === 'admin' || user.role === 'operator';

  const load = async () => {
    try {
      const [s, r, c] = await Promise.all([
        apiFetch<Sensor[]>('/api/sensors'),
        apiFetch<SensorReading[]>('/api/sensors/readings?limit=40'),
        apiFetch<Camera[]>('/api/cameras'),
      ]);
      setSensors(s);
      setReadings(r);
      setCameras(c);
      setError('');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed loading sensors');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
    const id = window.setInterval(load, 4000);
    return () => window.clearInterval(id);
  }, []);

  const triggerSimulated = async () => {
    setSimulating(true);
    try {
      const params = new URLSearchParams({
        device_id: 'sim-esp32-01',
        zone_name: simZone || 'default',
        motion_detected: 'true',
      });
      if (simCamId) params.set('camera_id', simCamId);
      await apiFetch(`/api/sensors/simulate?${params.toString()}`, { method: 'POST' });
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Simulator error');
    } finally {
      setSimulating(false);
    }
  };

  if (loading) return <LoadingState label="Loading ESP32 sensors..." />;
  if (error) return <ErrorState message={error} onRetry={load} />;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-white">Hardware & Sensor Fusion</h2>
          <p className="text-xs text-slate-400">ESP32 PIR + ultrasonic readings over authenticated HTTP (<code className="text-slate-300">X-Device-Key</code>) or MQTT</p>
        </div>
        {canEdit && (
          <div className="flex flex-wrap items-center gap-2">
            <input
              value={simZone}
              onChange={(e) => setSimZone(e.target.value)}
              placeholder="Zone name"
              className="bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5 text-xs text-white w-28"
            />
            <select
              value={simCamId}
              onChange={(e) => setSimCamId(e.target.value)}
              className="bg-slate-900 border border-slate-700 rounded px-2.5 py-1.5 text-xs text-white"
            >
              <option value="">Any camera</option>
              {cameras.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
            </select>
            <button
              onClick={triggerSimulated}
              disabled={simulating}
              className="inline-flex items-center gap-1.5 bg-purple-600 hover:bg-purple-500 disabled:opacity-50 text-white text-xs font-semibold px-3 py-1.5 rounded-lg cursor-pointer"
            >
              <Zap className="w-3.5 h-3.5" />
              {simulating ? 'Sending...' : 'Trigger Simulated PIR Event'}
            </button>
          </div>
        )}
      </div>

      <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
        <h3 className="text-sm font-semibold text-white mb-3">Registered Devices ({sensors.length})</h3>
        {sensors.length === 0 ? (
          <EmptyState
            title="No ESP32 devices connected"
            description="Flash firmware/esp32/sentinel_node.ino with your server IP and X-Device-Key, or use the clearly labeled simulator above."
          />
        ) : (
          <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-3">
            {sensors.map((s) => (
              <div key={s.id} className="bg-slate-950 border border-slate-800 rounded-lg p-3.5 space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <Radio className={`w-4 h-4 ${s.status === 'online' ? 'text-emerald-400' : 'text-slate-500'}`} />
                    <span className="text-sm font-medium text-white">{s.name}</span>
                  </div>
                  <SeverityBadge value={s.status} />
                </div>
                <div className="flex items-center gap-2 text-[11px]">
                  <span className={`px-1.5 py-0.5 rounded font-semibold ${s.is_simulated ? 'bg-purple-500/20 text-purple-300 border border-purple-500/40' : 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'}`}>
                    {s.is_simulated ? 'SIMULATED' : 'REAL HARDWARE'}
                  </span>
                  <span className="text-slate-400">Zone: {s.zone_name}</span>
                </div>
                <div className="text-[11px] text-slate-500">ID: {s.device_id} · Last seen: {s.last_seen_at ? new Date(s.last_seen_at).toLocaleTimeString() : 'never'}</div>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
        <h3 className="text-sm font-semibold text-white mb-3">Recent Sensor Readings</h3>
        {readings.length === 0 ? (
          <p className="text-xs text-slate-500">No readings ingested yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="text-left text-slate-400 border-b border-slate-800">
                  <th className="py-2 pr-3">Time</th>
                  <th className="py-2 pr-3">Source</th>
                  <th className="py-2 pr-3">Zone</th>
                  <th className="py-2 pr-3">PIR Motion</th>
                  <th className="py-2">Ultrasonic Distance</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {readings.map((r) => (
                  <tr key={r.id}>
                    <td className="py-2 pr-3 text-slate-400">{new Date(r.timestamp).toLocaleString()}</td>
                    <td className="py-2 pr-3">
                      <span className={`px-1.5 py-0.5 rounded font-semibold ${r.is_simulated ? 'bg-purple-500/20 text-purple-300' : 'bg-emerald-500/20 text-emerald-300'}`}>
                        {r.is_simulated ? 'SIMULATED' : 'REAL'}
                      </span>
                    </td>
                    <td className="py-2 pr-3 text-slate-200">{r.zone_name}</td>
                    <td className="py-2 pr-3">{r.motion_detected ? <span className="text-amber-300 font-semibold">DETECTED</span> : <span className="text-slate-500">clear</span>}</td>
                    <td className="py-2 text-slate-300">{r.distance_cm != null ? `${r.distance_cm.toFixed(1)} cm` : '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
