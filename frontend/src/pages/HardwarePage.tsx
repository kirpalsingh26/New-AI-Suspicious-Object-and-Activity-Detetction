import { useEffect, useState } from 'react';
import { Radio, Zap } from 'lucide-react';
import { apiFetch, Camera, Sensor, SensorReading, User } from '../api/client';
import { SeverityBadge } from '../components/SeverityBadge';
import { EmptyState, ErrorState, LoadingState } from '../components/StatusBox';
import {
  Badge,
  Button,
  Card,
  CardHeader,
  Table,
  TableBody,
  TableHead,
  TableRow,
  TableTd,
  TableTh,
} from '../components/ui';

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

  if (loading) return <LoadingState label="Loading ESP32 sensors…" />;
  if (error) return <ErrorState message={error} onRetry={load} />;

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="font-display text-[30px] font-semibold text-ink leading-tight">Hardware</h1>
          <p className="text-[14.5px] text-muted mt-1">
            ESP32 PIR and ultrasonic sensor fusion over authenticated HTTP (<code className="text-ink bg-subtle px-1 rounded">X-Device-Key</code>) or MQTT.
          </p>
        </div>
        {canEdit && (
          <div className="flex flex-wrap items-center gap-2">
            <input
              aria-label="Sensor zone name"
              value={simZone}
              onChange={(e) => setSimZone(e.target.value)}
              placeholder="Zone name"
              className="bg-card border border-line rounded-lg px-3 py-2 text-[13.5px] text-ink w-32 focus:outline-none focus:border-accent"
            />
            <select
              aria-label="Linked camera"
              value={simCamId}
              onChange={(e) => setSimCamId(e.target.value)}
              className="bg-card border border-line rounded-lg px-3 py-2 text-[13.5px] text-ink focus:outline-none focus:border-accent"
            >
              <option value="">Any camera</option>
              {cameras.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
            </select>
            <Button variant="primary" onClick={triggerSimulated} disabled={simulating}>
              <Zap className="w-4 h-4" />
              {simulating ? 'Sending…' : 'Trigger simulated PIR'}
            </Button>
          </div>
        )}
      </header>

      <Card>
        <CardHeader title={`Registered devices (${sensors.length})`} />
        {sensors.length === 0 ? (
          <EmptyState
            title="No ESP32 devices connected"
            description="Flash firmware/esp32/sentinel_node.ino with your server IP and X-Device-Key, or use the clearly labeled simulator above."
          />
        ) : (
          <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-4">
            {sensors.map((s) => (
              <div key={s.id} className="bg-subtle/70 border border-line rounded-xl p-4 space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <Radio className={`w-4 h-4 shrink-0 ${s.status === 'online' ? 'text-low' : 'text-muted'}`} />
                    <span className="text-[14px] font-medium text-ink truncate">{s.name}</span>
                  </div>
                  <SeverityBadge value={s.status} />
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <Badge tone={s.is_simulated ? 'high' : 'low'}>
                    {s.is_simulated ? 'Simulated' : 'Real hardware'}
                  </Badge>
                  <span className="text-[12.5px] text-muted">Zone: {s.zone_name}</span>
                </div>
                <div className="text-[12px] text-muted">
                  ID: {s.device_id} · Last seen: {s.last_seen_at ? new Date(s.last_seen_at).toLocaleTimeString() : 'never'}
                </div>
              </div>
            ))}
          </div>
        )}
      </Card>

      <Card>
        <CardHeader title="Recent sensor readings" />
        {readings.length === 0 ? (
          <p className="text-[13.5px] text-muted">No readings ingested yet.</p>
        ) : (
          <Table>
            <TableHead>
              <tr>
                <TableTh>Time</TableTh>
                <TableTh>Source</TableTh>
                <TableTh>Zone</TableTh>
                <TableTh>PIR motion</TableTh>
                <TableTh>Ultrasonic distance</TableTh>
              </tr>
            </TableHead>
            <TableBody>
              {readings.map((r) => (
                <TableRow key={r.id}>
                  <TableTd className="text-[13px] text-muted whitespace-nowrap">
                    {new Date(r.timestamp).toLocaleString()}
                  </TableTd>
                  <TableTd>
                    <Badge tone={r.is_simulated ? 'high' : 'low'}>
                      {r.is_simulated ? 'Simulated' : 'Real hardware'}
                    </Badge>
                  </TableTd>
                  <TableTd>{r.zone_name}</TableTd>
                  <TableTd>
                    {r.motion_detected ? (
                      <Badge tone="high">Detected</Badge>
                    ) : (
                      <span className="text-muted text-[13px]">Clear</span>
                    )}
                  </TableTd>
                  <TableTd className="font-mono text-[13px] text-ink">
                    {r.distance_cm != null ? `${r.distance_cm.toFixed(1)} cm` : '—'}
                  </TableTd>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </Card>
    </div>
  );
}
