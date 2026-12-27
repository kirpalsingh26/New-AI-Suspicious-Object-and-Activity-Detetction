import { useEffect, useMemo, useRef, useState } from 'react';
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

function isTestOrSimulatedSensor(sensor: Sensor | undefined, reading?: SensorReading): boolean {
  return Boolean(
    sensor?.is_simulated
    || reading?.is_simulated
    || (sensor?.device_id && /test|^sim/i.test(sensor.device_id)),
  );
}

function formatIST(value?: string | null): string {
  if (!value) return 'never';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return 'invalid time';
  return `${new Intl.DateTimeFormat('en-IN', {
    timeZone: 'Asia/Kolkata',
    day: '2-digit',
    month: 'short',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: false,
  }).format(date)} IST`;
}

function HardwareBlock({
  x,
  y,
  w,
  h,
  title,
  lines,
  accent,
}: {
  x: number;
  y: number;
  w: number;
  h: number;
  title: string;
  lines: string[];
  accent?: string;
}) {
  return (
    <g>
      <rect x={x} y={y} width={w} height={h} rx={10} fill="#FFFFFF" stroke={accent || '#D6D0C4'} strokeWidth={1.5} />
      <text x={x + w / 2} y={y + 20} textAnchor="middle" fill="#2B2A27" fontSize={12} fontWeight={700}>
        {title}
      </text>
      {lines.map((line, index) => (
        <text
          key={`${title}-${line}`}
          x={x + w / 2}
          y={y + 38 + index * 13}
          textAnchor="middle"
          fill="#6B675E"
          fontSize={9.5}
        >
          {line}
        </text>
      ))}
    </g>
  );
}

function MovingDot({
  active,
  color,
  path,
  delay,
}: {
  active: boolean;
  color: string;
  path: string;
  delay: number;
}) {
  if (!active) return null;
  return (
    <circle r={4} fill={color} stroke="#FFFFFF" strokeWidth={1.2}>
      <animateMotion dur="1.2s" begin={`${delay}s`} repeatCount="1" path={path} />
    </circle>
  );
}

function HardwareBlockDiagram({
  sensors,
  latestReading,
  latestSensor,
  animationActive,
}: {
  sensors: Sensor[];
  latestReading: SensorReading | null;
  latestSensor?: Sensor;
  animationActive: boolean;
}) {
  const testOrSimulated = latestSensor ? isTestOrSimulatedSensor(latestSensor, latestReading ?? undefined) : false;
  const offline = latestSensor?.status !== 'online';
  const activityColor = offline ? '#9CA3AF' : testOrSimulated ? '#B45309' : '#3F6B4F';
  const closeObject = Boolean(
    latestReading
    && latestReading.distance_cm != null
    && latestReading.distance_cm < 120
  );
  const buzzerTriggered = Boolean(
    latestReading
    && latestReading.motion_detected
    && closeObject
    && !offline,
  );
  const ledTriggered = Boolean(
    latestReading
    && (latestReading.motion_detected || closeObject)
    && !offline,
  );
  const alertDotColor = testOrSimulated ? '#B45309' : '#3F6B4F';
  const motionValue = latestReading ? (latestReading.motion_detected ? 'Motion: DETECTED' : 'Motion: CLEAR') : 'Motion: —';
  const distanceValue = latestReading?.distance_cm != null
    ? `Distance: ${latestReading.distance_cm.toFixed(1)} cm`
    : 'Distance: —';
  const transportValue = latestReading ? (latestReading.is_simulated ? 'HTTP/MQTT: simulated' : 'HTTP/MQTT: real') : 'HTTP/MQTT: waiting';
  const espStatus = latestSensor ? (offline ? 'Offline' : testOrSimulated ? 'Test/Simulated' : 'Real hardware') : 'No device';
  const dbStatus = latestReading ? `${sensors.length} device(s) registered` : 'No readings yet';

  return (
    <svg
      viewBox="0 0 760 440"
      role="img"
      aria-label="ESP32 sensor hardware block diagram"
      className="w-full h-auto"
      style={{ minWidth: 620 }}
    >
      <defs>
        <marker id="arrow-neutral" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="#A8A28F" />
        </marker>
      </defs>

      <HardwareBlock x={20} y={55} w={150} h={82} title="PIR sensor" lines={[motionValue, 'OUT → GPIO 27', 'VCC 5V · GND']} accent={latestReading?.motion_detected ? '#B45309' : '#D6D0C4'} />
      <HardwareBlock x={20} y={155} w={150} h={82} title="HC-SR04 ultrasonic" lines={[distanceValue, 'TRIG ← GPIO 25', 'ECHO → GPIO 26', 'VCC 5V · GND']} accent={latestReading?.distance_cm != null ? '#3F6B4F' : '#D6D0C4'} />
      <HardwareBlock x={230} y={85} w={180} h={152} title="ESP32 DevKit v1" lines={[espStatus, 'PIR IN: GPIO 27', 'TRIG: GPIO 25', 'ECHO IN: GPIO 26', 'Buzzer: GPIO 32', 'LED: GPIO 33']} accent={offline ? '#D6D0C4' : activityColor} />
      <HardwareBlock x={475} y={55} w={140} h={82} title="Buzzer" lines={['GPIO 32 OUT → +', 'Active on PIR + close', 'GND']} accent={buzzerTriggered ? '#B45309' : '#D6D0C4'} />
      <HardwareBlock x={475} y={155} w={140} h={82} title="LED" lines={['GPIO 33 OUT → 220Ω', 'LED (+) · GND', ledTriggered ? 'Triggered' : 'Standby']} accent={ledTriggered ? '#3F6B4F' : '#D6D0C4'} />
      <HardwareBlock x={230} y={280} w={180} h={72} title="Wi-Fi" lines={[transportValue, 'HTTP or MQTT']} accent="#D6D0C4" />
      <HardwareBlock x={475} y={280} w={140} h={72} title="FastAPI backend" lines={['Authenticated ingest', '/api/sensors', 'sensor + alert logic']} accent="#D6D0C4" />
      <HardwareBlock x={650} y={280} w={90} h={72} title="Database" lines={[dbStatus, 'Sensor readings']} accent="#D6D0C4" />
      <HardwareBlock x={475} y={375} w={140} h={55} title="Camera" lines={['Video → backend']} accent="#D6D0C4" />
      <HardwareBlock x={650} y={375} w={90} h={55} title="Dashboard" lines={['IST values']} accent="#D6D0C4" />

      <g fill="none" stroke="#A8A28F" strokeWidth={2} markerEnd="url(#arrow-neutral)">
        <path d="M170 96 H230" />
        <path d="M380 125 H475" />
        <path d="M380 175 H475" />
        <path d="M230 210 H170" />
        <path d="M170 238 H230" />
        <path d="M410 316 H475" />
        <path d="M615 316 H650" />
        <path d="M615 402 H650" />
        <path d="M545 375 V352" />
      </g>
      <g fill="none" stroke="#A8A28F" strokeWidth={2} markerEnd="url(#arrow-neutral)">
        <path d="M380 330 C420 330 435 330 475 316" />
        <path d="M545 280 V237" />
      </g>

      <text x={174} y={84} fill="#6B675E" fontSize={8.5}>PIR OUT</text>
      <text x={174} y={108} fill="#6B675E" fontSize={8.5}>GPIO 27 IN</text>
      <text x={382} y={116} fill="#6B675E" fontSize={8.5}>GPIO 32</text>
      <text x={382} y={166} fill="#6B675E" fontSize={8.5}>GPIO 33 + 220Ω</text>
      <text x={174} y={187} fill="#6B675E" fontSize={8.5}>TRIG: GPIO 25 →</text>
      <text x={174} y={220} fill="#6B675E" fontSize={8.5}>ECHO 5V → 1kΩ / 2kΩ → GPIO 26</text>

      <g fill="none" stroke="#A8A28F" strokeWidth={1.5} strokeDasharray="4 4">
        <path d="M230 205 C205 205 195 205 170 205" />
        <path d="M230 225 C205 225 195 225 170 225" />
        <path d="M230 190 C205 190 195 140 170 140" />
      </g>

      <MovingDot active={animationActive && !offline} color={activityColor} delay={0} path="M170 96 H230" />
      <MovingDot active={animationActive && !offline} color={activityColor} delay={0.12} path="M170 238 H230" />
      <MovingDot active={animationActive && !offline} color={activityColor} delay={0.24} path="M410 316 H475" />
      <MovingDot active={animationActive && buzzerTriggered} color={alertDotColor} delay={0.32} path="M380 125 H475" />
      <MovingDot active={animationActive && ledTriggered} color={ledTriggered ? '#3F6B4F' : alertDotColor} delay={0.44} path="M380 175 H475" />

      <text x={230} y={258} fill="#6B675E" fontSize={9}>
        HC-SR04 ECHO 5V divider: 1kΩ series + 2kΩ to GND → ~3.3V on GPIO 26
      </text>
      <text x={230} y={272} fill="#6B675E" fontSize={9}>
        ESP32 VIN 5V and GND power the sensors, buzzer and LED
      </text>
    </svg>
  );
}

export function HardwarePage({ user }: { user: User }) {
  const [sensors, setSensors] = useState<Sensor[]>([]);
  const [readings, setReadings] = useState<SensorReading[]>([]);
  const [cameras, setCameras] = useState<Camera[]>([]);
  const [simZone, setSimZone] = useState('default');
  const [simCamId, setSimCamId] = useState<string>('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [simulating, setSimulating] = useState(false);
  const [animationActive, setAnimationActive] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(false);
  const previousReadingId = useRef<number | null>(null);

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

  useEffect(() => {
    const media = window.matchMedia('(prefers-reduced-motion: reduce)');
    const update = () => setReducedMotion(media.matches);
    update();
    media.addEventListener('change', update);
    return () => media.removeEventListener('change', update);
  }, []);

  const latestReading = readings[0] ?? null;
  const latestSensor = useMemo(
    () => latestReading ? sensors.find((sensor) => sensor.id === latestReading.sensor_id) : undefined,
    [latestReading, sensors],
  );

  useEffect(() => {
    if (!latestReading) return;
    if (previousReadingId.current === null) {
      previousReadingId.current = latestReading.id;
      return;
    }
    if (previousReadingId.current === latestReading.id) return;
    previousReadingId.current = latestReading.id;

    if (!reducedMotion && latestSensor?.status === 'online') {
      setAnimationActive(true);
      const timeout = window.setTimeout(() => setAnimationActive(false), 1600);
      return () => window.clearTimeout(timeout);
    }
  }, [latestReading, latestSensor, reducedMotion]);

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

      <Card padding="sm">
        <CardHeader
          title="Hardware Block Diagram"
          subtitle="Actual firmware pins, power connections and live sensor activity"
          action={
            latestSensor ? (
              <Badge tone={latestSensor.status === 'offline' ? 'neutral' : isTestOrSimulatedSensor(latestSensor, latestReading ?? undefined) ? 'high' : 'low'}>
                {latestSensor.status === 'offline'
                  ? 'Offline'
                  : isTestOrSimulatedSensor(latestSensor, latestReading ?? undefined)
                    ? 'Test/Simulated'
                    : 'Real hardware'}
              </Badge>
            ) : <Badge tone="neutral">Waiting for device</Badge>
          }
        />
        <div className="overflow-x-auto">
          <HardwareBlockDiagram
            sensors={sensors}
            latestReading={latestReading}
            latestSensor={latestSensor}
            animationActive={animationActive}
          />
        </div>
      </Card>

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
                  <Badge tone={isTestOrSimulatedSensor(s) ? 'high' : 'low'}>
                    {isTestOrSimulatedSensor(s) ? 'Test/Simulated' : 'Real hardware'}
                  </Badge>
                  <span className="text-[12.5px] text-muted">Zone: {s.zone_name}</span>
                </div>
                <div className="text-[12px] text-muted">
                  ID: {s.device_id} · Last seen: {formatIST(s.last_seen_at)}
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
                    {formatIST(r.timestamp)}
                  </TableTd>
                  <TableTd>
                    <Badge tone={
                      r.is_simulated
                      || isTestOrSimulatedSensor(sensors.find((sensor) => sensor.id === r.sensor_id), r)
                        ? 'high'
                        : 'low'
                    }>
                      {r.is_simulated
                        || isTestOrSimulatedSensor(sensors.find((sensor) => sensor.id === r.sensor_id), r)
                        ? 'Test/Simulated'
                        : 'Real hardware'}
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
