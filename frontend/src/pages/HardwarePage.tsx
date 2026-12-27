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
import { hardwarePinPositions } from './hardwarePinPositions';

const SIGNAL = '#B45309';
const NETWORK = '#2563EB';
const POWER = '#DC2626';
const GROUND = '#4B5563';

function isTestOrSimulatedSensor(sensor: Sensor | undefined, reading?: SensorReading): boolean {
  return Boolean(
    sensor?.is_simulated
    || reading?.is_simulated
    || (sensor?.device_id && /test|^sim/i.test(sensor.device_id)),
  );
}

function formatIST(value?: string | null): string {
  if (!value) return 'Never';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return 'Invalid time';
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

function BlockIcon({ kind }: { kind: 'pir' | 'distance' | 'esp' | 'wifi' | 'buzzer' | 'led' | 'api' | 'database' | 'dashboard' | 'camera' | 'divider' }) {
  if (kind === 'pir') return <g><path d="M-13 10 C-13 0,-7-8,0-8 C7-8,13 0,13 10" fill="none" stroke="currentColor" strokeWidth="2"/><circle cx="0" cy="5" r="3" fill="currentColor"/><path d="M-18-8 C-23-13,-23-18,-18-23 M18-8 C23-13,23-18,18-23" fill="none" stroke="currentColor" strokeWidth="2"/></g>;
  if (kind === 'distance') return <g><rect x="-16" y="-10" width="32" height="20" rx="4" fill="none" stroke="currentColor" strokeWidth="2"/><circle cx="-8" cy="1" r="3" fill="currentColor"/><circle cx="8" cy="1" r="3" fill="currentColor"/><path d="M-12-14 H12" stroke="currentColor" strokeWidth="2"/></g>;
  if (kind === 'esp') return <g><rect x="-20" y="-16" width="40" height="32" rx="4" fill="none" stroke="currentColor" strokeWidth="2"/><rect x="-10" y="-7" width="20" height="14" rx="2" fill="currentColor" opacity=".12"/><path d="M-20-10 H-27 M-20-3 H-27 M-20 4 H-27 M-20 11 H-27 M20-10 H27 M20-3 H27 M20 4 H27 M20 11 H27" stroke="currentColor" strokeWidth="2"/></g>;
  if (kind === 'wifi') return <g><path d="M-18 6 C-7-5,7-5,18 6 M-12 12 C-4 4,4 4,12 12 M-6 18 C-2 14,2 14,6 18" fill="none" stroke="currentColor" strokeWidth="2"/><circle cx="0" cy="23" r="2" fill="currentColor"/></g>;
  if (kind === 'buzzer') return <g><circle r="15" fill="none" stroke="currentColor" strokeWidth="2"/><circle r="5" fill="currentColor"/><path d="M-10-13 L-15-18 M10-13 L15-18" stroke="currentColor" strokeWidth="2"/></g>;
  if (kind === 'led') return <g><circle r="11" fill="none" stroke="currentColor" strokeWidth="2"/><path d="M-4 12 V20 M4 12 V20 M-12-8 L-18-14 M12-8 L18-14" stroke="currentColor" strokeWidth="2"/></g>;
  if (kind === 'api') return <g><ellipse cx="0" cy="-12" rx="16" ry="7" fill="none" stroke="currentColor" strokeWidth="2"/><path d="M-16-12 V12 C-16 20,16 20,16 12 V-12 M-16 0 C-16 8,16 8,16 0" fill="none" stroke="currentColor" strokeWidth="2"/></g>;
  if (kind === 'database') return <g><ellipse cx="0" cy="-14" rx="17" ry="7" fill="none" stroke="currentColor" strokeWidth="2"/><path d="M-17-14 V14 C-17 22,17 22,17 14 V-14 M-17 0 C-17 8,17 8,17 0" fill="none" stroke="currentColor" strokeWidth="2"/></g>;
  if (kind === 'dashboard') return <g><rect x="-18" y="-13" width="36" height="26" rx="3" fill="none" stroke="currentColor" strokeWidth="2"/><path d="M-8 18 H8 M0 13 V18" stroke="currentColor" strokeWidth="2"/></g>;
  if (kind === 'camera') return <g><rect x="-19" y="-10" width="30" height="20" rx="3" fill="none" stroke="currentColor" strokeWidth="2"/><path d="M11-6 L20-12 V12 L11 6" fill="none" stroke="currentColor" strokeWidth="2"/><circle cx="-5" cy="0" r="6" fill="none" stroke="currentColor" strokeWidth="2"/></g>;
  return <g><rect x="-16" y="-12" width="32" height="24" rx="3" fill="none" stroke="currentColor" strokeWidth="2"/><text x="0" y="4" textAnchor="middle" fill="currentColor" fontSize="10" fontWeight="700">1k</text><path d="M-16 0 H-24 M16 0 H24" stroke="currentColor" strokeWidth="2"/></g>;
}

function DiagramBlock({
  x, y, w, h, title, subtitle, kind, active = false, accent,
}: {
  x: number; y: number; w: number; h: number; title: string; subtitle: string;
  kind: Parameters<typeof BlockIcon>[0]['kind']; active?: boolean; accent?: string;
}) {
  return (
    <g className={active ? 'active-block' : ''}>
      <rect x={x} y={y} width={w} height={h} rx={12} fill="#FFFFFF" stroke={active ? (accent || '#3F6B4F') : '#D6D0C4'} strokeWidth={active ? 2.5 : 1.5} />
      <g transform={`translate(${x + 24},${y + 25})`} style={{ color: active ? (accent || '#3F6B4F') : '#6B675E' }}>
        <BlockIcon kind={kind} />
      </g>
      <text x={x + w / 2} y={y + 55} textAnchor="middle" fill="#2B2A27" fontSize="11.5" fontWeight="700">{title}</text>
      <text x={x + w / 2} y={y + 72} textAnchor="middle" fill="#6B675E" fontSize="9.5">{subtitle}</text>
    </g>
  );
}

function RightAngleWire({
  d, color, label, active, labelX, labelY,
}: {
  d: string; color: string; label?: string; active: boolean; labelX?: number; labelY?: number;
}) {
  return (
    <g>
      <path className="diagram-wire" d={d} fill="none" stroke={color} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
      {label && labelX != null && labelY != null && (
        <text x={labelX} y={labelY} fill="#6B675E" fontSize="8.5" fontWeight="600">{label}</text>
      )}
      {active && <circle r="4" fill={color} stroke="#FFFFFF" strokeWidth="1.2"><animateMotion dur="1.1s" repeatCount="1" path={d}/></circle>}
    </g>
  );
}

function HardwareBlockDiagram({
  latestReading, latestSensor, active, demo, reducedMotion, showPower,
}: {
  latestReading: SensorReading | null; latestSensor?: Sensor; active: boolean; demo: boolean;
  reducedMotion: boolean; showPower: boolean;
}) {
  const offline = !latestSensor || latestSensor.status !== 'online';
  const simulated = isTestOrSimulatedSensor(latestSensor, latestReading ?? undefined);
  const dotColor = simulated ? '#B45309' : '#3F6B4F';
  const motionFlow = active && !offline;
  const demoFlow = demo && !reducedMotion;
  const flowActive = motionFlow || demoFlow;

  const motionText = offline
    ? 'Last reading: none'
    : latestReading
      ? `PIR ${latestReading.motion_detected ? 'detected' : 'clear'}`
      : 'Waiting';
  const distanceText = offline
    ? `Last reading${latestReading ? ` · ${formatIST(latestReading.timestamp)}` : ' · never'}`
    : latestReading?.distance_cm != null
      ? `${latestReading.distance_cm.toFixed(1)} cm`
      : 'Distance —';

  return (
    <svg viewBox="0 0 980 520" role="img" aria-label="ESP32 hardware connection block diagram" className="w-full h-auto min-w-[760px]">
      <defs>
        <marker id="signal-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill={SIGNAL}/></marker>
        <marker id="network-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill={NETWORK}/></marker>
      </defs>

      <DiagramBlock x={30} y={75} w={150} h={90} title="PIR sensor" subtitle={motionText} kind="pir" active={flowActive && Boolean(latestReading?.motion_detected)} accent="#B45309"/>
      <DiagramBlock x={30} y={205} w={150} h={90} title="HC-SR04" subtitle={distanceText} kind="distance" active={flowActive && Boolean(latestReading?.distance_cm != null)} accent="#3F6B4F"/>
      <DiagramBlock x={340} y={115} w={190} h={180} title="ESP32 DevKit v1" subtitle={offline ? 'Offline' : simulated ? 'Test / simulated' : 'Real hardware'} kind="esp" active={flowActive} accent={dotColor}/>
      <DiagramBlock x={650} y={75} w={150} h={90} title="Buzzer" subtitle="GPIO32 → +" kind="buzzer" active={flowActive && Boolean(latestReading?.motion_detected && latestReading.distance_cm != null && latestReading.distance_cm < 120)} accent="#B45309"/>
      <DiagramBlock x={650} y={205} w={150} h={90} title="LED" subtitle="GPIO33 → 220Ω" kind="led" active={flowActive && Boolean(latestReading && (latestReading.motion_detected || (latestReading.distance_cm != null && latestReading.distance_cm < 120)))} accent="#3F6B4F"/>
      <DiagramBlock x={210} y={205} w={100} h={70} title="1k / 2k divider" subtitle="5V → 3.3V" kind="divider"/>

      <DiagramBlock x={180} y={390} w={130} h={82} title="Wi-Fi" subtitle="HTTP / MQTT" kind="wifi" active={flowActive} accent={dotColor}/>
      <DiagramBlock x={350} y={390} w={150} h={82} title="FastAPI" subtitle="/api/sensors" kind="api" active={flowActive} accent={dotColor}/>
      <DiagramBlock x={545} y={390} w={130} h={82} title="Database" subtitle="Sensor readings" kind="database"/>
      <DiagramBlock x={715} y={390} w={130} h={82} title="Dashboard" subtitle="IST timestamps" kind="dashboard"/>
      <DiagramBlock x={890} y={390} w={70} h={82} title="Camera" subtitle="→ API" kind="camera"/>

      <RightAngleWire d="M180 120 H250 V150 H340" color={SIGNAL} label="PIR OUT / GPIO27" active={flowActive} labelX={184} labelY={112}/>
      <RightAngleWire d="M180 250 H210" color={SIGNAL} label="ECHO 5V" active={flowActive} labelX={182} labelY={242}/>
      <RightAngleWire d="M310 240 H340" color={SIGNAL} label="GPIO26" active={flowActive} labelX={312} labelY={232}/>
      <RightAngleWire d="M340 215 H310 V250 H180" color={SIGNAL} label="TRIG / GPIO25" active={flowActive} labelX={250} labelY={205}/>
      <RightAngleWire d="M530 150 H590 V120 H650" color={SIGNAL} label="GPIO32" active={flowActive} labelX={542} labelY={142}/>
      <RightAngleWire d="M530 215 H590 V250 H650" color={SIGNAL} label="GPIO33 / 220Ω" active={flowActive} labelX={542} labelY={207}/>

      <RightAngleWire d="M430 295 V345 H245 V390" color={NETWORK} label="Wi-Fi" active={flowActive} labelX={350} labelY={338}/>
      <RightAngleWire d="M310 431 H350" color={NETWORK} label="HTTP / MQTT" active={flowActive} labelX={316} labelY={423}/>
      <RightAngleWire d="M500 431 H545" color={NETWORK} label="ORM" active={flowActive} labelX={506} labelY={423}/>
      <RightAngleWire d="M675 431 H715" color={NETWORK} label="API data" active={flowActive} labelX={678} labelY={423}/>
      <RightAngleWire d="M890 431 H845" color={NETWORK} label="video" active={flowActive} labelX={850} labelY={423}/>

      {showPower && (
        <g>
          <RightAngleWire d="M340 270 H300 V180 H180" color={POWER} label="VIN 5V" active={false} labelX={294} labelY={172}/>
          <RightAngleWire d="M340 290 H290 V330 H180" color={GROUND} label="GND" active={false} labelX={286} labelY={322}/>
        </g>
      )}

      <g transform="translate(30,475)">
        <text x="0" y="0" fill="#6B675E" fontSize="9.5" fontWeight="700">Legend</text>
        <path d="M68 4 H108" stroke={SIGNAL} strokeWidth="3"/><text x="114" y="8" fill="#6B675E" fontSize="9">Signal</text>
        <path d="M168 4 H208" stroke={NETWORK} strokeWidth="3"/><text x="214" y="8" fill="#6B675E" fontSize="9">Network</text>
        {showPower && <>
          <path d="M278 4 H318" stroke={POWER} strokeWidth="3"/><text x="324" y="8" fill="#6B675E" fontSize="9">Power</text>
          <path d="M378 4 H418" stroke={GROUND} strokeWidth="3"/><text x="424" y="8" fill="#6B675E" fontSize="9">Ground</text>
        </>}
      </g>
    </svg>
  );
}

function RealHardwareView({
  active, demo, reducedMotion, latestSensor,
}: {
  active: boolean; demo: boolean; reducedMotion: boolean; latestSensor?: Sensor;
}) {
  const [missing, setMissing] = useState<Record<string, boolean>>({});
  const simulated = isTestOrSimulatedSensor(latestSensor);
  const dotColor = simulated ? '#B45309' : '#3F6B4F';

  const cards: Array<{ key: string; x: number; y: number; w: number }> = [
    { key: 'pir', x: 20, y: 150, w: 180 },
    { key: 'hcsr04', x: 220, y: 150, w: 180 },
    { key: 'esp32', x: 430, y: 100, w: 240 },
    { key: 'buzzer', x: 710, y: 115, w: 130 },
    { key: 'led', x: 850, y: 115, w: 130 },
  ];

  return (
    <svg viewBox="0 0 1000 500" role="img" aria-label="Real hardware photo view" className="w-full h-auto min-w-[760px]">
      {cards.map(({ key, x, y, w }) => {
        const item = hardwarePinPositions[key];
        return (
          <g key={key}>
            <rect x={x} y={y} width={w} height={240} rx={12} fill="#FFFFFF" stroke="#D6D0C4" strokeWidth="1.5"/>
            {missing[key] ? (
              <g>
                <rect x={x + 10} y={y + 10} width={w - 20} height={180} rx={8} fill="#F6F4EE" stroke="#D6D0C4" strokeDasharray="5 5"/>
                <text x={x + w / 2} y={y + 95} textAnchor="middle" fill="#6B675E" fontSize="12" fontWeight="700">{item.label}</text>
                <text x={x + w / 2} y={y + 115} textAnchor="middle" fill="#9A9487" fontSize="10">Photo missing</text>
              </g>
            ) : (
              <image href={item.photo} x={x + 10} y={y + 10} width={w - 20} height={180} preserveAspectRatio="xMidYMid meet"
                onError={() => setMissing((state) => ({ ...state, [key]: true }))}/>
            )}
            <text x={x + w / 2} y={y + 220} textAnchor="middle" fill="#2B2A27" fontSize="11" fontWeight="700">{item.label}</text>
          </g>
        );
      })}
      {Object.entries(hardwarePinPositions).map(([key, item]) => (
        <circle key={`pin-${key}`} cx={item.pinX} cy={item.pinY} r="5" fill={dotColor} stroke="#FFFFFF" strokeWidth="2"/>
      ))}
      <path className="diagram-wire" d="M200 270 H220 M400 270 H430 M670 270 H710 M840 270 H850" fill="none" stroke={SIGNAL} strokeWidth="2"/>
      {active && !demo && !reducedMotion && <circle r="4" fill={dotColor}><animateMotion dur="1.2s" repeatCount="1" path="M200 270 H220 M400 270 H430 M670 270 H710 M840 270 H850"/></circle>}
      {demo && !reducedMotion && <circle r="4" fill="#B45309"><animateMotion dur="1.2s" repeatCount="1" path="M200 270 H220 M400 270 H430 M670 270 H710 M840 270 H850"/></circle>}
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
  const [view, setView] = useState<'diagram' | 'real'>('diagram');
  const [showPower, setShowPower] = useState(false);
  const [animationActive, setAnimationActive] = useState(false);
  const [demoActive, setDemoActive] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(false);
  const previousReadingId = useRef<number | null>(null);
  const canEdit = user.role === 'admin' || user.role === 'operator';

  const load = async () => {
    try {
      const [sensorResult, readingResult, cameraResult] = await Promise.all([
        apiFetch<Sensor[]>('/api/sensors'),
        apiFetch<SensorReading[]>('/api/sensors/readings?limit=40'),
        apiFetch<Camera[]>('/api/cameras'),
      ]);
      setSensors(sensorResult);
      setReadings(readingResult);
      setCameras(cameraResult);
      setError('');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed loading sensors');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
    const interval = window.setInterval(load, 4000);
    return () => window.clearInterval(interval);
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
      const timeout = window.setTimeout(() => setAnimationActive(false), 1800);
      return () => window.clearTimeout(timeout);
    }
  }, [latestReading, latestSensor, reducedMotion]);

  const playDemo = () => {
    if (reducedMotion) {
      setDemoActive(true);
      window.setTimeout(() => setDemoActive(false), 300);
      return;
    }
    setDemoActive(true);
    window.setTimeout(() => setDemoActive(false), 1800);
  };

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

  const online = latestSensor?.status === 'online';
  const simulated = isTestOrSimulatedSensor(latestSensor, latestReading ?? undefined);

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="font-display text-[30px] font-semibold text-ink leading-tight">Hardware</h1>
          <p className="text-[14.5px] text-muted mt-1">ESP32 sensor fusion over authenticated HTTP or MQTT.</p>
        </div>
        {canEdit && (
          <div className="flex flex-wrap items-center gap-2">
            <input aria-label="Sensor zone name" value={simZone} onChange={(e) => setSimZone(e.target.value)} placeholder="Zone name"
              className="bg-card border border-line rounded-lg px-3 py-2 text-[13.5px] text-ink w-32 focus:outline-none focus:border-accent"/>
            <select aria-label="Linked camera" value={simCamId} onChange={(e) => setSimCamId(e.target.value)}
              className="bg-card border border-line rounded-lg px-3 py-2 text-[13.5px] text-ink focus:outline-none focus:border-accent">
              <option value="">Any camera</option>
              {cameras.map((camera) => <option key={camera.id} value={camera.id}>{camera.name}</option>)}
            </select>
            <Button variant="primary" onClick={triggerSimulated} disabled={simulating}>
              <Zap className="w-4 h-4"/>{simulating ? 'Sending…' : 'Trigger simulated PIR'}
            </Button>
          </div>
        )}
      </header>

      <Card padding="sm">
        <CardHeader title="Hardware Block Diagram" subtitle="Firmware topology and live sensor activity"
          action={
            latestSensor ? (
              <Badge tone={online ? (simulated ? 'high' : 'low') : 'neutral'}>
                {online ? (simulated ? 'Test / Simulated' : 'Real hardware') : 'Offline'}
              </Badge>
            ) : <Badge tone="neutral">Waiting for device</Badge>
          }
        />

        <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
          <div className="inline-flex rounded-lg border border-line bg-subtle p-1" role="tablist" aria-label="Hardware view">
            <button type="button" role="tab" aria-selected={view === 'diagram'} onClick={() => setView('diagram')}
              className={`px-3 py-1.5 rounded-md text-[12.5px] font-medium ${view === 'diagram' ? 'bg-card text-ink shadow-sm' : 'text-muted'}`}>
              Block diagram
            </button>
            <button type="button" role="tab" aria-selected={view === 'real'} onClick={() => setView('real')}
              className={`px-3 py-1.5 rounded-md text-[12.5px] font-medium ${view === 'real' ? 'bg-card text-ink shadow-sm' : 'text-muted'}`}>
              Real hardware
            </button>
          </div>
          <div className="flex items-center gap-2">
            {view === 'diagram' && (
              <label className="flex items-center gap-2 text-[12.5px] text-muted">
                <input type="checkbox" checked={showPower} onChange={(event) => setShowPower(event.target.checked)} />
                Show power
              </label>
            )}
            <Badge tone="medium">Demo</Badge>
            <Button variant="secondary" onClick={playDemo}>Play demo flow</Button>
          </div>
        </div>

        {latestSensor?.status === 'offline' && (
          <p className="mb-2 text-[12.5px] text-muted">Offline · No live motion or distance values. {latestReading ? `Last reading: ${formatIST(latestReading.timestamp)}` : 'No previous reading.'}</p>
        )}

        <div className="overflow-x-auto rounded-lg border border-line bg-page/40 p-2">
          {view === 'diagram' ? (
            <HardwareBlockDiagram latestReading={latestReading} latestSensor={latestSensor} active={animationActive} demo={demoActive} reducedMotion={reducedMotion} showPower={showPower}/>
          ) : (
            <RealHardwareView active={animationActive} demo={demoActive} reducedMotion={reducedMotion} latestSensor={latestSensor}/>
          )}
        </div>
      </Card>

      <Card>
        <CardHeader title={`Registered devices (${sensors.length})`} />
        {sensors.length === 0 ? (
          <EmptyState title="No ESP32 devices connected" description="Flash firmware/esp32/sentinel_node.ino with your server IP and X-Device-Key, or use the clearly labeled simulator above."/>
        ) : (
          <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-4">
            {sensors.map((sensor) => (
              <div key={sensor.id} className="bg-subtle/70 border border-line rounded-xl p-4 space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <Radio className={`w-4 h-4 shrink-0 ${sensor.status === 'online' ? 'text-low' : 'text-muted'}`}/>
                    <span className="text-[14px] font-medium text-ink truncate">{sensor.name}</span>
                  </div>
                  <SeverityBadge value={sensor.status}/>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <Badge tone={isTestOrSimulatedSensor(sensor) ? 'high' : 'low'}>{isTestOrSimulatedSensor(sensor) ? 'Test / Simulated' : 'Real hardware'}</Badge>
                  <span className="text-[12.5px] text-muted">Zone: {sensor.zone_name}</span>
                </div>
                <div className="text-[12px] text-muted">ID: {sensor.device_id} · Last seen: {formatIST(sensor.last_seen_at)}</div>
              </div>
            ))}
          </div>
        )}
      </Card>

      <Card>
        <CardHeader title="Recent sensor readings"/>
        {readings.length === 0 ? (
          <p className="text-[13.5px] text-muted">No readings ingested yet.</p>
        ) : (
          <Table>
            <TableHead><tr><TableTh>Time</TableTh><TableTh>Source</TableTh><TableTh>Zone</TableTh><TableTh>PIR motion</TableTh><TableTh>Ultrasonic distance</TableTh></tr></TableHead>
            <TableBody>
              {readings.map((reading) => {
                const sensor = sensors.find((item) => item.id === reading.sensor_id);
                const test = reading.is_simulated || isTestOrSimulatedSensor(sensor, reading);
                return (
                  <TableRow key={reading.id}>
                    <TableTd className="text-[13px] text-muted whitespace-nowrap">{formatIST(reading.timestamp)}</TableTd>
                    <TableTd><Badge tone={test ? 'high' : 'low'}>{test ? 'Test / Simulated' : 'Real hardware'}</Badge></TableTd>
                    <TableTd>{reading.zone_name}</TableTd>
                    <TableTd>{reading.motion_detected ? <Badge tone="high">Detected</Badge> : <span className="text-muted text-[13px]">Clear</span>}</TableTd>
                    <TableTd className="font-mono text-[13px] text-ink">{reading.distance_cm != null ? `${reading.distance_cm.toFixed(1)} cm` : '—'}</TableTd>
                  </TableRow>
                );
              })}
            </TableBody>
          </Table>
        )}
      </Card>
    </div>
  );
}
