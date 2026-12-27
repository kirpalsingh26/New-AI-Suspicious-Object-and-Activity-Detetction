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

const SIGNAL = '#A94F30';
const NETWORK = '#2563EB';
const CHIP_BG = '#1E1D1B';
const CHIP_INNER = '#2A2825';
const CHIP_PIN = '#B8B0A0';

type BlockId =
  | 'pir'
  | 'hcsr04'
  | 'divider'
  | 'esp32'
  | 'buzzer'
  | 'led'
  | 'wifi'
  | 'fastapi'
  | 'camera'
  | 'dashboard'
  | 'database';

interface BlockSpec {
  id: BlockId;
  x: number;
  y: number;
  w: number;
  h: number;
  title: string;
  photo?: string;
}

interface WireSpec {
  id: string;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  kind: 'signal' | 'network';
  label?: string;
  stage: number; // 0..4 sequential flow order
  target: BlockId;
}

const HARDWARE_BLOCKS: Record<BlockId, BlockSpec> = {
  pir: { id: 'pir', x: 40, y: 40, w: 200, h: 110, title: 'PIR Sensor', photo: '/hardware/pir.jpg' },
  hcsr04: { id: 'hcsr04', x: 40, y: 220, w: 200, h: 140, title: 'HC-SR04', photo: '/hardware/hcsr04.jpg' },
  divider: { id: 'divider', x: 300, y: 290, w: 140, h: 70, title: 'Divider' },
  esp32: { id: 'esp32', x: 510, y: 40, w: 220, h: 320, title: 'ESP32 DevKit', photo: '/hardware/esp32.jpg' },
  buzzer: { id: 'buzzer', x: 960, y: 40, w: 200, h: 110, title: 'Buzzer', photo: '/hardware/buzzer.jpg' },
  led: { id: 'led', x: 960, y: 220, w: 200, h: 110, title: 'Status LED', photo: '/hardware/led.jpg' },
  wifi: { id: 'wifi', x: 530, y: 410, w: 180, h: 70, title: 'Wi-Fi' },
  fastapi: { id: 'fastapi', x: 520, y: 520, w: 200, h: 80, title: 'FastAPI' },
  camera: { id: 'camera', x: 240, y: 520, w: 180, h: 80, title: 'Camera' },
  dashboard: { id: 'dashboard', x: 820, y: 520, w: 180, h: 80, title: 'Dashboard' },
  database: { id: 'database', x: 530, y: 640, w: 180, h: 60, title: 'Database' },
};

const HARDWARE_WIRES: WireSpec[] = [
  { id: 'pir-esp', x1: 240, y1: 95, x2: 510, y2: 95, kind: 'signal', label: 'GPIO27', stage: 0, target: 'esp32' },
  { id: 'esp-hc-trig', x1: 510, y1: 250, x2: 240, y2: 250, kind: 'signal', label: 'TRIG GPIO25', stage: 0, target: 'hcsr04' },
  { id: 'hc-div-echo', x1: 240, y1: 325, x2: 300, y2: 325, kind: 'signal', label: 'ECHO 5V', stage: 0, target: 'divider' },
  { id: 'div-esp', x1: 440, y1: 325, x2: 510, y2: 325, kind: 'signal', label: 'GPIO26', stage: 1, target: 'esp32' },
  { id: 'esp-buzzer', x1: 730, y1: 95, x2: 960, y2: 95, kind: 'signal', label: 'GPIO32', stage: 2, target: 'buzzer' },
  { id: 'esp-led', x1: 730, y1: 275, x2: 960, y2: 275, kind: 'signal', label: 'GPIO33 + 220Ω', stage: 2, target: 'led' },
  { id: 'esp-wifi', x1: 620, y1: 360, x2: 620, y2: 410, kind: 'network', stage: 2, target: 'wifi' },
  { id: 'wifi-api', x1: 620, y1: 480, x2: 620, y2: 520, kind: 'network', stage: 3, target: 'fastapi' },
  { id: 'cam-api', x1: 420, y1: 560, x2: 520, y2: 560, kind: 'network', stage: 3, target: 'fastapi' },
  { id: 'api-dash', x1: 720, y1: 560, x2: 820, y2: 560, kind: 'network', stage: 4, target: 'dashboard' },
  { id: 'api-db', x1: 620, y1: 600, x2: 620, y2: 640, kind: 'network', stage: 4, target: 'database' },
];

const ESP_LEFT_PINS = [65, 95, 125, 155, 185, 220, 250, 285, 325];
const ESP_RIGHT_PINS = [65, 95, 125, 160, 200, 240, 275, 310, 335];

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

/** Clean 24x24 line icons strictly bounded inside [0..24, 0..24]. */
function HardwareIcon24({ id, color }: { id: BlockId; color: string }) {
  const props = { fill: 'none', stroke: color, strokeWidth: 1.8, strokeLinecap: 'round' as const, strokeLinejoin: 'round' as const };
  switch (id) {
    case 'pir':
      return (
        <g {...props}>
          <path d="M5 17a7 7 0 0 1 14 0" />
          <line x1="3" y1="17" x2="21" y2="17" />
          <circle cx="12" cy="14" r="1.5" fill={color} stroke="none" />
          <path d="M6.5 7.5a8 8 0 0 1 11 0" />
          <path d="M9 10a4.5 4.5 0 0 1 6 0" />
        </g>
      );
    case 'hcsr04':
      return (
        <g {...props}>
          <rect x="2" y="6" width="20" height="12" rx="2.5" />
          <circle cx="7.5" cy="12" r="3" />
          <circle cx="16.5" cy="12" r="3" />
          <path d="M9 3h6" />
        </g>
      );
    case 'divider':
      return (
        <g {...props}>
          <path d="M2 12h3l1.5-3.5 3 7 3-7 3 7 1.5-3.5H22" />
          <line x1="12" y1="18" x2="12" y2="21" />
          <line x1="9" y1="21" x2="15" y2="21" />
        </g>
      );
    case 'esp32':
      return (
        <g {...props}>
          <rect x="6" y="6" width="12" height="12" rx="2" />
          <rect x="9.5" y="9.5" width="5" height="5" rx="0.8" />
          <path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4" />
        </g>
      );
    case 'buzzer':
      return (
        <g {...props}>
          <circle cx="12" cy="12" r="8" />
          <circle cx="12" cy="12" r="3" />
          <circle cx="12" cy="12" r="1" fill={color} stroke="none" />
        </g>
      );
    case 'led':
      return (
        <g {...props}>
          <path d="M9 15a5 5 0 1 1 6 0v2H9z" />
          <line x1="10" y1="17" x2="10" y2="21" />
          <line x1="14" y1="17" x2="14" y2="21" />
          <path d="M12 2v1.5M4.5 9.5H6M18 9.5h1.5" />
        </g>
      );
    case 'wifi':
      return (
        <g {...props}>
          <path d="M2.5 9.5a14 14 0 0 1 19 0" />
          <path d="M6 13a9 9 0 0 1 12 0" />
          <path d="M9.5 16.5a4 4 0 0 1 5 0" />
          <circle cx="12" cy="19.5" r="1" fill={color} stroke="none" />
        </g>
      );
    case 'fastapi':
      return (
        <g {...props}>
          <polygon points="13 2 5 13 11.5 13 10.5 22 19 10.5 12.5 10.5 13 2" />
        </g>
      );
    case 'camera':
      return (
        <g {...props}>
          <rect x="2" y="6.5" width="14" height="11" rx="2" />
          <polygon points="16 10 22 6.5 22 17.5 16 14 16 10" />
          <circle cx="9" cy="12" r="2.6" />
        </g>
      );
    case 'dashboard':
      return (
        <g {...props}>
          <rect x="3" y="4" width="18" height="13" rx="2" />
          <line x1="8" y1="20" x2="16" y2="20" />
          <line x1="12" y1="17" x2="12" y2="20" />
          <path d="M7 13l3-3 2.5 2 4-4.5" />
        </g>
      );
    case 'database':
      return (
        <g {...props}>
          <ellipse cx="12" cy="6" rx="7.5" ry="3" />
          <path d="M4.5 6v12c0 1.7 3.4 3 7.5 3s7.5-1.3 7.5-3V6" />
          <path d="M4.5 12c0 1.7 3.4 3 7.5 3s7.5-1.3 7.5-3" />
        </g>
      );
  }
}

function HardwareBlockDiagram({
  latestReading,
  latestSensor,
  active,
  demo,
  reducedMotion,
  mode,
}: {
  latestReading: SensorReading | null;
  latestSensor?: Sensor;
  active: boolean;
  demo: boolean;
  reducedMotion: boolean;
  mode: 'diagram' | 'real';
}) {
  const [missingPhotos, setMissingPhotos] = useState<Record<string, boolean>>({});
  const [stage, setStage] = useState<number>(-1);
  const [mounted, setMounted] = useState(false);

  useEffect(() => {
    setMounted(true);
  }, []);

  const offline = !latestSensor || latestSensor.status !== 'online';
  const simulated = isTestOrSimulatedSensor(latestSensor, latestReading ?? undefined);
  const motionNow = Boolean(!offline && latestReading?.motion_detected);
  const distanceVal = !offline && latestReading?.distance_cm != null ? `${latestReading.distance_cm.toFixed(1)} cm` : '—';
  const runningFlow = (demo || (active && !offline)) && !reducedMotion;

  // Step through stages 0 -> 1 -> 2 -> 3 -> 4 (with brief settle beat at 5)
  useEffect(() => {
    if (!runningFlow) {
      setStage(-1);
      return;
    }
    let current = 0;
    setStage(0);
    const id = window.setInterval(() => {
      current = demo ? (current + 1) % 6 : current + 1;
      if (!demo && current > 5) {
        setStage(-1);
        window.clearInterval(id);
        return;
      }
      setStage(current);
    }, 680);
    return () => window.clearInterval(id);
  }, [runningFlow, demo]);

  const realTriggeredBuzzer = Boolean(
    !offline && latestReading?.motion_detected && latestReading.distance_cm != null && latestReading.distance_cm < 120,
  );
  const realTriggeredLed = Boolean(
    !offline && latestReading && (latestReading.motion_detected || (latestReading.distance_cm != null && latestReading.distance_cm < 120)),
  );
  const buzzerTriggered = (demo && stage >= 2 && stage <= 4) || (active && realTriggeredBuzzer);
  const ledTriggered = (demo && stage >= 2 && stage <= 4) || (active && realTriggeredLed);

  const values: Record<BlockId, string> = {
    pir: offline ? 'Offline' : motionNow ? 'Motion detected' : 'Clear',
    hcsr04: offline ? 'Offline' : distanceVal,
    divider: '1k/2k · 3.3V',
    esp32: demo ? 'Demo flow' : offline ? 'Offline' : simulated ? 'Simulated' : 'Online · real',
    buzzer: buzzerTriggered ? 'Triggered' : 'Standby',
    led: ledTriggered ? 'Active' : 'Standby',
    wifi: demo ? 'Demo stream' : offline ? 'Disconnected' : 'HTTP / MQTT',
    fastapi: '/api/sensors',
    camera: 'Live video',
    dashboard: 'Live UI',
    database: 'SQLite',
  };

  const isReceiving = (id: BlockId) => {
    if (stage < 0 || reducedMotion) return false;
    return HARDWARE_WIRES.some((w) => w.target === id && w.stage === stage);
  };

  // Source-only blocks (no incoming wire) animate when sending a signal
  const isSending = (id: BlockId) => {
    if (stage < 0 || reducedMotion) return false;
    if (id === 'pir' && stage === 0) return true;
    if (id === 'camera' && stage === 3) return true;
    return false;
  };

  const showPhotoFor = (spec: BlockSpec) => {
    if (mode !== 'real' || !spec.photo || missingPhotos[spec.id]) return false;
    return true;
  };

  return (
    <svg
      viewBox="0 0 1200 720"
      width="100%"
      role="img"
      aria-label={mode === 'real' ? 'Real hardware connection diagram' : 'Hardware block diagram'}
      className="block w-full h-auto"
    >
      <defs>
        <filter id="hwd-shadow" x="-8%" y="-8%" width="116%" height="124%">
          <feDropShadow dx="0" dy="3" stdDeviation="6" floodColor="#2B2A27" floodOpacity="0.08" />
        </filter>
        <filter id="hwd-dot-glow-signal" x="-120%" y="-120%" width="340%" height="340%">
          <feGaussianBlur stdDeviation="3.5" result="blur" />
          <feMerge>
            <feMergeNode in="blur" />
            <feMergeNode in="SourceGraphic" />
          </feMerge>
        </filter>
        <filter id="hwd-dot-glow-net" x="-120%" y="-120%" width="340%" height="340%">
          <feGaussianBlur stdDeviation="3.5" result="blur" />
          <feMerge>
            <feMergeNode in="blur" />
            <feMergeNode in="SourceGraphic" />
          </feMerge>
        </filter>
        <filter id="hwd-led-glow" x="-80%" y="-80%" width="260%" height="260%">
          <feGaussianBlur stdDeviation="9" result="blur" />
          <feMerge>
            <feMergeNode in="blur" />
            <feMergeNode in="SourceGraphic" />
          </feMerge>
        </filter>
        <pattern id="hwd-dot-grid" width="24" height="24" patternUnits="userSpaceOnUse">
          <circle cx="2" cy="2" r="1.1" fill="#DDD7CA" opacity="0.7" />
        </pattern>
        <marker id="hwd-arrow-signal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">
          <path d="M 0 1 L 9 5 L 0 9 z" fill={SIGNAL} />
        </marker>
        <marker id="hwd-arrow-net" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">
          <path d="M 0 1 L 9 5 L 0 9 z" fill={NETWORK} />
        </marker>
        {(Object.values(HARDWARE_BLOCKS) as BlockSpec[]).map((b) => (
          <clipPath key={`clip-${b.id}`} id={`hwd-clip-${b.id}`}>
            <rect x={b.x + 10} y={b.y + 8} width={b.w - 20} height={Math.max(40, b.h - (b.id === 'esp32' ? 56 : 48))} rx="10" />
          </clipPath>
        ))}
      </defs>

      <style>{`
        .hwd-wire-base {
          transition: stroke-width 220ms ease, opacity 220ms ease;
        }
        .hwd-wire-draw {
          stroke-dasharray: 380;
          stroke-dashoffset: 380;
          animation: hwd-draw 820ms cubic-bezier(0.22, 1, 0.36, 1) forwards;
        }
        @keyframes hwd-draw {
          to { stroke-dashoffset: 0; }
        }
        .hwd-wire-flow {
          stroke-dasharray: 8 10;
          animation: hwd-flow-kf 620ms linear infinite;
        }
        @keyframes hwd-flow-kf {
          from { stroke-dashoffset: 18; }
          to { stroke-dashoffset: 0; }
        }
        .hwd-label-pill {
          transition: fill 200ms ease, stroke 200ms ease, opacity 200ms ease;
        }
        .hwd-pulse {
          animation: hwd-pulse-kf 640ms cubic-bezier(0.22, 1, 0.36, 1);
          transform-box: fill-box;
          transform-origin: center;
        }
        @keyframes hwd-pulse-kf {
          0% { transform: scale(1); }
          32% { transform: scale(1.028); }
          100% { transform: scale(1); }
        }
        .hwd-receive-ripple {
          transform-box: fill-box;
          transform-origin: center;
          animation: hwd-receive-kf 660ms cubic-bezier(0.22, 1, 0.36, 1) forwards;
        }
        @keyframes hwd-receive-kf {
          0% { transform: scale(0.98); opacity: 0.72; }
          100% { transform: scale(1.09); opacity: 0; }
        }
        .hwd-ring {
          transform-box: fill-box;
          transform-origin: center;
          animation: hwd-ring-kf 1350ms cubic-bezier(0.16, 1, 0.3, 1) infinite;
        }
        @keyframes hwd-ring-kf {
          0% { transform: scale(0.96); opacity: 0.65; }
          100% { transform: scale(1.24); opacity: 0; }
        }
        .hwd-led-breathe {
          animation: hwd-led-kf 1050ms ease-in-out infinite;
        }
        @keyframes hwd-led-kf {
          0%, 100% { fill-opacity: 0.14; }
          50% { fill-opacity: 0.34; }
        }
        .hwd-esp-heartbeat {
          animation: hwd-hb-kf 1800ms ease-in-out infinite;
        }
        @keyframes hwd-hb-kf {
          0%, 100% { opacity: 0.4; }
          50% { opacity: 1; }
        }
        .hwd-block {
          cursor: default;
          transition: transform 200ms cubic-bezier(0.22, 1, 0.36, 1);
          transform-box: fill-box;
          transform-origin: center;
        }
        .hwd-block:hover .hwd-card-rect {
          filter: drop-shadow(0 6px 14px rgba(43, 42, 39, 0.11));
        }
        .hwd-card-rect {
          transition: stroke 220ms ease, stroke-width 220ms ease, filter 220ms ease;
        }
        .hwd-icon-badge {
          transition: fill 220ms ease, stroke 220ms ease;
        }
        @media (prefers-reduced-motion: reduce) {
          .hwd-wire-draw { stroke-dasharray: none; stroke-dashoffset: 0; animation: none; }
          .hwd-wire-flow, .hwd-pulse, .hwd-receive-ripple, .hwd-ring, .hwd-led-breathe, .hwd-esp-heartbeat { animation: none; }
          .hwd-block, .hwd-card-rect, .hwd-icon-badge { transition: none; }
        }
      `}</style>

      {/* Subtle architectural dot-grid SVG canvas */}
      <rect x="0" y="0" width="1200" height="720" fill="#FAF9F5" rx="12" />
      <rect x="0" y="0" width="1200" height="720" fill="url(#hwd-dot-grid)" rx="12" />

      {/* Ultra-subtle section zone frames (never overlap wires or blocks) */}
      <g opacity="0.72" pointerEvents="none">
        <rect x="22" y="18" width="434" height="360" rx="18" fill="none" stroke="#DDD7CA" strokeWidth="1" strokeDasharray="5 5" />
        <text x="36" y="33" fill="#8C867A" fontSize="9.5" fontWeight="600" letterSpacing="1" fontFamily="Inter, system-ui, sans-serif">
          INPUT SENSORS
        </text>
        <rect x="942" y="18" width="236" height="332" rx="18" fill="none" stroke="#DDD7CA" strokeWidth="1" strokeDasharray="5 5" />
        <text x="956" y="33" fill="#8C867A" fontSize="9.5" fontWeight="600" letterSpacing="1" fontFamily="Inter, system-ui, sans-serif">
          OUTPUTS
        </text>
        <rect x="220" y="498" width="800" height="214" rx="18" fill="none" stroke="#DDD7CA" strokeWidth="1" strokeDasharray="5 5" />
        <text x="236" y="513" fill="#8C867A" fontSize="9.5" fontWeight="600" letterSpacing="1" fontFamily="Inter, system-ui, sans-serif">
          BACKEND &amp; LIVE UI
        </text>
      </g>

      {/* Straight wires with arrowheads + flowing signal highlight + centered labels */}
      {HARDWARE_WIRES.map((w, idx) => {
        const stroke = w.kind === 'signal' ? SIGNAL : NETWORK;
        const softBg = w.kind === 'signal' ? '#F6ECE8' : '#EBF2FA';
        const markerEnd = w.kind === 'signal' ? 'url(#hwd-arrow-signal)' : 'url(#hwd-arrow-net)';
        const glow = w.kind === 'signal' ? 'url(#hwd-dot-glow-signal)' : 'url(#hwd-dot-glow-net)';
        const mx = (w.x1 + w.x2) / 2;
        const my = (w.y1 + w.y2) / 2;
        const wireActive = stage === w.stage && !reducedMotion;
        const pathD = `M ${w.x1} ${w.y1} L ${w.x2} ${w.y2}`;
        const labelW = w.label ? Math.max(44, w.label.length * 5.9 + 12) : 0;

        return (
          <g key={w.id}>
            <line
              x1={w.x1}
              y1={w.y1}
              x2={w.x2}
              y2={w.y2}
              stroke={stroke}
              strokeWidth={wireActive ? 3.2 : 2.1}
              strokeOpacity={runningFlow && !wireActive ? 0.52 : 1}
              strokeLinecap="round"
              markerEnd={markerEnd}
              className={`hwd-wire-base ${mounted && !reducedMotion ? 'hwd-wire-draw' : ''}`}
              style={!reducedMotion ? { animationDelay: `${idx * 45}ms` } : undefined}
            />
            {wireActive && (
              <line
                x1={w.x1}
                y1={w.y1}
                x2={w.x2}
                y2={w.y2}
                stroke="#FFFFFF"
                strokeWidth="1.6"
                strokeOpacity="0.65"
                strokeLinecap="round"
                className="hwd-wire-flow"
              />
            )}
            {w.label && (
              <g>
                <rect
                  x={mx - labelW / 2}
                  y={my - 23}
                  width={labelW}
                  height={16}
                  rx="8"
                  fill={wireActive ? softBg : '#FAF9F5'}
                  stroke={wireActive ? stroke : 'transparent'}
                  strokeWidth={wireActive ? 1 : 0}
                  className="hwd-label-pill"
                />
                <text
                  x={mx}
                  y={my - 11}
                  textAnchor="middle"
                  fill={stroke}
                  fontSize="9.5"
                  fontWeight={wireActive ? '700' : '600'}
                  fontFamily="Inter, system-ui, sans-serif"
                >
                  {w.label}
                </text>
              </g>
            )}
            {wireActive && (
              <>
                <circle r="3" fill={stroke} opacity="0.32" filter={glow}>
                  <animateMotion
                    dur="0.64s"
                    begin="0.1s"
                    repeatCount="1"
                    fill="freeze"
                    calcMode="spline"
                    keyTimes="0;1"
                    keySplines="0.35 0 0.25 1"
                    path={pathD}
                  />
                </circle>
                <circle r="4.2" fill={stroke} opacity="0.58" filter={glow}>
                  <animateMotion
                    dur="0.64s"
                    begin="0.045s"
                    repeatCount="1"
                    fill="freeze"
                    calcMode="spline"
                    keyTimes="0;1"
                    keySplines="0.35 0 0.25 1"
                    path={pathD}
                  />
                </circle>
                <circle r="5.4" fill={stroke} stroke="#FFFFFF" strokeWidth="1.6" filter={glow}>
                  <animateMotion
                    dur="0.64s"
                    repeatCount="1"
                    fill="freeze"
                    calcMode="spline"
                    keyTimes="0;1"
                    keySplines="0.35 0 0.25 1"
                    path={pathD}
                  />
                </circle>
              </>
            )}
          </g>
        );
      })}

      {/* 11 Blocks at exact required coordinates */}
      {(Object.values(HARDWARE_BLOCKS) as BlockSpec[]).map((b) => {
        const isEsp = b.id === 'esp32';
        const isSignalBlock = b.id === 'pir' || b.id === 'hcsr04' || b.id === 'divider' || b.id === 'buzzer' || b.id === 'led';
        const pulse = isReceiving(b.id) || isSending(b.id);
        const accentColor = isEsp ? '#E6E2D8' : isSignalBlock ? SIGNAL : NETWORK;
        const borderColor = pulse
          ? isSignalBlock
            ? SIGNAL
            : NETWORK
          : b.id === 'buzzer' && buzzerTriggered
            ? SIGNAL
            : b.id === 'led' && ledTriggered
              ? '#D97706'
              : isEsp
                ? '#1E1D1B'
                : '#E6E2D8';
        const hasPhoto = showPhotoFor(b);
        const cx = b.x + b.w / 2;
        const cy = b.y + b.h / 2;
        const compactRow = b.h <= 80 && !hasPhoto;

        return (
          <g key={b.id} className={`hwd-block ${pulse ? 'hwd-pulse' : ''}`}>
            {/* Expanding ripple ring on active receiving OR sending block (incl. PIR & Camera) */}
            {pulse && (
              <rect
                key={`ripple-${b.id}-${stage}`}
                x={b.x - 2}
                y={b.y - 2}
                width={b.w + 4}
                height={b.h + 4}
                rx="18"
                fill="none"
                stroke={isSignalBlock ? SIGNAL : NETWORK}
                strokeWidth="2.2"
                className="hwd-receive-ripple"
              />
            )}

            {/* Extra radar wave for PIR when sending motion signal */}
            {b.id === 'pir' && (isSending('pir') || motionNow) && !reducedMotion && (
              <rect
                key={`pir-wave-${stage}`}
                x={b.x - 6}
                y={b.y - 6}
                width={b.w + 12}
                height={b.h + 12}
                rx="22"
                fill="none"
                stroke={SIGNAL}
                strokeWidth="1.6"
                className="hwd-receive-ripple"
                style={{ animationDelay: '180ms' }}
              />
            )}

            {/* Triggered Buzzer concentric sound rings (3 staggered waves) */}
            {b.id === 'buzzer' && buzzerTriggered && (
              <>
                <rect
                  x={b.x - 4}
                  y={b.y - 4}
                  width={b.w + 8}
                  height={b.h + 8}
                  rx="20"
                  fill="none"
                  stroke={SIGNAL}
                  strokeWidth="2"
                  className={!reducedMotion ? 'hwd-ring' : undefined}
                />
                <rect
                  x={b.x - 8}
                  y={b.y - 8}
                  width={b.w + 16}
                  height={b.h + 16}
                  rx="22"
                  fill="none"
                  stroke={SIGNAL}
                  strokeWidth="1.6"
                  opacity={reducedMotion ? 0.45 : undefined}
                  className={!reducedMotion ? 'hwd-ring' : undefined}
                  style={!reducedMotion ? { animationDelay: '320ms' } : undefined}
                />
                <rect
                  x={b.x - 12}
                  y={b.y - 12}
                  width={b.w + 24}
                  height={b.h + 24}
                  rx="24"
                  fill="none"
                  stroke={SIGNAL}
                  strokeWidth="1.2"
                  opacity={reducedMotion ? 0.25 : undefined}
                  className={!reducedMotion ? 'hwd-ring' : undefined}
                  style={!reducedMotion ? { animationDelay: '640ms' } : undefined}
                />
              </>
            )}

            {/* Triggered LED breathing warm glow halo */}
            {b.id === 'led' && ledTriggered && (
              <rect
                x={b.x - 4}
                y={b.y - 4}
                width={b.w + 8}
                height={b.h + 8}
                rx="20"
                fill="#F59E0B"
                fillOpacity="0.22"
                filter="url(#hwd-led-glow)"
                className={!reducedMotion ? 'hwd-led-breathe' : undefined}
              />
            )}

            {/* Main card surface */}
            <rect
              x={b.x}
              y={b.y}
              width={b.w}
              height={b.h}
              rx="16"
              fill={isEsp ? CHIP_BG : '#FFFFFF'}
              stroke={borderColor}
              strokeWidth={pulse || (b.id === 'buzzer' && buzzerTriggered) || (b.id === 'led' && ledTriggered) ? 2.4 : 1.4}
              filter="url(#hwd-shadow)"
              className="hwd-card-rect"
            />

            {/* Unified active status dot on ALL 11 blocks */}
            {(() => {
              const dotOffset = isEsp ? 22 : compactRow ? 14 : 18;
              const dotFill =
                b.id === 'esp32'
                  ? offline ? '#9CA3AF' : demo ? '#F59E0B' : '#4ADE80'
                  : b.id === 'camera'
                    ? isSending('camera') ? '#B3261E' : NETWORK
                    : b.id === 'pir'
                      ? isSending('pir') || motionNow ? SIGNAL : '#9CA3AF'
                      : b.id === 'buzzer'
                        ? buzzerTriggered ? SIGNAL : '#9CA3AF'
                        : b.id === 'led'
                          ? ledTriggered ? '#F59E0B' : '#9CA3AF'
                          : pulse
                            ? isSignalBlock ? SIGNAL : NETWORK
                            : b.id === 'wifi' && offline
                              ? '#9CA3AF'
                              : '#3F6B4F';
              const dotLive =
                pulse
                || isEsp
                || b.id === 'camera'
                || (b.id === 'pir' && motionNow)
                || (b.id === 'buzzer' && buzzerTriggered)
                || (b.id === 'led' && ledTriggered);
              return (
                <circle
                  cx={b.x + b.w - dotOffset}
                  cy={b.y + dotOffset}
                  r={compactRow ? 3.4 : 3.8}
                  fill={dotFill}
                  className={!reducedMotion && dotLive ? 'hwd-esp-heartbeat' : undefined}
                />
              );
            })()}

            {/* ESP32 dark chip inner frame + side pins */}
            {isEsp && (
              <g>
                <rect
                  x={b.x + 14}
                  y={b.y + 14}
                  width={b.w - 28}
                  height={b.h - 28}
                  rx="10"
                  fill={CHIP_INNER}
                  stroke="#3E3B36"
                  strokeWidth="1"
                />
                {ESP_LEFT_PINS.map((py) => (
                  <g key={`lp-${py}`}>
                    <rect x={b.x - 6} y={py - 3} width="10" height="6" rx="1.5" fill={py === 95 || py === 250 || py === 325 ? SIGNAL : CHIP_PIN} />
                  </g>
                ))}
                {ESP_RIGHT_PINS.map((py) => (
                  <g key={`rp-${py}`}>
                    <rect x={b.x + b.w - 4} y={py - 3} width="10" height="6" rx="1.5" fill={py === 95 || py === 275 ? SIGNAL : CHIP_PIN} />
                  </g>
                ))}
                {/* Bottom USB notch */}
                <rect x={cx - 22} y={b.y + b.h - 10} width="44" height="10" rx="3" fill="#504C45" />
              </g>
            )}

            {/* Content: photo mode (when image exists) OR crisp 24px icon + title + one value line */}
            {hasPhoto ? (
              <g>
                <rect
                  x={b.x + 10}
                  y={b.y + 8}
                  width={b.w - 20}
                  height={Math.max(40, b.h - (isEsp ? 56 : 48))}
                  rx="10"
                  fill={isEsp ? '#2A2825' : '#F6F4EE'}
                />
                <image
                  href={b.photo}
                  x={b.x + 10}
                  y={b.y + 8}
                  width={b.w - 20}
                  height={Math.max(40, b.h - (isEsp ? 56 : 48))}
                  preserveAspectRatio="xMidYMid slice"
                  clipPath={`url(#hwd-clip-${b.id})`}
                  onError={() => setMissingPhotos((prev) => ({ ...prev, [b.id]: true }))}
                />
                <text
                  x={cx}
                  y={b.y + b.h - (isEsp ? 32 : 24)}
                  textAnchor="middle"
                  fill={isEsp ? '#FAF9F5' : '#2B2A27'}
                  fontSize="13"
                  fontWeight="600"
                  fontFamily="Inter, system-ui, sans-serif"
                >
                  {b.title}
                </text>
                <text
                  x={cx}
                  y={b.y + b.h - (isEsp ? 16 : 9)}
                  textAnchor="middle"
                  fill={isEsp ? '#C8C3B8' : '#6B675E'}
                  fontSize="11"
                  fontFamily="Inter, system-ui, sans-serif"
                >
                  {values[b.id]}
                </text>
              </g>
            ) : compactRow ? (
              /* Compact cards (h <= 80): 24px icon + centered title & value side-by-side inside card */
              <g>
                <g transform={`translate(${b.x + 16}, ${cy - 12})`}>
                  <HardwareIcon24 id={b.id} color={accentColor} />
                </g>
                <text
                  x={b.x + 50}
                  y={cy - 3}
                  textAnchor="start"
                  fill="#2B2A27"
                  fontSize="13"
                  fontWeight="600"
                  fontFamily="Inter, system-ui, sans-serif"
                >
                  {b.title}
                </text>
                <text
                  x={b.x + 50}
                  y={cy + 13}
                  textAnchor="start"
                  fill="#6B675E"
                  fontSize="10.5"
                  fontFamily="Inter, system-ui, sans-serif"
                >
                  {values[b.id]}
                </text>
              </g>
            ) : (
              /* Tall cards (h >= 110): soft icon badge halo + title + one value line */
              <g>
                {!isEsp && (
                  <circle
                    cx={cx}
                    cy={cy - 22}
                    r="21"
                    fill={
                      b.id === 'led' && ledTriggered
                        ? '#FEF3C7'
                        : b.id === 'buzzer' && buzzerTriggered
                          ? '#F6ECE8'
                          : isSignalBlock
                            ? pulse ? '#F3DFD8' : '#F8F0ED'
                            : pulse ? '#DCE8F5' : '#EFF4FA'
                    }
                    stroke={
                      b.id === 'led' && ledTriggered
                        ? '#F59E0B'
                        : pulse
                          ? isSignalBlock ? SIGNAL : NETWORK
                          : 'transparent'
                    }
                    strokeWidth={pulse || (b.id === 'led' && ledTriggered) ? 1.2 : 0}
                    className="hwd-icon-badge"
                  />
                )}
                <g transform={`translate(${cx - 12}, ${cy - 34})`}>
                  <HardwareIcon24
                    id={b.id}
                    color={
                      b.id === 'led' && ledTriggered
                        ? '#D97706'
                        : b.id === 'buzzer' && buzzerTriggered
                          ? SIGNAL
                          : accentColor
                    }
                  />
                </g>
                <text
                  x={cx}
                  y={cy + 12}
                  textAnchor="middle"
                  fill={isEsp ? '#FAF9F5' : '#2B2A27'}
                  fontSize={isEsp ? '15.5' : '14'}
                  fontWeight="600"
                  fontFamily="Inter, system-ui, sans-serif"
                >
                  {b.title}
                </text>
                <text
                  x={cx}
                  y={cy + 31}
                  textAnchor="middle"
                  fill={
                    isEsp
                      ? '#C8C3B8'
                      : b.id === 'led' && ledTriggered
                        ? '#B45309'
                        : b.id === 'buzzer' && buzzerTriggered
                          ? SIGNAL
                          : '#6B675E'
                  }
                  fontSize="12"
                  fontFamily="Inter, system-ui, sans-serif"
                >
                  {values[b.id]}
                </text>
              </g>
            )}
          </g>
        );
      })}

      {/* Live 5-step flow progress strip inside canvas bottom-left */}
      <g transform="translate(26, 676)">
        {[
          { num: 0, label: 'Sensors' },
          { num: 1, label: 'ESP32' },
          { num: 2, label: 'Outputs / Wi-Fi' },
          { num: 3, label: 'API & Camera' },
          { num: 4, label: 'Dashboard' },
        ].map((step, i) => {
          const isActive = stage === step.num;
          const isDone = stage > step.num && stage <= 4;
          const x = i * 96;
          return (
            <g key={step.num} transform={`translate(${x}, 0)`}>
              <circle
                cx="9"
                cy="9"
                r="8"
                fill={isActive ? (step.num <= 2 ? SIGNAL : NETWORK) : isDone ? '#E6E2D8' : '#FFFFFF'}
                stroke={isActive ? (step.num <= 2 ? SIGNAL : NETWORK) : '#D6D0C4'}
                strokeWidth="1.2"
              />
              <text
                x="9"
                y="12.5"
                textAnchor="middle"
                fontSize="8.5"
                fontWeight="700"
                fill={isActive ? '#FFFFFF' : '#6B675E'}
                fontFamily="Inter, system-ui, sans-serif"
              >
                {i + 1}
              </text>
              <text
                x="22"
                y="12.5"
                fontSize="9"
                fontWeight={isActive ? '700' : '500'}
                fill={isActive ? '#2B2A27' : '#8C867A'}
                fontFamily="Inter, system-ui, sans-serif"
              >
                {step.label}
              </text>
            </g>
          );
        })}
      </g>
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
    setDemoActive((prev) => !prev);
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
            {demoActive && <Badge tone="high">Demo</Badge>}
            <Button variant="secondary" onClick={playDemo}>
              {demoActive ? 'Stop demo' : 'Play demo flow'}
            </Button>
          </div>
        </div>

        {latestSensor?.status === 'offline' && (
          <p className="mb-2 text-[12.5px] text-muted">Offline · No live motion or distance values. {latestReading ? `Last reading: ${formatIST(latestReading.timestamp)}` : 'No previous reading.'}</p>
        )}

        <div className="overflow-x-auto rounded-lg border border-line bg-page/40 p-2">
          <HardwareBlockDiagram
            latestReading={latestReading}
            latestSensor={latestSensor}
            active={animationActive}
            demo={demoActive}
            reducedMotion={reducedMotion}
            mode={view}
          />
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
