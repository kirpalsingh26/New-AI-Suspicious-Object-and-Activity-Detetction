const TOKEN_KEY = 'sentinelai_token';
const USER_KEY = 'sentinelai_user';

export interface User {
  id: number;
  username: string;
  email?: string | null;
  full_name?: string | null;
  role: 'admin' | 'operator' | 'viewer';
  is_active: boolean;
}

export interface Camera {
  id: number;
  name: string;
  source_type: 'webcam' | 'file' | 'rtsp';
  source_uri: string;
  location: string;
  zone_group: string;
  detector_mode: 'cctv' | 'aerial';
  enabled: boolean;
  status: string;
  fps: number;
  width: number;
  height: number;
  last_seen_at?: string | null;
}

export interface Schedule {
  id: number;
  zone_id: number;
  name: string;
  days_of_week: number[];
  start_time: string;
  end_time: string;
  enabled: boolean;
}

export interface Zone {
  id: number;
  camera_id: number;
  name: string;
  zone_type: 'restricted' | 'monitored' | 'entry';
  polygon_json: number[][];
  color: string;
  enabled: boolean;
  overrides_json?: Record<string, unknown> | null;
  schedules: Schedule[];
}

export interface Evidence {
  id: number;
  alert_id: number;
  event_id: number;
  snapshot_path?: string | null;
  clip_path?: string | null;
  clip_status: string;
  sha256_hash?: string | null;
  sensor_snapshot_json?: Array<Record<string, unknown>> | null;
  metadata_json?: Record<string, unknown> | null;
  created_at: string;
}

export interface Review {
  id: number;
  alert_id: number;
  username: string;
  decision: 'verified' | 'false_alarm' | 'unresolved';
  notes: string;
  created_at: string;
}

export interface EventRecord {
  id: number;
  camera_id: number;
  zone_id?: number | null;
  event_type: string;
  label: string;
  severity: 'low' | 'medium' | 'high' | 'critical';
  confidence: number;
  track_ids_json?: number[] | null;
  explanation_json: Record<string, unknown>;
  summary_text: string;
  is_uncertain: boolean;
  correlation_group_id?: string | null;
  start_time: string;
  created_at: string;
}

export interface AIReview {
  status: 'completed' | 'unavailable';
  verdict: 'confirmed' | 'rejected' | 'uncertain' | 'unavailable';
  display?: string;
  description?: string;
  visible_objects?: string[];
  reason?: string;
  model?: string;
  frames_sent?: number;
  faces_blurred_before_upload?: boolean;
  latency_ms?: number | null;
  disagreement?: boolean;
}

export interface Alert {
  id: number;
  event_id: number;
  camera_id: number;
  severity: 'low' | 'medium' | 'high' | 'critical';
  title: string;
  message: string;
  status: 'open' | 'acknowledged' | 'verified' | 'false_alarm' | 'unresolved';
  ai_verdict?: string | null;
  ai_disagreement?: boolean;
  ai_review_json?: AIReview | null;
  camera_source_type?: 'webcam' | 'rtsp' | 'file' | string | null;
  created_at: string;
  event: EventRecord;
  evidence: Evidence[];
  reviews: Review[];
}

export interface Sensor {
  id: number;
  device_id: string;
  name: string;
  sensor_type: string;
  camera_id?: number | null;
  zone_name: string;
  location: string;
  is_simulated: boolean;
  status: string;
  last_seen_at?: string | null;
}

export interface SensorReading {
  id: number;
  sensor_id: number;
  camera_id?: number | null;
  zone_name: string;
  motion_detected: boolean;
  distance_cm?: number | null;
  is_simulated: boolean;
  timestamp: string;
}

export interface ModelStatus {
  model_key: string;
  provider: string;
  version: string;
  file_path?: string | null;
  status: 'ready' | 'proxy' | 'unavailable' | 'error';
  details: string;
  metrics_json?: Record<string, unknown> | null;
  updated_at?: string | null;
}

export function getToken(): string | null {
  return localStorage.getItem(TOKEN_KEY);
}

export function getStoredUser(): User | null {
  const raw = localStorage.getItem(USER_KEY);
  if (!raw) return null;
  try {
    return JSON.parse(raw) as User;
  } catch {
    return null;
  }
}

export function setAuth(token: string, user: User): void {
  localStorage.setItem(TOKEN_KEY, token);
  localStorage.setItem(USER_KEY, JSON.stringify(user));
}

export function clearAuth(): void {
  localStorage.removeItem(TOKEN_KEY);
  localStorage.removeItem(USER_KEY);
}

export async function apiFetch<T>(path: string, options: RequestInit = {}): Promise<T> {
  const token = getToken();
  const headers = new Headers(options.headers);
  if (token) headers.set('Authorization', `Bearer ${token}`);
  if (!(options.body instanceof FormData) && options.body && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  const res = await fetch(path, { ...options, headers });
  if (res.status === 401) {
    clearAuth();
    window.dispatchEvent(new Event('auth-expired'));
    throw new Error('Session expired. Please sign in again.');
  }
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.detail) msg = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail);
    } catch {
      // ignore parse failure
    }
    throw new Error(msg);
  }
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

export function authMediaUrl(path: string): string {
  const token = getToken() || '';
  const sep = path.includes('?') ? '&' : '?';
  return `${path}${sep}token=${encodeURIComponent(token)}`;
}
