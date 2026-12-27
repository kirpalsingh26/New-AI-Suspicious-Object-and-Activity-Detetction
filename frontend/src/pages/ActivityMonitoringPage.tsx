import { useEffect, useState } from 'react';
import { apiFetch } from '../api/client';
import { SeverityBadge } from '../components/SeverityBadge';
import { EmptyState, ErrorState, LoadingState } from '../components/StatusBox';
import {
  Badge,
  Card,
  CardHeader,
  Table,
  TableBody,
  TableHead,
  TableRow,
  TableTd,
  TableTh,
} from '../components/ui';

interface ActivityTrack {
  track_id: number;
  class_name: string;
  speed_hps: number;
  activity: string;
  has_pose: boolean;
  torso_angle_deg: number | null;
  hands_count: number;
  hands_raised: boolean;
  nearby_objects: string[];
  face_status: string;
  head_direction: string;
  face_covered: boolean;
}

interface CamActivity {
  camera_id: number;
  camera_name: string;
  status: string;
  crowd_count: number;
  mean_speed: number;
  tracks: ActivityTrack[];
}

export function ActivityMonitoringPage() {
  const [data, setData] = useState<CamActivity[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const load = async () => {
    try {
      const res = await apiFetch<{ cameras: CamActivity[] }>('/api/activities/live');
      setData(res.cameras);
      setError('');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed loading activities');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
    const id = window.setInterval(load, 1000);
    return () => window.clearInterval(id);
  }, []);

  if (loading) return <LoadingState label="Loading live activities…" />;
  if (error) return <ErrorState message={error} onRetry={load} />;

  return (
    <div className="space-y-6">
      <header>
        <h1 className="font-display text-[30px] font-semibold text-ink leading-tight">Activity Monitoring</h1>
        <p className="text-[14.5px] text-muted mt-1">
          Live tracked pose, hands, nearby objects, and privacy-safe face visibility (no identity or emotion inference).
        </p>
      </header>

      {data.length === 0 ? (
        <Card>
          <EmptyState
            title="No active camera pipelines"
            description="Start a camera or upload a video in Live Surveillance to monitor tracked activities."
          />
        </Card>
      ) : (
        <div className="space-y-5">
          {data.map((cam) => (
            <Card key={cam.camera_id}>
              <CardHeader
                title={cam.camera_name}
                subtitle={`Crowd count: ${cam.crowd_count} · Mean speed: ${cam.mean_speed.toFixed(2)} heights/s`}
                action={<SeverityBadge value={cam.status} />}
              />
              {cam.tracks.length === 0 ? (
                <p className="text-[13.5px] text-muted py-2">No tracked objects currently visible on this camera.</p>
              ) : (
                <Table>
                  <TableHead>
                    <tr>
                      <TableTh>Track ID</TableTh>
                      <TableTh>Class</TableTh>
                      <TableTh>Activity</TableTh>
                      <TableTh>Speed (h/s)</TableTh>
                      <TableTh>Torso angle</TableTh>
                      <TableTh>Hands & nearby objects</TableTh>
                      <TableTh>Face visibility</TableTh>
                    </tr>
                  </TableHead>
                  <TableBody>
                    {cam.tracks.map((t) => (
                      <TableRow key={t.track_id}>
                        <TableTd className="font-mono text-[13px] text-accent">#{t.track_id}</TableTd>
                        <TableTd className="capitalize">{t.class_name}</TableTd>
                        <TableTd>
                          <Badge tone={t.activity === 'falling' ? 'high' : t.activity === 'running' ? 'medium' : 'neutral'}>
                            {t.activity}
                          </Badge>
                        </TableTd>
                        <TableTd className="text-muted font-mono text-[13px]">{t.speed_hps.toFixed(2)}</TableTd>
                        <TableTd className="text-muted font-mono text-[13px]">
                          {t.torso_angle_deg !== null ? `${t.torso_angle_deg}°` : '—'}
                        </TableTd>
                        <TableTd className="text-[13.5px] text-ink">
                          {t.hands_count > 0 ? (
                            <span>
                              {t.hands_count} hand(s)
                              {t.hands_raised && <span className="text-high font-medium"> · raised</span>}
                            </span>
                          ) : (
                            <span className="text-muted">Not visible</span>
                          )}
                          {t.nearby_objects.length > 0 && (
                            <span className="text-muted"> · near {t.nearby_objects.join(', ')}</span>
                          )}
                        </TableTd>
                        <TableTd className="text-[13.5px]">
                          {t.face_status === 'visible' ? (
                            <span className="text-low font-medium">Visible ({t.head_direction})</span>
                          ) : t.face_status === 'covered' ? (
                            <span className="text-medium font-medium">Covered</span>
                          ) : (
                            <span className="text-muted">Not visible</span>
                          )}
                        </TableTd>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              )}
            </Card>
          ))}
        </div>
      )}
    </div>
  );
}
