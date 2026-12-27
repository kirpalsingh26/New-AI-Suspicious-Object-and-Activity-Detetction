import { useEffect, useState } from 'react';
import { apiFetch } from '../api/client';
import { SeverityBadge } from '../components/SeverityBadge';
import { EmptyState, ErrorState, LoadingState } from '../components/StatusBox';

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

  if (loading) return <LoadingState label="Loading live activities..." />;
  if (error) return <ErrorState message={error} onRetry={load} />;

  return (
    <div className="space-y-5">
      <div>
        <h2 className="text-xl font-bold text-white">Activity Monitoring</h2>
        <p className="text-xs text-slate-400">Pose, hands, nearby objects, and privacy-safe face visibility (no identity or emotion inference)</p>
      </div>

      {data.length === 0 ? (
        <EmptyState title="No active camera pipelines" description="Start a camera or upload a video in Live Surveillance to monitor activities." />
      ) : (
        <div className="space-y-4">
          {data.map((cam) => (
            <div key={cam.camera_id} className="bg-slate-900 border border-slate-800 rounded-xl p-5">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                <div className="flex items-center gap-2">
                  <h3 className="text-sm font-semibold text-white">{cam.camera_name}</h3>
                  <SeverityBadge value={cam.status} />
                </div>
                <div className="text-xs text-slate-400">
                  Crowd: <strong className="text-white">{cam.crowd_count}</strong> · Mean speed: <strong className="text-white">{cam.mean_speed.toFixed(2)} h/s</strong>
                </div>
              </div>
              {cam.tracks.length === 0 ? (
                <p className="text-xs text-slate-500">No tracked objects currently visible.</p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-xs">
                    <thead>
                      <tr className="text-left text-slate-400 border-b border-slate-800">
                        <th className="py-2 pr-3">ID</th>
                        <th className="py-2 pr-3">Class</th>
                        <th className="py-2 pr-3">Activity</th>
                        <th className="py-2 pr-3">Speed (h/s)</th>
                        <th className="py-2 pr-3">Torso Angle</th>
                        <th className="py-2 pr-3">Hands / Nearby</th>
                        <th className="py-2">Face (No ID/Emotion)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/70">
                      {cam.tracks.map((t) => (
                        <tr key={t.track_id}>
                          <td className="py-2 pr-3 font-mono text-cyan-300">#{t.track_id}</td>
                          <td className="py-2 pr-3 text-slate-200">{t.class_name}</td>
                          <td className="py-2 pr-3 font-medium text-white capitalize">{t.activity}</td>
                          <td className="py-2 pr-3 text-slate-300">{t.speed_hps.toFixed(2)}</td>
                          <td className="py-2 pr-3 text-slate-300">{t.torso_angle_deg !== null ? `${t.torso_angle_deg}°` : '—'}</td>
                          <td className="py-2 pr-3 text-slate-300">
                            {t.hands_count > 0 ? `${t.hands_count}${t.hands_raised ? ' (raised)' : ''}` : 'not visible'}
                            {t.nearby_objects.length > 0 && ` · near: ${t.nearby_objects.join(', ')}`}
                          </td>
                          <td className="py-2 text-slate-300">
                            {t.face_status}
                            {t.face_status === 'visible' ? ` (${t.head_direction})` : ''}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
