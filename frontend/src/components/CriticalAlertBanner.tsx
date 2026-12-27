import { useEffect } from 'react';
import { AlertOctagon, CheckCircle2, Volume2 } from 'lucide-react';

export interface LiveCriticalAlert {
  id: number;
  title: string;
  message: string;
  severity: string;
  camera_id: number;
}

function playBeep() {
  try {
    const ctx = new AudioContext();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.value = 880;
    gain.gain.value = 0.08;
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.18);
  } catch {
    // autoplay may be blocked until user interaction
  }
}

export function CriticalAlertBanner({
  alert,
  onAcknowledge,
}: {
  alert: LiveCriticalAlert | null;
  onAcknowledge: (id: number) => void;
}) {
  useEffect(() => {
    if (!alert) return;
    playBeep();
    const timer = window.setInterval(playBeep, 4500);
    return () => window.clearInterval(timer);
  }, [alert]);

  if (!alert) return null;

  return (
    <div className="bg-red-950/95 border-b-2 border-red-500 px-4 py-3 flex items-center justify-between gap-4 shadow-lg animate-pulse">
      <div className="flex items-center gap-3 min-w-0">
        <AlertOctagon className="w-6 h-6 text-red-400 shrink-0" />
        <div className="min-w-0">
          <div className="flex items-center gap-2 font-bold text-red-200 text-sm">
            <span>CRITICAL ALERT #{alert.id}: {alert.title}</span>
            <Volume2 className="w-4 h-4 text-red-300" />
          </div>
          <p className="text-xs text-red-100/90 truncate">{alert.message}</p>
        </div>
      </div>
      <button
        onClick={() => onAcknowledge(alert.id)}
        className="shrink-0 inline-flex items-center gap-1.5 bg-red-600 hover:bg-red-500 text-white text-xs font-semibold px-3 py-1.5 rounded-md cursor-pointer"
      >
        <CheckCircle2 className="w-4 h-4" />
        Acknowledge
      </button>
    </div>
  );
}
