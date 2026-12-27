import { useEffect } from 'react';
import { AlertOctagon, CheckCircle2 } from 'lucide-react';
import { Button } from './ui/Button';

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
    osc.frequency.value = 780;
    gain.gain.value = 0.06;
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.16);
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
    const timer = window.setInterval(playBeep, 5000);
    return () => window.clearInterval(timer);
  }, [alert]);

  if (!alert) return null;

  return (
    <div
      role="alert"
      className="bg-critical-soft border-b-2 border-critical px-6 py-3 flex flex-wrap items-center justify-between gap-4"
    >
      <div className="flex items-start gap-3 min-w-0">
        <AlertOctagon className="w-5 h-5 text-critical shrink-0 mt-0.5" />
        <div className="min-w-0">
          <p className="text-[14px] font-semibold text-critical">
            Critical alert #{alert.id}: {alert.title}
          </p>
          <p className="text-[13px] text-ink truncate">{alert.message}</p>
        </div>
      </div>
      <Button variant="danger" size="sm" onClick={() => onAcknowledge(alert.id)}>
        <CheckCircle2 className="w-4 h-4" />
        Acknowledge
      </Button>
    </div>
  );
}
