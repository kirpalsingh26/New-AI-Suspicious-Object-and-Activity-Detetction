import { MouseEvent as ReactMouseEvent, useCallback, useEffect, useRef, useState } from 'react';
import { ChevronLeft, ChevronRight, Pause, Play, RotateCcw } from 'lucide-react';
import { apiFetch } from '../api/client';
import { Badge, Button, Toggle } from './ui';

export interface PlaybackState {
  source_type: string;
  supports_seek: boolean;
  duration_s: number;
  total_frames: number;
  src_fps: number;
  current_frame: number;
  current_time_s: number;
  paused: boolean;
  loop_enabled: boolean;
  loop_start_s: number | null;
  loop_end_s: number | null;
  loop_pass: number;
  is_replay: boolean;
}

const MIN_GAP_S = 0.5;

export function formatTimecode(sec: number | null | undefined): string {
  if (sec == null || Number.isNaN(sec) || sec < 0) return '00:00.0';
  const m = Math.floor(sec / 60);
  const s = sec - m * 60;
  return `${String(m).padStart(2, '0')}:${s.toFixed(1).padStart(4, '0')}`;
}

export function ABLoopTimeline({
  cameraId,
  playback,
  onUpdate,
}: {
  cameraId: number;
  playback: PlaybackState | null | undefined;
  onUpdate: (next: PlaybackState) => void;
}) {
  const trackRef = useRef<HTMLDivElement>(null);
  const [dragging, setDragging] = useState<'start' | 'end' | null>(null);
  const [draftStart, setDraftStart] = useState<number | null>(null);
  const [draftEnd, setDraftEnd] = useState<number | null>(null);
  const [localError, setLocalError] = useState('');

  // Reset local draft/error when switching to a different video
  useEffect(() => {
    setDraftStart(null);
    setDraftEnd(null);
    setDragging(null);
    setLocalError('');
  }, [cameraId]);

  const duration = Math.max(0, playback?.duration_s ?? 0);
  const current = Math.max(0, Math.min(duration || 0, playback?.current_time_s ?? 0));
  const startS = draftStart ?? playback?.loop_start_s ?? 0;
  const endS = draftEnd ?? playback?.loop_end_s ?? duration;
  const hasRange = (draftStart !== null || playback?.loop_start_s != null) && (draftEnd !== null || playback?.loop_end_s != null);
  const loopOn = Boolean(playback?.loop_enabled);

  const sendPlayback = useCallback(
    async (body: Record<string, unknown>) => {
      try {
        setLocalError('');
        const next = await apiFetch<PlaybackState>(`/api/cameras/${cameraId}/playback`, {
          method: 'POST',
          body: JSON.stringify(body),
        });
        onUpdate(next);
      } catch (e) {
        setLocalError(e instanceof Error ? e.message : 'Playback control failed');
      }
    },
    [cameraId, onUpdate]
  );

  const setRange = useCallback(
    async (s: number, e: number, enable?: boolean) => {
      if (duration > 0) {
        s = Math.max(0, Math.min(duration - MIN_GAP_S, s));
        e = Math.max(s + MIN_GAP_S, Math.min(duration, e));
      }
      if (e - s < MIN_GAP_S) {
        setLocalError(`Start must be before End by at least ${MIN_GAP_S.toFixed(1)} s.`);
        return;
      }
      await sendPlayback({
        action: 'set_loop',
        loop_start_s: Number(s.toFixed(3)),
        loop_end_s: Number(e.toFixed(3)),
        loop_enabled: enable ?? loopOn,
      });
    },
    [duration, loopOn, sendPlayback]
  );

  const handleSetStart = useCallback(() => {
    const s = current;
    const e = playback?.loop_end_s != null && playback.loop_end_s - s >= MIN_GAP_S
      ? playback.loop_end_s
      : Math.min(duration, s + Math.max(MIN_GAP_S, 2.0));
    if (duration > 0 && e - s < MIN_GAP_S) {
      setLocalError(`Cannot set Start within ${MIN_GAP_S.toFixed(1)} s of video end.`);
      return;
    }
    setRange(s, e);
  }, [current, duration, playback?.loop_end_s, setRange]);

  const handleSetEnd = useCallback(() => {
    const e = current;
    const s = playback?.loop_start_s != null && e - playback.loop_start_s >= MIN_GAP_S
      ? playback.loop_start_s
      : Math.max(0, e - Math.max(MIN_GAP_S, 2.0));
    if (e - s < MIN_GAP_S) {
      setLocalError(`End must be at least ${MIN_GAP_S.toFixed(1)} s after Start.`);
      return;
    }
    setRange(s, e);
  }, [current, playback?.loop_start_s, setRange]);

  const handleToggleLoop = useCallback(() => {
    if (!loopOn) {
      const s = playback?.loop_start_s ?? 0;
      const e = playback?.loop_end_s ?? duration;
      if (e - s < MIN_GAP_S) {
        setLocalError(`Select a range of at least ${MIN_GAP_S.toFixed(1)} s first.`);
        return;
      }
      setRange(s, e, true);
    } else {
      sendPlayback({
        action: 'set_loop',
        loop_enabled: false,
        loop_start_s: playback?.loop_start_s ?? undefined,
        loop_end_s: playback?.loop_end_s ?? undefined,
      });
    }
  }, [duration, loopOn, playback?.loop_end_s, playback?.loop_start_s, sendPlayback, setRange]);

  const handleClear = useCallback(() => {
    setDraftStart(null);
    setDraftEnd(null);
    setLocalError('');
    sendPlayback({ action: 'clear_loop' });
  }, [sendPlayback]);

  // Keyboard shortcuts: I = set start, O = set end, L = loop, Space = play/pause
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName?.toLowerCase();
      if (tag === 'input' || tag === 'textarea' || tag === 'select' || (e.target as HTMLElement)?.isContentEditable) {
        return;
      }
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const k = e.key.toLowerCase();
      if (k === 'i') {
        e.preventDefault();
        handleSetStart();
      } else if (k === 'o') {
        e.preventDefault();
        handleSetEnd();
      } else if (k === 'l') {
        e.preventDefault();
        handleToggleLoop();
      } else if (e.code === 'Space') {
        e.preventDefault();
        sendPlayback({ action: 'toggle_play' });
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [handleSetEnd, handleSetStart, handleToggleLoop, sendPlayback]);

  const secFromClientX = useCallback(
    (clientX: number) => {
      const rect = trackRef.current?.getBoundingClientRect();
      if (!rect || rect.width <= 0 || duration <= 0) return 0;
      const frac = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
      return frac * duration;
    },
    [duration]
  );

  // Dragging handles smoothly
  useEffect(() => {
    if (!dragging) return;
    const onMove = (e: MouseEvent) => {
      const sec = secFromClientX(e.clientX);
      if (dragging === 'start') {
        const clamped = Math.min(sec, endS - MIN_GAP_S);
        setDraftStart(Math.max(0, clamped));
        if (draftEnd === null && playback?.loop_end_s == null) setDraftEnd(duration);
      } else {
        const clamped = Math.max(sec, startS + MIN_GAP_S);
        setDraftEnd(Math.min(duration, clamped));
        if (draftStart === null && playback?.loop_start_s == null) setDraftStart(0);
      }
    };
    const onUp = () => {
      const finalS = draftStart ?? playback?.loop_start_s ?? 0;
      const finalE = draftEnd ?? playback?.loop_end_s ?? duration;
      setDragging(null);
      setDraftStart(null);
      setDraftEnd(null);
      if (finalE - finalS >= MIN_GAP_S) {
        setRange(finalS, finalE);
      }
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, [dragging, draftEnd, draftStart, duration, endS, playback?.loop_end_s, playback?.loop_start_s, secFromClientX, setRange, startS]);

  const handleTrackClick = (e: ReactMouseEvent<HTMLDivElement>) => {
    if (dragging || duration <= 0) return;
    const sec = secFromClientX(e.clientX);
    sendPlayback({ action: 'seek', time_s: Number(sec.toFixed(3)) });
  };

  if (!playback || !playback.supports_seek) return null;

  const pct = (s: number) => (duration > 0 ? Math.max(0, Math.min(100, (s / duration) * 100)) : 0);
  const startPct = pct(hasRange ? startS : 0);
  const endPct = pct(hasRange ? endS : duration);
  const curPct = pct(current);
  const selDuration = Math.max(0, (hasRange ? endS : duration) - (hasRange ? startS : 0));

  return (
    <div className="px-5 py-4 border-t border-line bg-card space-y-3.5">
      {/* Top readout row */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-[12.5px]">
        <div className="flex flex-wrap items-center gap-3">
          <span className="font-mono text-ink">
            Playhead: <strong>{formatTimecode(current)}</strong> / {formatTimecode(duration)}
          </span>
          <span className="text-muted">
            Start <strong className="font-mono text-ink">{formatTimecode(hasRange ? startS : 0)}</strong>
            {' · '}
            End <strong className="font-mono text-ink">{formatTimecode(hasRange ? endS : duration)}</strong>
            {' · '}
            Duration <strong className="font-mono text-accent">{formatTimecode(selDuration)}</strong>
          </span>
        </div>
        <div className="flex items-center gap-2">
          {playback.is_replay && <Badge tone="neutral">Replaying (alerts paused)</Badge>}
          {loopOn && <Badge tone="accent">A–B Loop active</Badge>}
        </div>
      </div>

      {/* Draggable Timeline */}
      <div
        ref={trackRef}
        onClick={handleTrackClick}
        className="relative h-8 select-none cursor-pointer flex items-center"
        aria-label="Video trim timeline"
      >
        {/* Base rail */}
        <div className="w-full h-2.5 bg-subtle border border-line rounded-full relative overflow-hidden">
          {/* Selected A-B range highlight */}
          <div
            className={`absolute top-0 bottom-0 ui-transition ${loopOn ? 'bg-accent/35' : 'bg-accent/20'}`}
            style={{ left: `${startPct}%`, width: `${Math.max(0, endPct - startPct)}%` }}
          />
        </div>

        {/* Playhead needle */}
        <div
          className="absolute top-0.5 bottom-0.5 w-0.5 bg-ink pointer-events-none"
          style={{ left: `${curPct}%` }}
        />

        {/* Start handle */}
        <button
          type="button"
          aria-label="Drag Start handle"
          onMouseDown={(e) => {
            e.stopPropagation();
            setDragging('start');
          }}
          className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-3.5 h-6 rounded-sm bg-accent border border-white shadow-xs cursor-ew-resize hover:bg-accent-hover"
          style={{ left: `${startPct}%` }}
          title={`Start: ${formatTimecode(hasRange ? startS : 0)}`}
        />

        {/* End handle */}
        <button
          type="button"
          aria-label="Drag End handle"
          onMouseDown={(e) => {
            e.stopPropagation();
            setDragging('end');
          }}
          className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-3.5 h-6 rounded-sm bg-accent border border-white shadow-xs cursor-ew-resize hover:bg-accent-hover"
          style={{ left: `${endPct}%` }}
          title={`End: ${formatTimecode(hasRange ? endS : duration)}`}
        />
      </div>

      {/* Controls row */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-1.5">
          <Button variant="secondary" size="sm" onClick={() => sendPlayback({ action: 'step_prev' })} title="Previous frame">
            <ChevronLeft className="w-4 h-4" />
            -1f
          </Button>
          <Button
            variant="primary"
            size="sm"
            onClick={() => sendPlayback({ action: 'toggle_play' })}
            title="Play / Pause (Space)"
          >
            {playback.paused ? <Play className="w-3.5 h-3.5" /> : <Pause className="w-3.5 h-3.5" />}
            {playback.paused ? 'Play' : 'Pause'}
          </Button>
          <Button variant="secondary" size="sm" onClick={() => sendPlayback({ action: 'step_next' })} title="Next frame">
            +1f
            <ChevronRight className="w-4 h-4" />
          </Button>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Button variant="secondary" size="sm" onClick={handleSetStart} title="Set Start at current time (I)">
            Set Start
          </Button>
          <Button variant="secondary" size="sm" onClick={handleSetEnd} title="Set End at current time (O)">
            Set End
          </Button>
          <div className="pl-2 pr-1">
            <Toggle label="Loop" checked={loopOn} onChange={handleToggleLoop} />
          </div>
          <Button variant="ghost" size="sm" onClick={handleClear} title="Clear A-B selection">
            <RotateCcw className="w-3.5 h-3.5" />
            Clear
          </Button>
        </div>
      </div>

      {localError && <p className="text-[12.5px] text-critical">{localError}</p>}

      <p className="text-[11.5px] text-muted">
        Shortcuts: <kbd className="bg-subtle border border-line rounded px-1">I</kbd> set start ·{' '}
        <kbd className="bg-subtle border border-line rounded px-1">O</kbd> set end ·{' '}
        <kbd className="bg-subtle border border-line rounded px-1">L</kbd> loop ·{' '}
        <kbd className="bg-subtle border border-line rounded px-1">Space</kbd> play/pause. Original file is never modified.
      </p>
    </div>
  );
}
