import { FormEvent, MouseEvent as ReactMouseEvent, useCallback, useEffect, useRef, useState } from 'react';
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
  playback_speed?: number;
  loop_enabled: boolean;
  loop_start_s: number | null;
  loop_end_s: number | null;
  single_frame_hold?: boolean;
  loop_pass: number;
  is_replay: boolean;
}

const ZOOM_LEVELS = [1, 2, 5, 10, 25] as const;
const SPEEDS = [0.1, 0.25, 0.5, 1] as const;

export function formatTimecode(sec: number | null | undefined): string {
  if (sec == null || Number.isNaN(sec) || sec < 0) return '00:00.000';
  const totalMs = Math.round(sec * 1000);
  const m = Math.floor(totalMs / 60000);
  const s = Math.floor((totalMs % 60000) / 1000);
  const ms = totalMs % 1000;
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}.${String(ms).padStart(3, '0')}`;
}

export function parseTimecode(raw: string): number | null {
  const txt = raw.trim();
  if (!txt) return null;
  if (txt.includes(':')) {
    const parts = txt.split(':');
    if (parts.length !== 2) return null;
    const m = Number(parts[0]);
    const s = Number(parts[1]);
    if (!Number.isFinite(m) || !Number.isFinite(s) || m < 0 || s < 0) return null;
    return m * 60 + s;
  }
  const v = Number(txt);
  return Number.isFinite(v) && v >= 0 ? v : null;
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
  const [activeHandle, setActiveHandle] = useState<'playhead' | 'start' | 'end'>('playhead');
  const [draftStart, setDraftStart] = useState<number | null>(null);
  const [draftEnd, setDraftEnd] = useState<number | null>(null);
  const [startInput, setStartInput] = useState('');
  const [endInput, setEndInput] = useState('');
  const [editingField, setEditingField] = useState<'start' | 'end' | null>(null);
  const [timelineZoom, setTimelineZoom] = useState<number>(1);
  const [localError, setLocalError] = useState('');

  // Reset selection & zoom state when switching to a different video
  useEffect(() => {
    setDraftStart(null);
    setDraftEnd(null);
    setDragging(null);
    setActiveHandle('playhead');
    setTimelineZoom(1);
    setEditingField(null);
    setLocalError('');
  }, [cameraId]);

  const duration = Math.max(0, playback?.duration_s ?? 0);
  const srcFps = Math.max(1, playback?.src_fps ?? 15);
  const frameStepS = 1 / srcFps;
  const current = Math.max(0, Math.min(duration || 0, playback?.current_time_s ?? 0));
  const hasRange =
    (draftStart !== null || playback?.loop_start_s != null) &&
    (draftEnd !== null || playback?.loop_end_s != null);
  const startS = draftStart ?? playback?.loop_start_s ?? 0;
  const endS = draftEnd ?? playback?.loop_end_s ?? duration;
  const loopOn = Boolean(playback?.loop_enabled);
  const speed = playback?.playback_speed ?? 1;

  // Keep typed inputs synchronized with server values when not actively typing
  useEffect(() => {
    if (editingField !== 'start') {
      setStartInput(formatTimecode(hasRange ? startS : 0));
    }
  }, [editingField, hasRange, startS]);

  useEffect(() => {
    if (editingField !== 'end') {
      setEndInput(formatTimecode(hasRange ? endS : duration));
    }
  }, [duration, editingField, endS, hasRange]);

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

  // Set A-B range; auto-enables Loop when enable is omitted
  const setRange = useCallback(
    async (s: number, e: number, enable: boolean = true) => {
      if (duration > 0) {
        s = Math.max(0, Math.min(duration, s));
        e = Math.max(0, Math.min(duration, e));
      }
      if (e < s) {
        setLocalError('End must be at or after Start.');
        return;
      }
      await sendPlayback({
        action: 'set_loop',
        loop_start_s: Number(s.toFixed(4)),
        loop_end_s: Number(e.toFixed(4)),
        loop_enabled: enable,
      });
    },
    [duration, sendPlayback]
  );

  const handleSetStart = useCallback(() => {
    const s = current;
    const e = playback?.loop_end_s != null && playback.loop_end_s >= s ? playback.loop_end_s : Math.max(s, duration);
    setActiveHandle('start');
    setRange(s, e, true);
  }, [current, duration, playback?.loop_end_s, setRange]);

  const handleSetEnd = useCallback(() => {
    const e = current;
    const s = playback?.loop_start_s != null && playback.loop_start_s <= e ? playback.loop_start_s : 0;
    setActiveHandle('end');
    setRange(s, e, true);
  }, [current, playback?.loop_start_s, setRange]);

  const handleToggleLoop = useCallback(() => {
    if (!loopOn) {
      const s = playback?.loop_start_s ?? 0;
      const e = playback?.loop_end_s ?? duration;
      if (e < s) {
        setLocalError('End must be at or after Start.');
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
    setActiveHandle('playhead');
    setLocalError('');
    sendPlayback({ action: 'clear_loop' });
  }, [sendPlayback]);

  // Step -1f / +1f adjusts the selected handle (Playhead, Start, or End) precisely by 1 video frame
  const handleStep = useCallback(
    (delta: number) => {
      if (activeHandle === 'start') {
        const nextS = Math.max(0, Math.min(hasRange ? endS : duration, startS + delta * frameStepS));
        setRange(nextS, hasRange ? endS : duration, true);
        sendPlayback({ action: 'seek', time_s: Number(nextS.toFixed(4)) });
      } else if (activeHandle === 'end') {
        const nextE = Math.max(hasRange ? startS : 0, Math.min(duration, endS + delta * frameStepS));
        setRange(hasRange ? startS : 0, nextE, true);
        sendPlayback({ action: 'seek', time_s: Number(nextE.toFixed(4)) });
      } else {
        sendPlayback({ action: delta < 0 ? 'step_prev' : 'step_next' });
      }
    },
    [activeHandle, duration, endS, frameStepS, hasRange, sendPlayback, setRange, startS]
  );

  const commitManualInput = (field: 'start' | 'end') => {
    setEditingField(null);
    const parsed = parseTimecode(field === 'start' ? startInput : endInput);
    if (parsed === null) {
      setLocalError('Invalid time format. Use mm:ss.mmm or seconds (e.g. 00:01.250 or 1.25).');
      return;
    }
    if (field === 'start') {
      const e = hasRange ? endS : duration;
      if (parsed > e) {
        setLocalError('Start cannot be after End.');
        return;
      }
      setActiveHandle('start');
      setRange(parsed, e, true);
    } else {
      const s = hasRange ? startS : 0;
      if (parsed < s) {
        setLocalError('End cannot be before Start.');
        return;
      }
      setActiveHandle('end');
      setRange(s, parsed, true);
    }
  };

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

  // Timeline zoom window centered on active handle / selection midpoint
  const windowSpan = duration > 0 ? duration / timelineZoom : 0;
  const focusTime =
    activeHandle === 'start'
      ? startS
      : activeHandle === 'end'
      ? endS
      : hasRange
      ? (startS + endS) * 0.5
      : current;
  const viewStart =
    duration > 0 && timelineZoom > 1
      ? Math.max(0, Math.min(duration - windowSpan, focusTime - windowSpan * 0.5))
      : 0;
  const viewEnd = duration > 0 ? Math.min(duration, viewStart + windowSpan) : 0;
  const viewDur = Math.max(1e-4, viewEnd - viewStart);

  const secFromClientX = useCallback(
    (clientX: number) => {
      const rect = trackRef.current?.getBoundingClientRect();
      if (!rect || rect.width <= 0 || duration <= 0) return 0;
      const frac = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
      return viewStart + frac * (viewEnd - viewStart);
    },
    [duration, viewEnd, viewStart]
  );

  // Dragging handles (allows down to single frame / Start == End!)
  useEffect(() => {
    if (!dragging) return;
    const onMove = (e: MouseEvent) => {
      const sec = secFromClientX(e.clientX);
      if (dragging === 'start') {
        const clamped = Math.max(0, Math.min(endS, sec));
        setDraftStart(clamped);
        if (draftEnd === null && playback?.loop_end_s == null) setDraftEnd(duration);
      } else {
        const clamped = Math.max(startS, Math.min(duration, sec));
        setDraftEnd(clamped);
        if (draftStart === null && playback?.loop_start_s == null) setDraftStart(0);
      }
    };
    const onUp = () => {
      const finalS = draftStart ?? playback?.loop_start_s ?? 0;
      const finalE = draftEnd ?? playback?.loop_end_s ?? duration;
      setDragging(null);
      setDraftStart(null);
      setDraftEnd(null);
      if (finalE >= finalS) {
        setRange(finalS, finalE, true);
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
    setActiveHandle('playhead');
    sendPlayback({ action: 'seek', time_s: Number(sec.toFixed(4)) });
  };

  if (!playback || !playback.supports_seek) return null;

  const pctInView = (s: number) => Math.max(0, Math.min(100, ((s - viewStart) / viewDur) * 100));
  const startPct = pctInView(hasRange ? startS : 0);
  const endPct = pctInView(hasRange ? endS : duration);
  const curPct = pctInView(current);
  const selDuration = Math.max(0, (hasRange ? endS : duration) - (hasRange ? startS : 0));

  return (
    <div className="px-5 py-4 border-t border-line bg-card space-y-3.5">
      {/* Top readout + manual Start / End inputs */}
      <div className="flex flex-wrap items-center justify-between gap-3 text-[12.5px]">
        <div className="flex flex-wrap items-center gap-3">
          <span className="font-mono text-ink">
            Playhead: <strong>{formatTimecode(current)}</strong> / {formatTimecode(duration)}
          </span>
          <form
            onSubmit={(e: FormEvent) => {
              e.preventDefault();
              commitManualInput('start');
            }}
            className="inline-flex items-center gap-1"
          >
            <span className="text-muted">Start</span>
            <input
              type="text"
              aria-label="Start time (mm:ss.mmm)"
              value={startInput}
              onFocus={() => {
                setEditingField('start');
                setActiveHandle('start');
              }}
              onChange={(e) => setStartInput(e.target.value)}
              onBlur={() => commitManualInput('start')}
              className={`w-[92px] font-mono text-[12px] px-2 py-0.5 rounded border bg-page text-ink focus:outline-none focus:border-accent ${
                activeHandle === 'start' ? 'border-accent' : 'border-line'
              }`}
            />
          </form>
          <form
            onSubmit={(e: FormEvent) => {
              e.preventDefault();
              commitManualInput('end');
            }}
            className="inline-flex items-center gap-1"
          >
            <span className="text-muted">End</span>
            <input
              type="text"
              aria-label="End time (mm:ss.mmm)"
              value={endInput}
              onFocus={() => {
                setEditingField('end');
                setActiveHandle('end');
              }}
              onChange={(e) => setEndInput(e.target.value)}
              onBlur={() => commitManualInput('end')}
              className={`w-[92px] font-mono text-[12px] px-2 py-0.5 rounded border bg-page text-ink focus:outline-none focus:border-accent ${
                activeHandle === 'end' ? 'border-accent' : 'border-line'
              }`}
            />
          </form>
          <span className="text-muted">
            Duration <strong className="font-mono text-accent">{formatTimecode(selDuration)}</strong>
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {playback.single_frame_hold && <Badge tone="accent">Holding single frame</Badge>}
          {playback.is_replay && <Badge tone="neutral">Replaying (alerts paused)</Badge>}
          {loopOn && <Badge tone="accent">A–B Loop active</Badge>}
        </div>
      </div>

      {/* Draggable Timeline */}
      <div className="space-y-1">
        <div
          ref={trackRef}
          onClick={handleTrackClick}
          className="relative h-8 select-none cursor-pointer flex items-center"
          aria-label="Video trim timeline"
        >
          <div className="w-full h-2.5 bg-subtle border border-line rounded-full relative overflow-hidden">
            <div
              className={`absolute top-0 bottom-0 ui-transition ${loopOn ? 'bg-accent/35' : 'bg-accent/20'}`}
              style={{ left: `${startPct}%`, width: `${Math.max(0.5, endPct - startPct)}%` }}
            />
          </div>

          <div
            className="absolute top-0.5 bottom-0.5 w-0.5 bg-ink pointer-events-none"
            style={{ left: `${curPct}%` }}
          />

          <button
            type="button"
            aria-label="Drag Start handle"
            onMouseDown={(e) => {
              e.stopPropagation();
              setActiveHandle('start');
              setDragging('start');
            }}
            className={`absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-3.5 h-6 rounded-sm border border-white shadow-xs cursor-ew-resize ${
              activeHandle === 'start' ? 'bg-accent-hover ring-2 ring-accent/40' : 'bg-accent hover:bg-accent-hover'
            }`}
            style={{ left: `${startPct}%` }}
            title={`Start: ${formatTimecode(hasRange ? startS : 0)}`}
          />

          <button
            type="button"
            aria-label="Drag End handle"
            onMouseDown={(e) => {
              e.stopPropagation();
              setActiveHandle('end');
              setDragging('end');
            }}
            className={`absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-3.5 h-6 rounded-sm border border-white shadow-xs cursor-ew-resize ${
              activeHandle === 'end' ? 'bg-accent-hover ring-2 ring-accent/40' : 'bg-accent hover:bg-accent-hover'
            }`}
            style={{ left: `${endPct}%` }}
            title={`End: ${formatTimecode(hasRange ? endS : duration)}`}
          />
        </div>
        {timelineZoom > 1 && (
          <div className="flex justify-between text-[11px] font-mono text-muted">
            <span>{formatTimecode(viewStart)}</span>
            <span>Zoomed view ({timelineZoom}×)</span>
            <span>{formatTimecode(viewEnd)}</span>
          </div>
        )}
      </div>

      {/* Controls row: Play/Step + Adjust Target + Set Start/End + Speed + Timeline Zoom */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-1.5">
          <Button variant="secondary" size="sm" onClick={() => handleStep(-1)} title={`Step ${activeHandle} -1 frame`}>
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
          <Button variant="secondary" size="sm" onClick={() => handleStep(1)} title={`Step ${activeHandle} +1 frame`}>
            +1f
            <ChevronRight className="w-4 h-4" />
          </Button>
          <select
            aria-label="Frame step target"
            value={activeHandle}
            onChange={(e) => setActiveHandle(e.target.value as 'playhead' | 'start' | 'end')}
            className="ml-1 bg-page border border-line rounded-lg px-2 py-1 text-[12px] text-ink focus:outline-none focus:border-accent"
            title="Choose which point -1f / +1f adjusts"
          >
            <option value="playhead">Step: Playhead</option>
            <option value="start">Step: Start</option>
            <option value="end">Step: End</option>
          </select>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Button variant="secondary" size="sm" onClick={handleSetStart} title="Set Start at current time (I)">
            Set Start
          </Button>
          <Button variant="secondary" size="sm" onClick={handleSetEnd} title="Set End at current time (O)">
            Set End
          </Button>
          <div className="pl-1">
            <Toggle label="Loop" checked={loopOn} onChange={handleToggleLoop} />
          </div>
          <Button variant="ghost" size="sm" onClick={handleClear} title="Clear A-B selection">
            <RotateCcw className="w-3.5 h-3.5" />
            Clear
          </Button>
        </div>
      </div>

      {/* Speed & Timeline Zoom row */}
      <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-line/70 text-[12px]">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-muted mr-1">Speed:</span>
          {SPEEDS.map((sp) => (
            <button
              key={sp}
              type="button"
              onClick={() => sendPlayback({ action: 'set_speed', speed: sp })}
              className={`px-2 py-0.5 rounded border ui-transition cursor-pointer font-mono ${
                Math.abs(speed - sp) < 0.01
                  ? 'bg-accent text-white border-accent'
                  : 'bg-subtle text-muted border-line hover:text-ink'
              }`}
            >
              {sp}x
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-muted mr-1">Timeline zoom:</span>
          {ZOOM_LEVELS.map((z) => (
            <button
              key={z}
              type="button"
              onClick={() => setTimelineZoom(z)}
              className={`px-2 py-0.5 rounded border ui-transition cursor-pointer font-mono ${
                timelineZoom === z
                  ? 'bg-accent text-white border-accent'
                  : 'bg-subtle text-muted border-line hover:text-ink'
              }`}
            >
              {z}×
            </button>
          ))}
        </div>
      </div>

      {localError && <p className="text-[12.5px] text-critical">{localError}</p>}

      <p className="text-[11.5px] text-muted">
        Shortcuts: <kbd className="bg-subtle border border-line rounded px-1">I</kbd> set start ·{' '}
        <kbd className="bg-subtle border border-line rounded px-1">O</kbd> set end ·{' '}
        <kbd className="bg-subtle border border-line rounded px-1">L</kbd> loop ·{' '}
        <kbd className="bg-subtle border border-line rounded px-1">Space</kbd> play/pause · Original file untouched.
      </p>
    </div>
  );
}
