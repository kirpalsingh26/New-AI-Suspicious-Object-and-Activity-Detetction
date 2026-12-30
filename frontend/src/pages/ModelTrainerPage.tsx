import { ChangeEvent, FormEvent, MouseEvent as ReactMouseEvent, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Brain,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  ChevronsLeft,
  ChevronsRight,
  Copy,
  Database,
  FileImage,
  FileVideo,
  FlaskConical,
  Layers,
  Pause,
  Play,
  Plus,
  RotateCcw,
  Save,
  ShieldCheck,
  Sparkles,
  Tag,
  Target,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import { apiFetch, User } from '../api/client';
import { ErrorState, LoadingState } from '../components/StatusBox';
import { Badge, Button, Card, CardHeader, Toggle } from '../components/ui';

interface TrainerBox {
  label: string;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  source?: string;
}

interface TrainerFrame {
  id: number;
  sample_id: number;
  file_sha256: string;
  frame_idx: number;
  time_s: number;
  label: string;
  labels: string[];
  note: string;
  is_negative: boolean;
  approved_boxes: TrainerBox[];
  suggested_boxes: TrainerBox[];
  suggestion_source?: string;
  include_in_memory: boolean;
  approved: boolean;
}

interface FillBatchInfo {
  id: number;
  sample_id: number;
  source_start_frame: number;
  source_end_frame: number;
  start_frame: number;
  end_frame: number;
  labels: string[];
  filled_count: number;
  created_at?: string | null;
}

interface FillPromptState {
  sampleId: number;
  startFrame: number;
  endFrame: number;
  innerStart: number;
  innerEnd: number;
  gapCount: number;
  labels: string[];
  overLimit: boolean;
  conflictFrames?: number[];
  conflictDetails?: Array<{ frame_idx: number; labels: string[]; note: string }>;
}

function normLabelsKey(labels: string[]): string {
  return [...new Set(labels.map((l) => l.trim().toLowerCase()).filter(Boolean))].sort().join('|');
}

interface VideoFrameResponse {
  sample_id: number;
  file_sha256: string;
  frame_idx: number;
  time_s: number;
  fps: number;
  total_frames: number;
  image_data_url: string;
  saved: TrainerFrame | null;
}

interface TrainerSample {
  id: number;
  filename: string;
  file_sha256?: string;
  media_type: 'video' | 'image';
  task_type: 'weapon' | 'action' | 'negative';
  primary_label: string;
  description: string;
  duration_s: number;
  fps?: number;
  total_video_frames?: number;
  is_negative: boolean;
  status: string;
  total_frames: number;
  approved_frames: number;
}

interface TrainerStats {
  total_samples: number;
  approved_frames: number;
  pending_frames: number;
  approved_videos: number;
  negatives_count: number;
  memory_count: number;
  examples_per_class: Record<string, number>;
  sources_per_class: Record<string, number>;
  warnings: string[];
  gemini_quota?: { calls_used: number; daily_limit: number; remaining_calls: number };
}

interface TrainingJob {
  job_id: string;
  task_type: string;
  status: 'running' | 'completed' | 'error';
  progress_pct: number;
  stage: string;
  error?: string | null;
}

interface ModelComparison {
  metric: string;
  candidate_score: number | null;
  current_score: number | null;
  delta: number | null;
  is_better: boolean;
  note: string;
}

interface TrainerModel {
  id: number;
  task_type: 'weapon' | 'action';
  version_tag: string;
  status: 'trained' | 'active' | 'archived' | 'failed';
  metrics: Record<string, number | string | null>;
  comparison: ModelComparison | null;
  classes: string[];
}

interface TestResult {
  mode: 'exact_hash_match' | 'similarity_match' | 'ai_estimate';
  source_label: string;
  is_fresh_detection: boolean;
  filename: string;
  file_sha256: string;
  matched_sample_name?: string | null;
  overall_details?: string;
  primary_label?: string;
  match_score: number;
  matched_frames_count?: number;
  total_sampled_frames?: number;
  verdict?: string;
  unsure?: boolean;
  confidence?: number;
  labels?: string[];
  reason?: string;
  local_summary?: Array<{ label: string; hits: number; max_confidence: number }>;
  gemini_status?: string;
  entries: Array<{
    frame_idx?: number;
    time_s?: number;
    test_frame_idx?: number;
    test_time_s?: number;
    saved_frame_idx?: number;
    saved_time_s?: number;
    labels: string[];
    note: string;
    boxes: TrainerBox[];
    is_negative: boolean;
    match_score: number;
    image_data_url?: string;
  }>;
  references_used: Array<{
    annotation_id: number;
    sample_name: string;
    saved_frame_idx: number;
    saved_time_s: number;
    labels: string[];
    note: string;
    match_score: number;
    image_data_url?: string;
  }>;
}

const WEAPON_LABELS = ['handgun', 'long_gun', 'knife', 'scissors', 'bat', 'stick_rod', 'axe'];
const ACTION_LABELS = ['holding', 'aiming', 'loading', 'fighting', 'pushing', 'normal'];
const BOX_COLORS = ['#22C55E', '#38BDF8', '#F59E0B', '#F43F5E', '#A855F7', '#14B8A6'];

function fmtFileSize(bytes: number): string {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function fmtTime(sec: number): string {
  const s = Math.max(0, sec);
  const m = Math.floor(s / 60);
  const rem = s - m * 60;
  return `${m}:${rem < 10 ? '0' : ''}${rem.toFixed(2)}`;
}

export function ModelTrainerPage({ user }: { user: User }) {
  const canEdit = user.role === 'admin' || user.role === 'operator';
  const isAdmin = user.role === 'admin';

  const [tab, setTab] = useState<'teach' | 'test' | 'train'>('teach');
  const [stats, setStats] = useState<TrainerStats | null>(null);
  const [samples, setSamples] = useState<TrainerSample[]>([]);
  const [models, setModels] = useState<TrainerModel[]>([]);
  const [jobs, setJobs] = useState<TrainingJob[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');

  // Upload panel state
  const [showUpload, setShowUpload] = useState(true);
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [taskType, setTaskType] = useState<'weapon' | 'action' | 'negative'>('weapon');
  const [primaryLabel, setPrimaryLabel] = useState('handgun');
  const [description, setDescription] = useState('');
  const [isNegative, setIsNegative] = useState(false);
  const [uploading, setUploading] = useState(false);

  // Teach workspace state
  const [selectedSampleId, setSelectedSampleId] = useState<number | null>(null);
  const [taughtList, setTaughtList] = useState<TrainerFrame[]>([]);
  const [frameData, setFrameData] = useState<VideoFrameResponse | null>(null);
  const [currentFrameIdx, setCurrentFrameIdx] = useState(0);
  const [jumpInput, setJumpInput] = useState('0');
  const [noteText, setNoteText] = useState('');
  const [selectedLabels, setSelectedLabels] = useState<string[]>(['handgun']);
  const [customLabel, setCustomLabel] = useState('');
  const [boxes, setBoxes] = useState<TrainerBox[]>([]);
  const [hoveredBoxIdx, setHoveredBoxIdx] = useState<number | null>(null);
  const [frameNeg, setFrameNeg] = useState(false);
  const [frameMemory, setFrameMemory] = useState(true);
  const [saveState, setSaveState] = useState<'idle' | 'dirty' | 'saving' | 'saved' | 'error'>('idle');
  const dirtyRef = useRef(false);
  const autosaveTimer = useRef<number | null>(null);

  // Apply to range controls (step=1 by default to fill every frame in between)
  const [rangeStart, setRangeStart] = useState(0);
  const [rangeEnd, setRangeEnd] = useState(10);
  const [rangeStep, setRangeStep] = useState(1);
  const [fillingGap, setFillingGap] = useState(false);
  const [autoFillGap, setAutoFillGap] = useState(false);
  const [fillPrompt, setFillPrompt] = useState<FillPromptState | null>(null);
  const [latestFillBatch, setLatestFillBatch] = useState<FillBatchInfo | null>(null);
  const [undoingFill, setUndoingFill] = useState(false);

  // Visual Object Tracker state
  const [trackerType, setTrackerType] = useState<'csrt' | 'kcf'>('csrt');
  const [trackEndFrame, setTrackEndFrame] = useState(30);
  const [trackStep, setTrackStep] = useState(1);
  const [refineWithDetector, setRefineWithDetector] = useState(true);
  const [tracking, setTracking] = useState(false);
  const [interpolating, setInterpolating] = useState(false);

  // Playback state (Play / Pause + speed)
  const [isPlaying, setIsPlaying] = useState(false);
  const [playSpeed, setPlaySpeed] = useState<0.5 | 1 | 2>(1);
  const playCancelledRef = useRef(false);

  // Drag-to-draw box
  const canvasRef = useRef<HTMLDivElement | null>(null);
  const [dragStart, setDragStart] = useState<{ x: number; y: number } | null>(null);
  const [dragCurr, setDragCurr] = useState<{ x: number; y: number } | null>(null);
  const [scrubHover, setScrubHover] = useState<{ pct: number; frameIdx: number; timeS: number } | null>(null);

  // Test tab state
  const [testFile, setTestFile] = useState<File | null>(null);
  const [testUseGemini, setTestUseGemini] = useState(true);
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<TestResult | null>(null);

  // Train tab state
  const [trainTask, setTrainTask] = useState<'weapon' | 'action'>('action');
  const [epochs, setEpochs] = useState(5);
  const [datasetInfo, setDatasetInfo] = useState<{
    dataset_version: string;
    train_frames: number;
    val_frames: number;
    negatives_count: number;
    overlap_videos: number[];
  } | null>(null);
  const [buildingDs, setBuildingDs] = useState(false);
  const [startingTrain, setStartingTrain] = useState(false);

  const loadAll = useCallback(async () => {
    try {
      const [st, sp, md, jb] = await Promise.all([
        apiFetch<TrainerStats>('/api/trainer/stats'),
        apiFetch<TrainerSample[]>('/api/trainer/samples'),
        apiFetch<TrainerModel[]>('/api/trainer/models'),
        apiFetch<TrainingJob[]>('/api/trainer/jobs'),
      ]);
      setStats(st);
      setSamples(sp);
      setModels(md);
      setJobs(jb);
      setShowUpload((prev) => (sp.length === 0 ? true : prev));
      setError('');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed loading Model Trainer');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  useEffect(() => {
    if (!jobs.some((j) => j.status === 'running')) return;
    const id = window.setInterval(async () => {
      try {
        const jb = await apiFetch<TrainingJob[]>('/api/trainer/jobs');
        setJobs(jb);
        if (!jb.some((j) => j.status === 'running')) await loadAll();
      } catch {
        // ignore transient poll error
      }
    }, 1500);
    return () => window.clearInterval(id);
  }, [jobs, loadAll]);

  const loadTaughtList = useCallback(async (sampleId: number) => {
    try {
      const [list, latestRes] = await Promise.all([
        apiFetch<TrainerFrame[]>(`/api/trainer/samples/${sampleId}/frames?include_images=false`),
        apiFetch<{ batch: FillBatchInfo | null }>(`/api/trainer/samples/${sampleId}/fill-between/latest`),
      ]);
      setTaughtList(list);
      setLatestFillBatch(latestRes?.batch ?? null);
    } catch {
      setTaughtList([]);
      setLatestFillBatch(null);
    }
  }, []);

  const loadVideoFrame = useCallback(async (sampleId: number, fidx: number, defaultLabel = 'handgun') => {
    dirtyRef.current = false;
    setSaveState('idle');
    try {
      const res = await apiFetch<VideoFrameResponse>(
        `/api/trainer/samples/${sampleId}/video-frame?frame_idx=${Math.max(0, Math.round(fidx))}`
      );
      setFrameData(res);
      setCurrentFrameIdx(res.frame_idx);
      setJumpInput(String(res.frame_idx));
      setRangeStart(res.frame_idx);
      setRangeEnd(Math.min(Math.max(0, res.total_frames - 1), res.frame_idx + 10));
      setTrackEndFrame(Math.min(Math.max(0, res.total_frames - 1), res.frame_idx + 30));
      if (res.saved) {
        setNoteText(res.saved.note || '');
        setSelectedLabels(res.saved.labels?.length ? res.saved.labels : [res.saved.label]);
        setBoxes(res.saved.approved_boxes || []);
        setFrameNeg(res.saved.is_negative);
        setFrameMemory(res.saved.include_in_memory);
        setSaveState('saved');
      } else {
        setNoteText('');
        setSelectedLabels([defaultLabel]);
        setBoxes([]);
        setFrameNeg(false);
        setFrameMemory(true);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed loading frame');
    }
  }, []);

  const openSampleForTeach = useCallback(async (s: TrainerSample) => {
    setIsPlaying(false);
    setFillPrompt(null);
    setSelectedSampleId(s.id);
    setShowUpload(false);
    setError('');
    await Promise.all([
      loadTaughtList(s.id),
      loadVideoFrame(s.id, 0, s.primary_label || 'handgun'),
    ]);
  }, [loadTaughtList, loadVideoFrame]);

  const prevSavedFrame = useMemo(() => {
    const earlier = taughtList.filter((tf) => tf.frame_idx < currentFrameIdx);
    return earlier.length > 0 ? earlier[earlier.length - 1] : null;
  }, [taughtList, currentFrameIdx]);

  const gapFrameCount = prevSavedFrame ? Math.max(0, currentFrameIdx - prevSavedFrame.frame_idx - 1) : 0;

  const persistFrameNow = useCallback(async (
    sampleId: number,
    fidx: number,
    payload: { note: string; labels: string[]; boxes: TrainerBox[]; is_negative: boolean; include_in_memory: boolean }
  ) => {
    setSaveState('saving');
    try {
      await apiFetch(`/api/trainer/samples/${sampleId}/frames/${fidx}`, {
        method: 'PUT',
        body: JSON.stringify(payload),
      });
      // If Auto-fill gap is ON, also fill every unsaved frame between the previous saved frame and this frame
      if (autoFillGap && prevSavedFrame && fidx - prevSavedFrame.frame_idx > 1) {
        await apiFetch(`/api/trainer/samples/${sampleId}/frames/apply-range`, {
          method: 'POST',
          body: JSON.stringify({
            start_frame: prevSavedFrame.frame_idx + 1,
            end_frame: fidx - 1,
            step: 1,
            note: prevSavedFrame.note || payload.note,
            labels: prevSavedFrame.labels?.length ? prevSavedFrame.labels : payload.labels,
            boxes: prevSavedFrame.approved_boxes?.length ? prevSavedFrame.approved_boxes : payload.boxes,
            is_negative: prevSavedFrame.is_negative,
            include_in_memory: prevSavedFrame.include_in_memory,
            skip_existing: true,
          }),
        });
      }
      dirtyRef.current = false;
      setSaveState('saved');
      // Check if an earlier saved frame has the EXACT SAME label set -> prompt "Apply '<label>' to all frames X to Y?"
      const savedKey = normLabelsKey(payload.labels);
      const matchingPrev = taughtList
        .filter((tf) => tf.frame_idx < fidx && normLabelsKey(tf.labels?.length ? tf.labels : [tf.label]) === savedKey)
        .sort((a, b) => b.frame_idx - a.frame_idx)[0];
      if (!autoFillGap && matchingPrev && fidx - matchingPrev.frame_idx > 1) {
        const innerStart = matchingPrev.frame_idx + 1;
        const innerEnd = fidx - 1;
        const existingInRange = taughtList.filter(
          (tf) => tf.frame_idx >= innerStart && tf.frame_idx <= innerEnd
        );
        const alreadyFilledAll =
          existingInRange.length === innerEnd - innerStart + 1 &&
          existingInRange.every((tf) => normLabelsKey(tf.labels?.length ? tf.labels : [tf.label]) === savedKey);
        if (!alreadyFilledAll) {
          setFillPrompt({
            sampleId,
            startFrame: matchingPrev.frame_idx,
            endFrame: fidx,
            innerStart,
            innerEnd,
            gapCount: innerEnd - innerStart + 1,
            labels: payload.labels,
            overLimit: innerEnd - innerStart + 1 > 100,
          });
        }
      } else if (matchingPrev && normLabelsKey(matchingPrev.labels?.length ? matchingPrev.labels : [matchingPrev.label]) !== savedKey) {
        setFillPrompt(null);
      }
      loadTaughtList(sampleId);
      loadAll();
    } catch (e) {
      setSaveState('error');
      setError(e instanceof Error ? e.message : 'Autosave failed');
    }
  }, [autoFillGap, prevSavedFrame, taughtList, loadAll, loadTaughtList]);

  // Debounced autosave
  useEffect(() => {
    if (!canEdit || !dirtyRef.current || selectedSampleId === null || !frameData) return;
    if (autosaveTimer.current) window.clearTimeout(autosaveTimer.current);
    autosaveTimer.current = window.setTimeout(() => {
      persistFrameNow(selectedSampleId, currentFrameIdx, {
        note: noteText,
        labels: selectedLabels,
        boxes,
        is_negative: frameNeg,
        include_in_memory: frameMemory,
      });
    }, 650);
    return () => {
      if (autosaveTimer.current) window.clearTimeout(autosaveTimer.current);
    };
  }, [canEdit, selectedSampleId, frameData, currentFrameIdx, noteText, selectedLabels, boxes, frameNeg, frameMemory, persistFrameNow]);

  const selectedSample = useMemo(
    () => samples.find((s) => s.id === selectedSampleId) || null,
    [samples, selectedSampleId]
  );
  const maxFrame = frameData ? Math.max(0, frameData.total_frames - 1) : 0;

  // Playback loop: advances smoothly frame-by-frame showing live moving boxes
  useEffect(() => {
    if (!isPlaying || tab !== 'teach' || !selectedSample || !frameData || selectedSample.media_type !== 'video') {
      return;
    }
    playCancelledRef.current = false;
    const baseFps = Math.max(4, Math.min(30, frameData.fps || 15));
    const frameDelayMs = Math.max(40, Math.round(1000 / (baseFps * playSpeed)));
    const totalMax = Math.max(0, frameData.total_frames - 1);
    if (currentFrameIdx >= totalMax) {
      setIsPlaying(false);
      return;
    }
    const timer = window.setTimeout(async () => {
      if (playCancelledRef.current) return;
      const nextIdx = currentFrameIdx + 1;
      await loadVideoFrame(selectedSample.id, nextIdx, selectedSample.primary_label);
      if (nextIdx >= totalMax) {
        setIsPlaying(false);
      }
    }, frameDelayMs);
    return () => {
      playCancelledRef.current = true;
      window.clearTimeout(timer);
    };
  }, [isPlaying, tab, selectedSample, frameData, currentFrameIdx, playSpeed, loadVideoFrame]);

  // Keyboard shortcuts while on Teach tab (skip when typing inside inputs/textareas)
  useEffect(() => {
    if (tab !== 'teach' || !selectedSample || !frameData) return;
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName?.toLowerCase();
      const typing = tag === 'input' || tag === 'textarea' || tag === 'select';
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 's') {
        e.preventDefault();
        if (canEdit) {
          persistFrameNow(selectedSample.id, currentFrameIdx, {
            note: noteText,
            labels: selectedLabels,
            boxes,
            is_negative: frameNeg,
            include_in_memory: frameMemory,
          });
        }
        return;
      }
      if (typing) return;
      if (e.code === 'Space' && selectedSample.media_type === 'video') {
        e.preventDefault();
        setIsPlaying((p) => {
          if (!p && currentFrameIdx >= maxFrame) {
            loadVideoFrame(selectedSample.id, 0, selectedSample.primary_label);
          }
          return !p;
        });
        return;
      }
      const step = e.shiftKey ? 5 : 1;
      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        setIsPlaying(false);
        loadVideoFrame(selectedSample.id, Math.max(0, currentFrameIdx - step), selectedSample.primary_label);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        setIsPlaying(false);
        loadVideoFrame(selectedSample.id, Math.min(maxFrame, currentFrameIdx + step), selectedSample.primary_label);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [tab, selectedSample, frameData, canEdit, currentFrameIdx, maxFrame, noteText, selectedLabels, boxes, frameNeg, frameMemory, loadVideoFrame, persistFrameNow]);

  const markDirty = () => {
    dirtyRef.current = true;
    setSaveState('dirty');
  };

  const rangeCount = useMemo(() => {
    const lo = Math.max(0, Math.min(rangeStart, rangeEnd));
    const hi = Math.min(maxFrame, Math.max(rangeStart, rangeEnd));
    const step = Math.max(1, rangeStep);
    if (hi < lo) return 0;
    return Math.min(120, Math.floor((hi - lo) / step) + 1);
  }, [rangeStart, rangeEnd, rangeStep, maxFrame]);

  const handleUpload = async (e: FormEvent) => {
    e.preventDefault();
    if (!uploadFile) return;
    setUploading(true);
    setError('');
    setNotice('');
    try {
      const form = new FormData();
      form.append('file', uploadFile);
      form.append('task_type', taskType);
      form.append('primary_label', isNegative || taskType === 'negative' ? 'normal' : primaryLabel);
      form.append('description', description);
      form.append('is_negative', String(isNegative || taskType === 'negative'));
      const created = await apiFetch<TrainerSample>('/api/trainer/samples', { method: 'POST', body: form });
      setUploadFile(null);
      setDescription('');
      setNotice(`Uploaded "${created.filename}". Step through frames to add notes, labels, and boxes.`);
      await loadAll();
      await openSampleForTeach(created);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Upload failed');
    } finally {
      setUploading(false);
    }
  };

  const handleCopyPrevious = async () => {
    if (selectedSampleId === null) return;
    setError('');
    try {
      const saved = await apiFetch<TrainerFrame>(
        `/api/trainer/samples/${selectedSampleId}/frames/${currentFrameIdx}/copy-previous`,
        { method: 'POST' }
      );
      setNoteText(saved.note || '');
      setSelectedLabels(saved.labels || [saved.label]);
      setBoxes(saved.approved_boxes || []);
      setFrameNeg(saved.is_negative);
      setSaveState('saved');
      setNotice(`Copied previous saved frame into frame #${currentFrameIdx}.`);
      await loadTaughtList(selectedSampleId);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'No previous saved frame to copy');
    }
  };

  const handleConfirmFillBetween = async (overwriteManual = false) => {
    if (!fillPrompt) return;
    setFillingGap(true);
    setError('');
    try {
      const res = await apiFetch<{
        status: 'applied' | 'needs_overwrite_confirm';
        batch_id?: number;
        filled_count?: number;
        start_frame: number;
        end_frame: number;
        gap_count: number;
        over_limit_warning: boolean;
        interpolated_boxes?: number;
        conflict_frames?: number[];
        conflict_details?: Array<{ frame_idx: number; labels: string[]; note: string }>;
      }>(`/api/trainer/samples/${fillPrompt.sampleId}/fill-between`, {
        method: 'POST',
        body: JSON.stringify({
          start_frame: fillPrompt.startFrame,
          end_frame: fillPrompt.endFrame,
          overwrite_manual: overwriteManual,
        }),
      });
      if (res.status === 'needs_overwrite_confirm') {
        setFillPrompt((prev) =>
          prev
            ? {
                ...prev,
                conflictFrames: res.conflict_frames || [],
                conflictDetails: res.conflict_details || [],
              }
            : null
        );
        return;
      }
      const labelText = fillPrompt.labels.join(', ');
      const boxNote = (res.interpolated_boxes ?? 0) > 0 ? ` (${res.interpolated_boxes} box track(s) interpolated and marked 'auto')` : '';
      setNotice(`Applied '${labelText}' to frames ${res.start_frame}–${res.end_frame} (${res.filled_count} frame(s))${boxNote}.`);
      setFillPrompt(null);
      await loadTaughtList(fillPrompt.sampleId);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Fill between frames failed');
    } finally {
      setFillingGap(false);
    }
  };

  const handleUndoLastFill = async () => {
    if (selectedSampleId === null || !latestFillBatch) return;
    setUndoingFill(true);
    setError('');
    try {
      const res = await apiFetch<{
        status: string;
        start_frame: number;
        end_frame: number;
        removed_count: number;
        restored_count: number;
      }>(`/api/trainer/samples/${selectedSampleId}/fill-between/undo`, { method: 'POST' });
      setNotice(
        `Undid fill for frames ${res.start_frame}–${res.end_frame} (removed ${res.removed_count}, restored ${res.restored_count}).`
      );
      await loadTaughtList(selectedSampleId);
      await loadVideoFrame(selectedSampleId, currentFrameIdx, selectedSample?.primary_label || 'handgun');
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Undo failed');
    } finally {
      setUndoingFill(false);
    }
  };

  const handleFillFromPrevious = async () => {
    if (selectedSampleId === null || !prevSavedFrame) return;
    setFillingGap(true);
    setError('');
    try {
      const res = await apiFetch<{ saved_count: number }>(
        `/api/trainer/samples/${selectedSampleId}/frames/apply-range`,
        {
          method: 'POST',
          body: JSON.stringify({
            start_frame: prevSavedFrame.frame_idx + 1,
            end_frame: currentFrameIdx,
            step: 1,
            note: prevSavedFrame.note || '',
            labels: prevSavedFrame.labels?.length ? prevSavedFrame.labels : [prevSavedFrame.label],
            boxes: prevSavedFrame.approved_boxes || [],
            is_negative: prevSavedFrame.is_negative,
            include_in_memory: prevSavedFrame.include_in_memory,
            skip_existing: false,
          }),
        }
      );
      setNoteText(prevSavedFrame.note || '');
      setSelectedLabels(prevSavedFrame.labels?.length ? prevSavedFrame.labels : [prevSavedFrame.label]);
      setBoxes(prevSavedFrame.approved_boxes || []);
      setFrameNeg(prevSavedFrame.is_negative);
      setSaveState('saved');
      setNotice(
        `Filled ${res.saved_count} frame(s) from #${prevSavedFrame.frame_idx} → #${currentFrameIdx} with "${(prevSavedFrame.labels || [prevSavedFrame.label]).join(', ')}".`
      );
      await loadTaughtList(selectedSampleId);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Fill between frames failed');
    } finally {
      setFillingGap(false);
    }
  };

  const handleTrackAndLearn = async (boxIndex = 0) => {
    if (selectedSampleId === null || !selectedSample || selectedSample.media_type !== 'video') return;
    const targetBox = boxes[boxIndex];
    if (!targetBox) {
      setError('Place/draw a bounding box on the object first, then click Track & Learn.');
      return;
    }
    setIsPlaying(false);
    setTracking(true);
    setError('');
    try {
      const res = await apiFetch<{
        tracker_used: string;
        start_frame: number;
        last_frame: number;
        lost_at_frame: number | null;
        tracked_count: number;
        reacquired_count?: number;
        snapped_count?: number;
      }>(`/api/trainer/samples/${selectedSampleId}/track-and-learn`, {
        method: 'POST',
        body: JSON.stringify({
          start_frame: currentFrameIdx,
          end_frame: Math.max(currentFrameIdx, Math.min(maxFrame, trackEndFrame)),
          box: targetBox,
          label: targetBox.label || selectedLabels[0] || 'object',
          labels: selectedLabels,
          note: noteText,
          include_in_memory: frameMemory,
          tracker_type: trackerType,
          step: trackStep,
          refine_with_detector: refineWithDetector,
        }),
      });
      setSaveState('saved');
      const extras: string[] = [];
      if ((res.reacquired_count ?? 0) > 0) extras.push(`${res.reacquired_count} re-acquired`);
      if ((res.snapped_count ?? 0) > 0) extras.push(`${res.snapped_count} detector-snapped`);
      const lostMsg = res.lost_at_frame !== null ? ` · lost at #${res.lost_at_frame}` : '';
      const extraMsg = extras.length ? ` (${extras.join(', ')})` : '';
      setNotice(
        `Tracked "${targetBox.label}" across ${res.tracked_count} frame(s) (#${res.start_frame} → #${res.last_frame}) with ${res.tracker_used.toUpperCase()}${extraMsg}${lostMsg}.`
      );
      await loadTaughtList(selectedSampleId);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Tracking failed');
    } finally {
      setTracking(false);
    }
  };

  const handleInterpolateBoxes = async () => {
    if (selectedSampleId === null || !prevSavedFrame || !prevSavedFrame.approved_boxes?.length || !boxes.length) return;
    setIsPlaying(false);
    setInterpolating(true);
    setError('');
    try {
      const startBox = prevSavedFrame.approved_boxes[0];
      const endBox = boxes[0];
      const res = await apiFetch<{ start_frame: number; end_frame: number; interpolated_count: number }>(
        `/api/trainer/samples/${selectedSampleId}/interpolate-boxes`,
        {
          method: 'POST',
          body: JSON.stringify({
            start_frame: prevSavedFrame.frame_idx,
            end_frame: currentFrameIdx,
            start_box: startBox,
            end_box: endBox,
            label: endBox.label || startBox.label || selectedLabels[0] || 'object',
            labels: selectedLabels,
            note: noteText || prevSavedFrame.note || '',
            include_in_memory: frameMemory,
          }),
        }
      );
      setSaveState('saved');
      setNotice(
        `Smoothly interpolated ${res.interpolated_count} frame(s) (#${res.start_frame} → #${res.end_frame}) with zero drift.`
      );
      await loadTaughtList(selectedSampleId);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Interpolation failed');
    } finally {
      setInterpolating(false);
    }
  };

  const handleApplyRange = async () => {
    if (selectedSampleId === null) return;
    setError('');
    try {
      const res = await apiFetch<{ saved_count: number }>(
        `/api/trainer/samples/${selectedSampleId}/frames/apply-range`,
        {
          method: 'POST',
          body: JSON.stringify({
            start_frame: rangeStart,
            end_frame: rangeEnd,
            step: rangeStep,
            note: noteText,
            labels: selectedLabels,
            boxes,
            is_negative: frameNeg,
            include_in_memory: frameMemory,
          }),
        }
      );
      setSaveState('saved');
      setNotice(`Applied notes, labels & boxes to ${res.saved_count} frame(s) (#${rangeStart}–#${rangeEnd}, step ${rangeStep}).`);
      await loadTaughtList(selectedSampleId);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Apply to range failed');
    }
  };

  const handleDeleteFrame = async () => {
    if (selectedSampleId === null) return;
    setError('');
    try {
      await apiFetch(`/api/trainer/samples/${selectedSampleId}/frames/${currentFrameIdx}`, { method: 'DELETE' });
      setNoteText('');
      setBoxes([]);
      setSaveState('idle');
      setNotice(`Removed saved note for frame #${currentFrameIdx}.`);
      await loadTaughtList(selectedSampleId);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Nothing saved for this frame');
    }
  };

  const handleDeleteSample = async (id: number) => {
    try {
      await apiFetch(`/api/trainer/samples/${id}`, { method: 'DELETE' });
      if (selectedSampleId === id) {
        setSelectedSampleId(null);
        setFrameData(null);
        setTaughtList([]);
      }
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Delete failed');
    }
  };

  const getRelPt = (e: ReactMouseEvent<HTMLDivElement>) => {
    const r = canvasRef.current?.getBoundingClientRect();
    if (!r) return null;
    return {
      x: Math.max(0, Math.min(1, (e.clientX - r.left) / Math.max(1, r.width))),
      y: Math.max(0, Math.min(1, (e.clientY - r.top) / Math.max(1, r.height))),
    };
  };

  const handleCanvasDown = (e: ReactMouseEvent<HTMLDivElement>) => {
    if (!canEdit || frameNeg) return;
    const pt = getRelPt(e);
    if (pt) {
      setDragStart(pt);
      setDragCurr(pt);
    }
  };
  const handleCanvasMove = (e: ReactMouseEvent<HTMLDivElement>) => {
    if (!dragStart) return;
    const pt = getRelPt(e);
    if (pt) setDragCurr(pt);
  };
  const handleCanvasUp = () => {
    if (dragStart && dragCurr) {
      const x1 = Math.min(dragStart.x, dragCurr.x);
      const y1 = Math.min(dragStart.y, dragCurr.y);
      const x2 = Math.max(dragStart.x, dragCurr.x);
      const y2 = Math.max(dragStart.y, dragCurr.y);
      if (x2 - x1 >= 0.02 && y2 - y1 >= 0.02) {
        setBoxes((prev) => [
          ...prev,
          {
            label: selectedLabels[0] || 'object',
            x1: Number(x1.toFixed(4)),
            y1: Number(y1.toFixed(4)),
            x2: Number(x2.toFixed(4)),
            y2: Number(y2.toFixed(4)),
            source: 'human',
          },
        ]);
        markDirty();
      }
    }
    setDragStart(null);
    setDragCurr(null);
  };

  const toggleLabelChip = (lbl: string) => {
    markDirty();
    setSelectedLabels((prev) => {
      if (prev.includes(lbl)) {
        const next = prev.filter((x) => x !== lbl);
        return next.length ? next : ['normal'];
      }
      return [...prev, lbl];
    });
  };

  const handleJumpSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!selectedSample) return;
    const parsed = parseInt(jumpInput, 10);
    if (Number.isFinite(parsed)) {
      loadVideoFrame(selectedSample.id, Math.max(0, Math.min(maxFrame, parsed)), selectedSample.primary_label);
    }
  };

  const handleRunTest = async (e: FormEvent) => {
    e.preventDefault();
    if (!testFile) return;
    setTesting(true);
    setError('');
    setTestResult(null);
    try {
      const form = new FormData();
      form.append('file', testFile);
      const res = await apiFetch<TestResult>(
        `/api/trainer/test?use_gemini=${testUseGemini}`,
        { method: 'POST', body: form }
      );
      setTestResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Test failed');
    } finally {
      setTesting(false);
    }
  };

  const handleBuildDataset = async () => {
    setBuildingDs(true);
    setError('');
    try {
      const meta = await apiFetch<{
        dataset_version: string;
        train_frames: number;
        val_frames: number;
        negatives_count: number;
        overlap_videos: number[];
      }>('/api/trainer/dataset/build', {
        method: 'POST',
        body: JSON.stringify({ task_type: trainTask }),
      });
      setDatasetInfo(meta);
      setNotice(`Dataset ${meta.dataset_version} built with zero video overlap.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Dataset build failed');
    } finally {
      setBuildingDs(false);
    }
  };

  const handleStartTrain = async () => {
    setStartingTrain(true);
    setError('');
    try {
      const job = await apiFetch<TrainingJob>('/api/trainer/train', {
        method: 'POST',
        body: JSON.stringify({ task_type: trainTask, epochs }),
      });
      setJobs((prev) => [job, ...prev]);
      setNotice(`Training job ${job.job_id} started.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Training failed to start');
    } finally {
      setStartingTrain(false);
    }
  };

  const handleCompare = async (id: number) => {
    try {
      const comp = await apiFetch<ModelComparison>(`/api/trainer/models/${id}/compare`, { method: 'POST' });
      setNotice(comp.note);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Comparison failed');
    }
  };

  const handleActivate = async (id: number) => {
    try {
      const ver = await apiFetch<TrainerModel>(`/api/trainer/models/${id}/activate`, {
        method: 'POST',
        body: JSON.stringify({ user_approved: true }),
      });
      setNotice(`Activated model ${ver.version_tag}.`);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Activation refused');
    }
  };

  const handleRollback = async (id: number) => {
    try {
      const ver = await apiFetch<TrainerModel>(`/api/trainer/models/${id}/rollback`, { method: 'POST' });
      setNotice(`Rolled back active model to ${ver.version_tag}.`);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Rollback failed');
    }
  };

  if (loading) return <LoadingState label="Loading Model Trainer studio…" />;

  const classEntries = Object.entries(stats?.examples_per_class || {});
  const maxClassCount = Math.max(10, ...classEntries.map(([, c]) => c));

  return (
    <div className="space-y-6">
      {/* Studio Header + Segmented Navigation */}
      <header className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between border-b border-line pb-5">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="font-display text-[32px] font-semibold text-ink leading-tight">Model Trainer</h1>
            <Badge tone="accent">Studio</Badge>
          </div>
          <p className="text-[14px] text-muted max-w-2xl">
            Teach videos frame by frame with autosaved notes, labels, and bounding boxes. Verify exact copies, trimmed copies, or unseen videos honestly.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {stats?.gemini_quota && (
            <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-lg bg-card border border-line text-[12px] text-muted card-shadow">
              <Sparkles className="w-3.5 h-3.5 text-accent" />
              <span>Gemini left:</span>
              <span className="font-mono font-semibold text-ink">
                {stats.gemini_quota.remaining_calls}/{stats.gemini_quota.daily_limit}
              </span>
            </div>
          )}

          {/* Segmented Tab Bar */}
          <div className="inline-flex p-1 rounded-xl bg-sidebar border border-line card-shadow">
            {[
              { id: 'teach' as const, label: 'Teach', icon: Layers, count: samples.length },
              { id: 'test' as const, label: 'Test', icon: FlaskConical, count: null },
              { id: 'train' as const, label: 'Train', icon: Brain, count: models.length },
            ].map((item) => {
              const active = tab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setTab(item.id)}
                  className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-[13px] font-medium ui-transition cursor-pointer ${
                    active
                      ? 'bg-card text-accent border border-line card-shadow'
                      : 'text-muted hover:text-ink border border-transparent'
                  }`}
                >
                  <item.icon className="w-3.5 h-3.5" />
                  <span>{item.label}</span>
                  {item.count !== null && item.count > 0 && (
                    <span className={`px-1.5 py-0.2 rounded-full text-[11px] font-mono ${active ? 'bg-accent-soft text-accent' : 'bg-subtle text-muted'}`}>
                      {item.count}
                    </span>
                  )}
                </button>
              );
            })}
          </div>
        </div>
      </header>

      {/* Alerts / Dismissible Notice */}
      {error && <ErrorState message={error} onRetry={loadAll} />}
      {notice && (
        <div className="flex items-center justify-between gap-3 text-[13px] bg-low-soft border border-low/25 text-ink rounded-xl px-4 py-2.5 card-shadow">
          <div className="flex items-center gap-2">
            <CheckCircle2 className="w-4 h-4 text-low shrink-0" />
            <span>{notice}</span>
          </div>
          <button
            type="button"
            onClick={() => setNotice('')}
            aria-label="Dismiss notice"
            className="text-muted hover:text-ink cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      )}

      {/* ═══════════════════════ TEACH TAB ═══════════════════════ */}
      {tab === 'teach' && (
        <div className="space-y-5">
          {/* Library Toolbar */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2">
              {samples.length === 0 ? (
                <span className="text-[13px] text-muted">No videos in library yet — upload one to start teaching.</span>
              ) : (
                samples.map((s) => {
                  const active = selectedSampleId === s.id;
                  return (
                    <div
                      key={s.id}
                      className={`group inline-flex items-center gap-2 pl-3 pr-2 py-1.5 rounded-xl border text-[13px] ui-transition card-shadow ${
                        active
                          ? 'bg-card border-accent text-ink font-medium ring-1 ring-accent/20'
                          : 'bg-card/80 border-line text-muted hover:border-line-strong hover:text-ink'
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => openSampleForTeach(s)}
                        className="inline-flex items-center gap-2 cursor-pointer"
                      >
                        {s.media_type === 'video' ? (
                          <FileVideo className={`w-3.5 h-3.5 ${active ? 'text-accent' : 'text-muted'}`} />
                        ) : (
                          <FileImage className={`w-3.5 h-3.5 ${active ? 'text-accent' : 'text-muted'}`} />
                        )}
                        <span className="max-w-[180px] truncate">{s.filename}</span>
                        <Badge tone={s.approved_frames > 0 ? 'low' : 'neutral'}>{s.approved_frames}</Badge>
                      </button>
                      {canEdit && (
                        <button
                          type="button"
                          onClick={() => handleDeleteSample(s.id)}
                          aria-label={`Delete ${s.filename}`}
                          className="p-0.5 rounded text-muted/70 hover:text-critical ui-transition cursor-pointer"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      )}
                    </div>
                  );
                })
              )}
            </div>

            {canEdit && (
              <Button
                variant={showUpload ? 'secondary' : 'primary'}
                size="sm"
                onClick={() => setShowUpload((v) => !v)}
              >
                {showUpload ? <X className="w-4 h-4" /> : <Plus className="w-4 h-4" />}
                {showUpload ? 'Hide upload' : 'Upload video'}
              </Button>
            )}
          </div>

          {/* Collapsible Upload Card */}
          {canEdit && showUpload && (
            <Card padding="lg" className="border-dashed border-line-strong bg-subtle/40">
              <CardHeader
                title="Add a video or image to teach"
                subtitle="Saved permanently in SQLite linked to its SHA-256 hash so exact and trimmed copies match later"
              />
              <form onSubmit={handleUpload} className="space-y-4">
                <div className="grid md:grid-cols-12 gap-3.5 items-end">
                  <div className="md:col-span-4">
                    <label className="block text-[12px] font-medium text-ink mb-1">Media file</label>
                    <label className="flex items-center justify-between gap-2 px-3 py-2 rounded-lg border border-line bg-card hover:border-accent/50 ui-transition cursor-pointer text-[13px]">
                      <span className="truncate text-ink">
                        {uploadFile ? `${uploadFile.name} (${fmtFileSize(uploadFile.size)})` : 'Choose MP4, MOV, AVI, JPG, PNG…'}
                      </span>
                      <Upload className="w-4 h-4 text-accent shrink-0" />
                      <input
                        type="file"
                        accept="video/*,image/*"
                        onChange={(e: ChangeEvent<HTMLInputElement>) => setUploadFile(e.target.files?.[0] || null)}
                        className="hidden"
                      />
                    </label>
                  </div>
                  <div className="md:col-span-2">
                    <label className="block text-[12px] font-medium text-ink mb-1">Task</label>
                    <select
                      value={taskType}
                      onChange={(e) => {
                        const v = e.target.value as 'weapon' | 'action' | 'negative';
                        setTaskType(v);
                        if (v === 'negative') setIsNegative(true);
                      }}
                      className="w-full bg-card border border-line rounded-lg px-2.5 py-2 text-[13px] text-ink"
                    >
                      <option value="weapon">Weapon</option>
                      <option value="action">Action</option>
                      <option value="negative">Negative</option>
                    </select>
                  </div>
                  <div className="md:col-span-2">
                    <label className="block text-[12px] font-medium text-ink mb-1">Main label</label>
                    <input
                      value={primaryLabel}
                      onChange={(e) => setPrimaryLabel(e.target.value)}
                      disabled={isNegative || taskType === 'negative'}
                      placeholder="handgun"
                      className="w-full bg-card border border-line rounded-lg px-3 py-2 text-[13px] text-ink"
                    />
                  </div>
                  <div className="md:col-span-4">
                    <label className="block text-[12px] font-medium text-ink mb-1">Overall details</label>
                    <input
                      value={description}
                      onChange={(e) => setDescription(e.target.value)}
                      placeholder="Brief summary of what happens in this clip…"
                      className="w-full bg-card border border-line rounded-lg px-3 py-2 text-[13px] text-ink"
                    />
                  </div>
                </div>
                <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
                  <Toggle label="Mark entire clip as negative (no weapon / normal)" checked={isNegative} onChange={setIsNegative} />
                  <Button type="submit" variant="primary" size="sm" disabled={uploading || !uploadFile}>
                    <Upload className="w-4 h-4" />
                    {uploading ? 'Uploading…' : 'Upload & start teaching'}
                  </Button>
                </div>
              </form>
            </Card>
          )}

          {/* Frame-by-Frame Teaching Studio */}
          {!selectedSample || !frameData ? (
            samples.length > 0 && (
              <Card padding="lg" className="text-center py-14 space-y-2">
                <Layers className="w-8 h-8 text-muted mx-auto opacity-60" />
                <p className="text-[15px] font-medium text-ink">Select a video above to open the frame studio</p>
                <p className="text-[13px] text-muted">Step frame by frame, draw bounding boxes, and autosave notes with arrow keys.</p>
              </Card>
            )
          ) : (
            <div className="grid xl:grid-cols-12 gap-5 items-start">
              {/* LEFT: Cinema Frame Canvas + Timeline Transport */}
              <Card padding="none" className="xl:col-span-8 overflow-hidden">
                <div className="px-5 py-3 border-b border-line bg-subtle/40 flex flex-wrap items-center justify-between gap-2">
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="font-semibold text-ink text-[15px] truncate">{selectedSample.filename}</span>
                      <Badge tone={selectedSample.is_negative ? 'neutral' : 'accent'}>{selectedSample.primary_label}</Badge>
                    </div>
                    <div className="text-[11.5px] font-mono text-muted mt-0.5">
                      SHA-256 {frameData.file_sha256.slice(0, 12)}… · {frameData.fps} FPS · {frameData.total_frames} frames
                    </div>
                  </div>
                  <div className="flex items-center gap-2 text-[11.5px] text-muted">
                    <span className="hidden sm:inline px-1.5 py-0.5 rounded bg-card border border-line font-mono">Space</span>
                    <span className="hidden sm:inline">play</span>
                    <span className="hidden sm:inline px-1.5 py-0.5 rounded bg-card border border-line font-mono">← / →</span>
                    <span className="hidden sm:inline">step</span>
                    <span className="hidden sm:inline px-1.5 py-0.5 rounded bg-card border border-line font-mono">⌘S</span>
                    <span className="hidden sm:inline">save</span>
                  </div>
                </div>

                {/* Interactive Drawing Stage */}
                <div className="bg-[#1A1917] p-3 sm:p-4 flex items-center justify-center">
                  <div
                    ref={canvasRef}
                    onMouseDown={handleCanvasDown}
                    onMouseMove={handleCanvasMove}
                    onMouseUp={handleCanvasUp}
                    onMouseLeave={handleCanvasUp}
                    className={`relative select-none w-full max-w-[960px] rounded-lg overflow-hidden ring-1 ring-white/10 ${
                      canEdit && !frameNeg ? 'cursor-crosshair' : 'cursor-default'
                    }`}
                  >
                    <img
                      src={frameData.image_data_url}
                      alt={`Frame ${frameData.frame_idx}`}
                      draggable={false}
                      className="w-full h-auto block"
                    />

                    {/* Subtle corner HUD */}
                    <div className="absolute top-2.5 left-2.5 px-2.5 py-1 rounded-md bg-black/65 backdrop-blur-sm text-white text-[11.5px] font-mono pointer-events-none">
                      #{frameData.frame_idx} / {maxFrame} · {fmtTime(frameData.time_s)}
                    </div>
                    {canEdit && !frameNeg && (
                      <div className="absolute bottom-2.5 right-2.5 px-2 py-0.5 rounded-md bg-black/60 text-white/85 text-[11px] pointer-events-none">
                        Drag to draw box
                      </div>
                    )}

                    <svg className="absolute inset-0 w-full h-full pointer-events-none" viewBox="0 0 100 100" preserveAspectRatio="none">
                      {!frameNeg && boxes.map((b, i) => {
                        const col = b.source === 'auto' ? '#F59E0B' : BOX_COLORS[i % BOX_COLORS.length];
                        const isHi = hoveredBoxIdx === i;
                        return (
                          <g key={i}>
                            <rect
                              x={b.x1 * 100}
                              y={b.y1 * 100}
                              width={(b.x2 - b.x1) * 100}
                              height={(b.y2 - b.y1) * 100}
                              fill={isHi ? `${col}38` : `${col}1E`}
                              stroke={col}
                              strokeWidth={isHi ? '0.9' : '0.55'}
                              strokeDasharray={b.source === 'auto' ? '1.6 0.9' : undefined}
                            />
                            <text
                              x={b.x1 * 100 + 0.7}
                              y={Math.max(3.2, b.y1 * 100 - 0.9)}
                              fill="#FFFFFF"
                              fontSize="2.9"
                              fontWeight="600"
                              style={{ paintOrder: 'stroke', stroke: '#111111', strokeWidth: '0.6px' }}
                            >
                              {b.source === 'auto' ? `${b.label} (auto)` : b.label}
                            </text>
                          </g>
                        );
                      })}
                      {dragStart && dragCurr && (
                        <rect
                          x={Math.min(dragStart.x, dragCurr.x) * 100}
                          y={Math.min(dragStart.y, dragCurr.y) * 100}
                          width={Math.abs(dragCurr.x - dragStart.x) * 100}
                          height={Math.abs(dragCurr.y - dragStart.y) * 100}
                          fill="rgba(56, 189, 248, 0.2)"
                          stroke="#38BDF8"
                          strokeWidth="0.65"
                          strokeDasharray="1.5 1"
                        />
                      )}
                    </svg>
                  </div>
                </div>

                {/* Upgraded Studio Timeline Scrubber */}
                <div className="px-5 pt-4 pb-3.5 border-t border-line bg-card space-y-3">
                  <div className="flex items-center justify-between text-[11.5px] font-mono text-muted">
                    <span className="inline-flex items-center gap-1.5 text-ink font-medium">
                      <span className="w-1.5 h-1.5 rounded-full bg-accent" />
                      {fmtTime(frameData.time_s)}
                      <span className="text-muted font-normal">· frame #{frameData.frame_idx}</span>
                    </span>
                    <span>
                      {fmtTime(maxFrame / Math.max(1, frameData.fps || 30))} · {frameData.total_frames} frames
                    </span>
                  </div>

                  <div
                    className="relative h-7 flex items-center select-none"
                    onMouseMove={(e) => {
                      if (maxFrame <= 0) return;
                      const rect = e.currentTarget.getBoundingClientRect();
                      const pct = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
                      const fi = Math.round(pct * maxFrame);
                      setScrubHover({
                        pct: pct * 100,
                        frameIdx: fi,
                        timeS: fi / Math.max(1, frameData.fps || 30),
                      });
                    }}
                    onMouseLeave={() => setScrubHover(null)}
                  >
                    {/* Floating hover preview tooltip */}
                    {scrubHover && (
                      <div
                        className="pointer-events-none absolute -top-7 -translate-x-1/2 px-2 py-0.5 rounded-md bg-ink text-page text-[10.5px] font-mono whitespace-nowrap shadow-md z-20"
                        style={{ left: `${Math.max(5, Math.min(95, scrubHover.pct))}%` }}
                      >
                        #{scrubHover.frameIdx} · {fmtTime(scrubHover.timeS)}
                      </div>
                    )}

                    {/* Track background */}
                    <div className="pointer-events-none absolute inset-x-0 h-2 rounded-full bg-subtle border border-line overflow-hidden shadow-inner">
                      {/* Filled terracotta progress */}
                      <div
                        className="h-full rounded-full bg-gradient-to-r from-accent/80 to-accent transition-[width] duration-75"
                        style={{ width: `${maxFrame > 0 ? Math.max(0, Math.min(100, (currentFrameIdx / maxFrame) * 100)) : 0}%` }}
                      />
                    </div>

                    {/* Hover crosshair line */}
                    {scrubHover && (
                      <div
                        className="pointer-events-none absolute top-1 bottom-1 w-px bg-ink/30 z-10"
                        style={{ left: `${scrubHover.pct}%` }}
                      />
                    )}

                    {/* Taught-frame tick markers on the track (lighter green for auto-filled frames) */}
                    {maxFrame > 0 && taughtList.map((tf) => {
                      const pct = Math.max(0, Math.min(100, (tf.frame_idx / maxFrame) * 100));
                      const isAutoFill = tf.suggestion_source === 'auto_fill';
                      return (
                        <button
                          key={tf.id}
                          type="button"
                          title={`${isAutoFill ? 'Auto-filled' : 'Saved'} frame #${tf.frame_idx} (${tf.labels.join(', ')})`}
                          onClick={() => loadVideoFrame(selectedSample.id, tf.frame_idx, selectedSample.primary_label)}
                          style={{ left: `${pct}%` }}
                          className={`absolute top-1/2 -translate-x-1/2 -translate-y-1/2 w-1.5 h-3.5 rounded-full z-10 cursor-pointer ring-1 ring-white/80 transition-transform hover:scale-125 ${
                            tf.is_negative
                              ? 'bg-muted'
                              : isAutoFill
                              ? 'bg-[#86B898]'
                              : 'bg-low'
                          }`}
                        />
                      );
                    })}

                    {/* Native accessible range slider overlay */}
                    <input
                      type="range"
                      aria-label="Frame timeline scrubber"
                      min={0}
                      max={maxFrame}
                      value={currentFrameIdx}
                      onChange={(e) => loadVideoFrame(selectedSample.id, Number(e.target.value), selectedSample.primary_label)}
                      className="studio-scrubber relative z-20"
                    />
                  </div>

                  {/* Transport Buttons */}
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-1.5">
                      {selectedSample.media_type === 'video' && (
                        <>
                          <Button
                            size="sm"
                            variant="primary"
                            onClick={() => {
                              setIsPlaying((p) => {
                                if (!p && currentFrameIdx >= maxFrame) {
                                  loadVideoFrame(selectedSample.id, 0, selectedSample.primary_label);
                                }
                                return !p;
                              });
                            }}
                            title="Play / Pause (Space)"
                          >
                            {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
                            {isPlaying ? 'Pause' : 'Play'}
                          </Button>
                          <select
                            aria-label="Playback speed"
                            value={playSpeed}
                            onChange={(e) => setPlaySpeed(Number(e.target.value) as 0.5 | 1 | 2)}
                            className="bg-page border border-line rounded-md px-2 py-1 text-[12px] font-mono text-ink cursor-pointer"
                          >
                            <option value={0.5}>0.5×</option>
                            <option value={1}>1×</option>
                            <option value={2}>2×</option>
                          </select>
                        </>
                      )}
                      <Button size="sm" variant="secondary" onClick={() => { setIsPlaying(false); loadVideoFrame(selectedSample.id, Math.max(0, currentFrameIdx - 5), selectedSample.primary_label); }} disabled={currentFrameIdx <= 0} title="Back 5 frames (Shift+←)">
                        <ChevronsLeft className="w-4 h-4" />
                      </Button>
                      <Button size="sm" variant="secondary" onClick={() => { setIsPlaying(false); loadVideoFrame(selectedSample.id, currentFrameIdx - 1, selectedSample.primary_label); }} disabled={currentFrameIdx <= 0}>
                        <ChevronLeft className="w-4 h-4" /> Prev
                      </Button>
                      <Button size="sm" variant="secondary" onClick={() => { setIsPlaying(false); loadVideoFrame(selectedSample.id, currentFrameIdx + 1, selectedSample.primary_label); }} disabled={currentFrameIdx >= maxFrame}>
                        Next <ChevronRight className="w-4 h-4" />
                      </Button>
                      <Button size="sm" variant="secondary" onClick={() => { setIsPlaying(false); loadVideoFrame(selectedSample.id, Math.min(maxFrame, currentFrameIdx + 5), selectedSample.primary_label); }} disabled={currentFrameIdx >= maxFrame} title="Forward 5 frames (Shift+→)">
                        <ChevronsRight className="w-4 h-4" />
                      </Button>
                    </div>

                    <form onSubmit={handleJumpSubmit} className="flex items-center gap-1.5 text-[12px] text-muted">
                      <span>Jump to</span>
                      <input
                        type="number"
                        min={0}
                        max={maxFrame}
                        value={jumpInput}
                        onChange={(e) => setJumpInput(e.target.value)}
                        className="w-16 bg-page border border-line rounded-md px-2 py-1 text-[12px] font-mono text-ink"
                      />
                      <Button size="sm" variant="secondary" type="submit">Go</Button>
                    </form>
                  </div>

                  {/* Fill Between Frames confirmation prompt ("Apply 'punching' to all frames 2 to 9?") */}
                  {canEdit && fillPrompt && (
                    <div className="px-3.5 py-3 rounded-xl bg-accent-soft border border-accent/35 space-y-2.5">
                      <div className="flex flex-wrap items-center justify-between gap-2.5">
                        <div className="text-[13px] font-medium text-ink">
                          Apply <span className="font-semibold text-accent">&apos;{fillPrompt.labels.join(', ')}&apos;</span> to all frames{' '}
                          <span className="font-mono font-semibold">{fillPrompt.innerStart}</span> to{' '}
                          <span className="font-mono font-semibold">{fillPrompt.innerEnd}</span>?
                          <span className="text-muted font-normal ml-1.5">({fillPrompt.gapCount} frame(s), step 1)</span>
                        </div>
                        <div className="flex items-center gap-2">
                          <Button
                            size="sm"
                            variant="secondary"
                            onClick={() => setFillPrompt(null)}
                            disabled={fillingGap}
                          >
                            Cancel
                          </Button>
                          {fillPrompt.conflictFrames && fillPrompt.conflictFrames.length > 0 ? (
                            <Button
                              size="sm"
                              variant="primary"
                              onClick={() => handleConfirmFillBetween(true)}
                              disabled={fillingGap}
                            >
                              {fillingGap ? 'Applying…' : 'Overwrite & Apply'}
                            </Button>
                          ) : (
                            <Button
                              size="sm"
                              variant="primary"
                              onClick={() => handleConfirmFillBetween(false)}
                              disabled={fillingGap}
                            >
                              {fillingGap ? 'Applying…' : 'Apply'}
                            </Button>
                          )}
                        </div>
                      </div>

                      {fillPrompt.overLimit && (
                        <div className="flex items-center gap-2 text-[12px] text-high bg-high-soft border border-high/30 rounded-lg px-2.5 py-1.5">
                          <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                          <span>
                            Warning: Large gap ({fillPrompt.gapCount} frames, over 100). Applying will save every frame in between in one operation.
                          </span>
                        </div>
                      )}

                      {fillPrompt.conflictFrames && fillPrompt.conflictFrames.length > 0 && (
                        <div className="flex items-start gap-2 text-[12px] text-critical bg-critical-soft border border-critical/30 rounded-lg px-2.5 py-1.5">
                          <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                          <span>
                            Frame(s) #{fillPrompt.conflictFrames.join(', #')} already have labels you added yourself. Click{' '}
                            <strong>Overwrite &amp; Apply</strong> only if you want to replace them.
                          </span>
                        </div>
                      )}
                    </div>
                  )}

                  {/* One-click Fill Gap between previous saved frame and current frame */}
                  {canEdit && !fillPrompt && prevSavedFrame && gapFrameCount > 0 && (
                    <div className="flex flex-wrap items-center justify-between gap-2.5 px-3.5 py-2.5 rounded-xl bg-accent-soft/60 border border-accent/20">
                      <div className="text-[12.5px] text-ink">
                        <span className="font-semibold">Gap detected:</span>{' '}
                        <span className="font-mono">{gapFrameCount}</span> frame(s) between{' '}
                        <span className="font-mono font-semibold">#{prevSavedFrame.frame_idx}</span>{' '}
                        <Badge tone="accent">{(prevSavedFrame.labels || [prevSavedFrame.label]).join(', ')}</Badge>{' '}
                        and <span className="font-mono font-semibold">#{currentFrameIdx}</span>.
                      </div>
                      <Button
                        size="sm"
                        variant="secondary"
                        onClick={handleFillFromPrevious}
                        disabled={fillingGap}
                      >
                        <Layers className="w-3.5 h-3.5" />
                        {fillingGap
                          ? 'Filling…'
                          : `Fill #${prevSavedFrame.frame_idx} → #${currentFrameIdx}`}
                      </Button>
                    </div>
                  )}
                </div>

                {/* Taught Timeline Strip */}
                <div className="px-5 py-3 border-t border-line bg-subtle/40 space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-[12px]">
                    <div className="flex flex-wrap items-center gap-2.5">
                      <span className="font-medium text-ink">Saved frames ({taughtList.length})</span>
                      <span className="text-muted text-[11.5px]">Green = manual · Light green = auto-filled · Gray = negative</span>
                    </div>
                    {canEdit && latestFillBatch && (
                      <Button
                        size="sm"
                        variant="secondary"
                        onClick={handleUndoLastFill}
                        disabled={undoingFill}
                      >
                        <RotateCcw className="w-3.5 h-3.5" />
                        {undoingFill
                          ? 'Undoing…'
                          : `Undo fill (#${latestFillBatch.start_frame}–#${latestFillBatch.end_frame})`}
                      </Button>
                    )}
                  </div>
                  {taughtList.length === 0 ? (
                    <p className="text-[12px] text-muted">Start typing a note or drawing a box — frames autosave automatically.</p>
                  ) : (
                    <div className="flex flex-wrap gap-1.5 max-h-24 overflow-y-auto">
                      {taughtList.map((tf) => {
                        const isAutoFill = tf.suggestion_source === 'auto_fill';
                        return (
                          <button
                            key={tf.id}
                            type="button"
                            onClick={() => loadVideoFrame(selectedSample.id, tf.frame_idx, selectedSample.primary_label)}
                            className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-md text-[11.5px] font-mono border ui-transition cursor-pointer ${
                              tf.frame_idx === currentFrameIdx
                                ? 'border-accent bg-accent-soft text-accent font-semibold'
                                : isAutoFill
                                ? 'border-[#86B898]/60 bg-[#EBF5EE] text-ink/75 hover:border-low/60'
                                : 'border-line bg-card text-ink/85 hover:border-line-strong'
                            }`}
                          >
                            <span className={`w-1.5 h-1.5 rounded-full ${tf.is_negative ? 'bg-muted' : isAutoFill ? 'bg-[#86B898]' : 'bg-low'}`} />
                            #{tf.frame_idx} ({tf.time_s.toFixed(1)}s)
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>
              </Card>

              {/* RIGHT: Teaching Inspector Panel */}
              <Card padding="md" className="xl:col-span-4 space-y-4">
                <div className="flex items-center justify-between border-b border-line pb-3">
                  <div>
                    <h2 className="text-[15px] font-semibold text-ink">Frame #{frameData.frame_idx}</h2>
                    <div className="text-[12px] text-muted font-mono">{fmtTime(frameData.time_s)}</div>
                  </div>
                  {saveState === 'saving' && <Badge tone="neutral">Saving…</Badge>}
                  {saveState === 'dirty' && <Badge tone="medium">Unsaved</Badge>}
                  {saveState === 'saved' && (
                    <Badge tone="low">
                      <CheckCircle2 className="w-3 h-3 mr-1" /> Saved
                    </Badge>
                  )}
                  {saveState === 'error' && <Badge tone="critical">Error</Badge>}
                </div>

                {/* Note */}
                <div>
                  <label className="block text-[12.5px] font-medium text-ink mb-1.5">What is happening?</label>
                  <textarea
                    rows={3}
                    value={noteText}
                    onChange={(e) => { setNoteText(e.target.value); markDirty(); }}
                    placeholder="Describe visible objects, hand position, or action…"
                    className="w-full bg-page border border-line rounded-lg px-3 py-2 text-[13px] text-ink focus:border-accent"
                  />
                </div>

                {/* Multi-label Selector */}
                <div className="space-y-2">
                  <div className="flex items-center gap-1.5 text-[12.5px] font-medium text-ink">
                    <Tag className="w-3.5 h-3.5 text-muted" />
                    <span>Labels ({selectedLabels.length})</span>
                  </div>

                  <div className="space-y-1.5">
                    <div className="text-[11px] uppercase tracking-wider text-muted">Weapons</div>
                    <div className="flex flex-wrap gap-1.5">
                      {WEAPON_LABELS.map((l) => {
                        const on = selectedLabels.includes(l);
                        return (
                          <button
                            key={l}
                            type="button"
                            onClick={() => toggleLabelChip(l)}
                            className={`px-2.5 py-0.5 rounded-full text-[11.5px] font-medium border ui-transition cursor-pointer ${
                              on
                                ? 'bg-accent text-white border-accent'
                                : 'bg-page border-line text-muted hover:text-ink hover:border-line-strong'
                            }`}
                          >
                            {l}
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  <div className="space-y-1.5">
                    <div className="text-[11px] uppercase tracking-wider text-muted">Actions / State</div>
                    <div className="flex flex-wrap gap-1.5">
                      {ACTION_LABELS.map((l) => {
                        const on = selectedLabels.includes(l);
                        return (
                          <button
                            key={l}
                            type="button"
                            onClick={() => toggleLabelChip(l)}
                            className={`px-2.5 py-0.5 rounded-full text-[11.5px] font-medium border ui-transition cursor-pointer ${
                              on
                                ? 'bg-low text-white border-low'
                                : 'bg-page border-line text-muted hover:text-ink hover:border-line-strong'
                            }`}
                          >
                            {l}
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  <div className="flex gap-1.5 pt-1">
                    <input
                      value={customLabel}
                      onChange={(e) => setCustomLabel(e.target.value)}
                      placeholder="Add custom label…"
                      className="flex-1 bg-page border border-line rounded-lg px-2.5 py-1 text-[12px]"
                    />
                    <Button
                      size="sm"
                      variant="secondary"
                      onClick={() => {
                        const c = customLabel.trim().toLowerCase();
                        if (c && !selectedLabels.includes(c)) {
                          setSelectedLabels((p) => [...p, c]);
                          markDirty();
                        }
                        setCustomLabel('');
                      }}
                    >
                      Add
                    </Button>
                  </div>
                </div>

                {/* Boxes */}
                <div className="space-y-2 border-t border-line pt-3">
                  <div className="text-[12.5px] font-medium text-ink">
                    Bounding boxes ({frameNeg ? 0 : boxes.length})
                  </div>
                  {frameNeg ? (
                    <p className="text-[12px] text-muted">Disabled while marked as negative frame.</p>
                  ) : boxes.length === 0 ? (
                    <p className="text-[12px] text-muted">Drag directly on the image to add a box.</p>
                  ) : (
                    <div className="space-y-1.5 max-h-40 overflow-y-auto">
                      {boxes.map((b, i) => {
                        const col = BOX_COLORS[i % BOX_COLORS.length];
                        return (
                          <div
                            key={i}
                            onMouseEnter={() => setHoveredBoxIdx(i)}
                            onMouseLeave={() => setHoveredBoxIdx(null)}
                            className="flex items-center gap-2 bg-subtle/60 border border-line rounded-lg px-2.5 py-1.5 text-[12px]"
                          >
                            <span className="w-2.5 h-2.5 rounded-full shrink-0" style={{ backgroundColor: col }} />
                            <input
                              value={b.label}
                              onChange={(e) => {
                                const v = e.target.value;
                                setBoxes((prev) => prev.map((x, idx) => (idx === i ? { ...x, label: v } : x)));
                                markDirty();
                              }}
                              className="w-24 bg-card border border-line rounded px-1.5 py-0.5 text-[12px]"
                            />
                            {b.source === 'auto' && (
                              <Badge tone="high">auto</Badge>
                            )}
                            {b.source?.startsWith('tracker') && (
                              <Badge tone="neutral">tracked</Badge>
                            )}
                            <span className="font-mono text-[10.5px] text-muted flex-1 truncate">
                              {b.x1.toFixed(2)},{b.y1.toFixed(2)} → {b.x2.toFixed(2)},{b.y2.toFixed(2)}
                            </span>
                            {canEdit && selectedSample?.media_type === 'video' && (
                              <button
                                type="button"
                                onClick={() => handleTrackAndLearn(i)}
                                disabled={tracking}
                                title="Track this box forward & learn"
                                className="text-accent hover:text-accent-hover cursor-pointer"
                                aria-label="Track this box"
                              >
                                <Target className="w-3.5 h-3.5" />
                              </button>
                            )}
                            <button
                              type="button"
                              onClick={() => { setBoxes((p) => p.filter((_, idx) => idx !== i)); markDirty(); }}
                              className="text-muted hover:text-critical cursor-pointer"
                              aria-label="Delete box"
                            >
                              <Trash2 className="w-3.5 h-3.5" />
                            </button>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>

                {/* Flags */}
                <div className="space-y-2 border-t border-line pt-3">
                  <Toggle label="Negative (no weapon / normal)" checked={frameNeg} onChange={(v) => { setFrameNeg(v); markDirty(); }} />
                  <Toggle label="Use as Gemini reference" checked={frameMemory} onChange={(v) => { setFrameMemory(v); markDirty(); }} />
                  <Toggle label="Auto-fill gap from previous saved frame" checked={autoFillGap} onChange={setAutoFillGap} />
                </div>

                {/* Actions */}
                {canEdit && (
                  <div className="space-y-3 border-t border-line pt-3">
                    <div className="grid grid-cols-3 gap-1.5">
                      <Button
                        size="sm"
                        variant="primary"
                        onClick={() => persistFrameNow(selectedSample.id, currentFrameIdx, {
                          note: noteText,
                          labels: selectedLabels,
                          boxes,
                          is_negative: frameNeg,
                          include_in_memory: frameMemory,
                        })}
                      >
                        <Save className="w-3.5 h-3.5" /> Save
                      </Button>
                      <Button size="sm" variant="secondary" onClick={handleCopyPrevious}>
                        <Copy className="w-3.5 h-3.5" /> Copy
                      </Button>
                      <Button size="sm" variant="secondary" onClick={handleDeleteFrame}>
                        <Trash2 className="w-3.5 h-3.5" /> Clear
                      </Button>
                    </div>

                    <div className="bg-subtle/70 border border-line rounded-xl p-3 space-y-2">
                      <div className="flex items-center justify-between text-[12px]">
                        <span className="font-medium text-ink flex items-center gap-1.5">
                          <Layers className="w-3.5 h-3.5 text-accent" /> Apply to range
                        </span>
                        <span className="font-mono text-muted text-[11px]">{rangeCount} frame(s)</span>
                      </div>
                      <div className="grid grid-cols-3 gap-2 text-[11.5px]">
                        <label className="space-y-0.5 text-muted">
                          <span>Start</span>
                          <input type="number" min={0} max={maxFrame} value={rangeStart} onChange={(e) => setRangeStart(Number(e.target.value))} className="w-full bg-card border border-line rounded-md px-2 py-1 font-mono text-ink" />
                        </label>
                        <label className="space-y-0.5 text-muted">
                          <span>End</span>
                          <input type="number" min={0} max={maxFrame} value={rangeEnd} onChange={(e) => setRangeEnd(Number(e.target.value))} className="w-full bg-card border border-line rounded-md px-2 py-1 font-mono text-ink" />
                        </label>
                        <label className="space-y-0.5 text-muted">
                          <span>Step</span>
                          <input type="number" min={1} max={120} value={rangeStep} onChange={(e) => setRangeStep(Number(e.target.value))} className="w-full bg-card border border-line rounded-md px-2 py-1 font-mono text-ink" />
                        </label>
                      </div>
                      <Button size="sm" variant="secondary" className="w-full" onClick={handleApplyRange}>
                        Apply note, labels &amp; boxes
                      </Button>
                    </div>

                    {/* Visual Object Tracker: place box -> track moving object -> save & learn */}
                    {selectedSample.media_type === 'video' && (
                      <div className="bg-accent-soft/60 border border-accent/25 rounded-xl p-3 space-y-2.5">
                        <div className="flex items-center justify-between text-[12px]">
                          <span className="font-semibold text-ink flex items-center gap-1.5">
                            <Target className="w-3.5 h-3.5 text-accent" /> Object Tracker (Track &amp; Learn)
                          </span>
                          <Badge tone="accent">{trackerType.toUpperCase()}</Badge>
                        </div>
                        <p className="text-[11.5px] text-muted leading-snug">
                          Draw a box on the object above, then click <strong>Track &amp; Learn</strong> to follow it across frames and save automatically.
                        </p>
                        <div className="grid grid-cols-3 gap-2 text-[11.5px]">
                          <label className="space-y-0.5 text-muted">
                            <span>Tracker</span>
                            <select
                              value={trackerType}
                              onChange={(e) => setTrackerType(e.target.value as 'csrt' | 'kcf')}
                              className="w-full bg-card border border-line rounded-md px-1.5 py-1 text-ink"
                            >
                              <option value="csrt">CSRT</option>
                              <option value="kcf">KCF</option>
                            </select>
                          </label>
                          <label className="space-y-0.5 text-muted">
                            <span>Until #</span>
                            <input
                              type="number"
                              min={currentFrameIdx}
                              max={maxFrame}
                              value={trackEndFrame}
                              onChange={(e) => setTrackEndFrame(Number(e.target.value))}
                              className="w-full bg-card border border-line rounded-md px-2 py-1 font-mono text-ink"
                            />
                          </label>
                          <label className="space-y-0.5 text-muted">
                            <span>Step</span>
                            <input
                              type="number"
                              min={1}
                              max={30}
                              value={trackStep}
                              onChange={(e) => setTrackStep(Number(e.target.value))}
                              className="w-full bg-card border border-line rounded-md px-2 py-1 font-mono text-ink"
                            />
                          </label>
                        </div>
                        <Toggle
                          label="Auto-snap box to local detector (reduces drift)"
                          checked={refineWithDetector}
                          onChange={setRefineWithDetector}
                        />
                        <div className="flex flex-col gap-1.5">
                          <Button
                            size="sm"
                            variant="primary"
                            className="w-full"
                            disabled={tracking || boxes.length === 0 || frameNeg}
                            onClick={() => handleTrackAndLearn(0)}
                          >
                            <Target className="w-3.5 h-3.5" />
                            {tracking ? 'Tracking object…' : 'Track & Learn'}
                          </Button>
                          {prevSavedFrame && prevSavedFrame.approved_boxes?.length > 0 && boxes.length > 0 && gapFrameCount > 0 && (
                            <Button
                              size="sm"
                              variant="secondary"
                              className="w-full"
                              disabled={interpolating || frameNeg}
                              onClick={handleInterpolateBoxes}
                            >
                              <Layers className="w-3.5 h-3.5" />
                              {interpolating
                                ? 'Interpolating…'
                                : `Interpolate #${prevSavedFrame.frame_idx} → #${currentFrameIdx} (perfect line)`}
                            </Button>
                          )}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </Card>
            </div>
          )}
        </div>
      )}

      {/* ═══════════════════════ TEST TAB ═══════════════════════ */}
      {tab === 'test' && (
        <div className="space-y-5">
          <Card padding="lg" className="space-y-4">
            <CardHeader
              title="Test any video or image"
              subtitle="Exact copies show your saved notes · Trimmed copies match by frame similarity · New videos run an AI estimate with your closest references"
            />
            <form onSubmit={handleRunTest} className="space-y-4">
              <label className="flex flex-col sm:flex-row items-center justify-between gap-3 p-5 rounded-xl border-2 border-dashed border-line-strong bg-subtle/40 hover:border-accent/60 ui-transition cursor-pointer">
                <div className="flex items-center gap-3 text-center sm:text-left">
                  <div className="w-10 h-10 rounded-xl bg-accent-soft border border-accent/25 flex items-center justify-center shrink-0">
                    <FlaskConical className="w-5 h-5 text-accent" />
                  </div>
                  <div>
                    <div className="text-[14px] font-medium text-ink">
                      {testFile ? testFile.name : 'Choose a video or image to test'}
                    </div>
                    <div className="text-[12px] text-muted">
                      {testFile ? `${fmtFileSize(testFile.size)} · Ready to run` : 'MP4, MOV, AVI, MKV, WEBM, JPG, PNG, WEBP'}
                    </div>
                  </div>
                </div>
                <span className="px-3 py-1.5 rounded-lg bg-card border border-line text-[13px] font-medium text-ink">
                  Browse file
                </span>
                <input
                  type="file"
                  accept="video/*,image/*"
                  onChange={(e: ChangeEvent<HTMLInputElement>) => setTestFile(e.target.files?.[0] || null)}
                  className="hidden"
                />
              </label>

              <div className="flex flex-wrap items-center justify-between gap-3">
                <Toggle label="Use Gemini for new unseen videos (uses shared quota)" checked={testUseGemini} onChange={setTestUseGemini} />
                <Button type="submit" variant="primary" disabled={testing || !testFile}>
                  <Play className="w-4 h-4" />
                  {testing ? 'Analyzing…' : 'Run test'}
                </Button>
              </div>
            </form>
          </Card>

          {testResult && (
            <Card padding="lg" className="space-y-5">
              {/* Distinct Result Mode Banner */}
              <div
                className={`rounded-xl border p-4 flex flex-wrap items-center justify-between gap-4 ${
                  testResult.mode === 'exact_hash_match'
                    ? 'bg-low-soft border-low/30'
                    : testResult.mode === 'similarity_match'
                    ? 'bg-high-soft border-high/30'
                    : 'bg-accent-soft border-accent/30'
                }`}
              >
                <div className="space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <ShieldCheck className="w-4 h-4 text-ink" />
                    <span className="font-semibold text-[15px] text-ink">{testResult.source_label}</span>
                    {!testResult.is_fresh_detection && (
                      <Badge tone="neutral">Not a fresh detection</Badge>
                    )}
                  </div>
                  <div className="text-[12.5px] text-muted font-mono">
                    {testResult.filename} · Gemini: {testResult.gemini_status}
                  </div>
                </div>

                <div className="min-w-[160px] space-y-1">
                  <div className="flex items-center justify-between text-[12px]">
                    <span className="text-muted">Similarity / match</span>
                    <span className="font-mono font-semibold text-ink">{(testResult.match_score * 100).toFixed(1)}%</span>
                  </div>
                  <div className="h-2 rounded-full bg-card/80 overflow-hidden border border-line">
                    <div
                      className={`h-full ${testResult.mode === 'exact_hash_match' ? 'bg-low' : testResult.mode === 'similarity_match' ? 'bg-high' : 'bg-accent'}`}
                      style={{ width: `${Math.min(100, Math.round(testResult.match_score * 100))}%` }}
                    />
                  </div>
                </div>
              </div>

              {testResult.mode !== 'ai_estimate' ? (
                <div className="space-y-4">
                  {testResult.overall_details && (
                    <div className="bg-subtle/60 border border-line rounded-xl px-4 py-3 text-[13.5px] text-ink">
                      <span className="font-semibold">Overall saved details:</span> {testResult.overall_details}
                    </div>
                  )}
                  <div className="grid md:grid-cols-2 gap-3">
                    {testResult.entries.map((en, i) => (
                      <div key={i} className="flex items-start gap-3 border border-line rounded-xl p-3 bg-card card-shadow">
                        {en.image_data_url && (
                          <img src={en.image_data_url} alt={`Matched frame ${i}`} className="w-24 h-16 object-cover rounded-lg border border-line shrink-0" />
                        )}
                        <div className="min-w-0 flex-1 space-y-1">
                          <div className="flex flex-wrap items-center justify-between gap-1 text-[12px] font-mono">
                            <span className="font-semibold text-ink">
                              {testResult.mode === 'exact_hash_match'
                                ? `#${en.frame_idx} · ${en.time_s?.toFixed(2)}s`
                                : `${en.test_time_s?.toFixed(2)}s → #${en.saved_frame_idx}`}
                            </span>
                            <Badge tone="low">{(en.match_score * 100).toFixed(0)}%</Badge>
                          </div>
                          <div className="flex flex-wrap gap-1">
                            {en.labels.map((l) => <Badge key={l} tone="accent">{l}</Badge>)}
                            <span className="text-[11px] text-muted">{en.boxes.length} box(es)</span>
                          </div>
                          <p className="text-[12.5px] text-ink/90 line-clamp-2">{en.note || '(no note saved)'}</p>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="space-y-5">
                  <div className="bg-subtle/60 border border-line rounded-xl p-4 space-y-2">
                    <div className="flex flex-wrap items-center gap-2.5">
                      <span className="text-[18px] font-semibold text-ink">
                        Verdict: {testResult.verdict || 'not sure'}
                      </span>
                      <Badge tone={testResult.unsure ? 'high' : 'low'}>
                        {testResult.unsure ? 'not sure' : `${Math.round((testResult.confidence ?? 0) * 100)}% confidence`}
                      </Badge>
                    </div>
                    <p className="text-[13.5px] text-muted">{testResult.reason}</p>
                    {testResult.local_summary && testResult.local_summary.length > 0 && (
                      <div className="flex flex-wrap items-center gap-1.5 pt-1">
                        <span className="text-[12px] text-muted mr-1">Local detector saw:</span>
                        {testResult.local_summary.map((ls) => (
                          <Badge key={ls.label} tone="neutral">
                            {ls.label} · {ls.hits}× ({Math.round(ls.max_confidence * 100)}%)
                          </Badge>
                        ))}
                      </div>
                    )}
                  </div>

                  <div>
                    <CardHeader title={`References used (${testResult.references_used.length})`} subtitle="Most similar saved frames sent with your notes as references" />
                    {testResult.references_used.length === 0 ? (
                      <p className="text-[13px] text-muted">No saved frames available yet.</p>
                    ) : (
                      <div className="grid sm:grid-cols-3 gap-4">
                        {testResult.references_used.map((r) => (
                          <div key={r.annotation_id} className="border border-line rounded-xl overflow-hidden bg-card card-shadow">
                            {r.image_data_url && (
                              <img src={r.image_data_url} alt={r.sample_name} className="w-full h-32 object-cover" />
                            )}
                            <div className="p-3 space-y-1.5">
                              <div className="flex items-center justify-between gap-2 text-[12px]">
                                <span className="font-semibold text-ink truncate">{r.sample_name} #{r.saved_frame_idx}</span>
                                <span className="font-mono text-muted">{(r.match_score * 100).toFixed(0)}%</span>
                              </div>
                              <div className="flex flex-wrap gap-1">
                                {r.labels.map((l) => <Badge key={l} tone="accent">{l}</Badge>)}
                              </div>
                              <p className="text-[12px] text-muted line-clamp-2">{r.note || '(no note)'}</p>
                            </div>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              )}
            </Card>
          )}
        </div>
      )}

      {/* ═══════════════════════ TRAIN & VERSIONS TAB ═══════════════════════ */}
      {tab === 'train' && (
        <div className="space-y-5">
          {/* KPIs */}
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
            {[
              ['Samples', stats?.total_samples ?? 0],
              ['Saved frames', stats?.approved_frames ?? 0],
              ['Source videos', stats?.approved_videos ?? 0],
              ['Negatives', stats?.negatives_count ?? 0],
              ['Gemini refs', stats?.memory_count ?? 0],
            ].map(([label, val]) => (
              <Card key={String(label)} padding="sm">
                <div className="text-[12px] text-muted">{label}</div>
                <div className="text-[26px] font-semibold font-display text-ink mt-0.5">{val}</div>
              </Card>
            ))}
          </div>

          {/* Class Balance Bars + Warnings */}
          <Card padding="lg" className="space-y-4">
            <CardHeader title="Examples per class" subtitle="Recommended minimum: 10 examples from at least 2 different videos per class" />
            {classEntries.length === 0 ? (
              <p className="text-[13px] text-muted">No saved classes yet — teach frames in the Teach tab first.</p>
            ) : (
              <div className="space-y-2.5">
                {classEntries.map(([cls, count]) => {
                  const pct = Math.min(100, Math.round((count / maxClassCount) * 100));
                  const ok = count >= 10 && (stats?.sources_per_class?.[cls] ?? 0) >= 2;
                  return (
                    <div key={cls} className="space-y-1">
                      <div className="flex items-center justify-between text-[12.5px]">
                        <span className="font-medium text-ink">{cls}</span>
                        <span className="font-mono text-muted">
                          {count} frame(s) · {stats?.sources_per_class?.[cls] ?? 0} source(s)
                        </span>
                      </div>
                      <div className="h-2.5 rounded-full bg-subtle border border-line overflow-hidden">
                        <div className={`h-full rounded-full ${ok ? 'bg-low' : 'bg-high'}`} style={{ width: `${Math.max(4, pct)}%` }} />
                      </div>
                    </div>
                  );
                })}
              </div>
            )}

            {stats?.warnings && stats.warnings.length > 0 && (
              <div className="space-y-1.5 bg-high-soft border border-high/25 rounded-xl p-3.5">
                {stats.warnings.map((w, i) => (
                  <div key={i} className="flex items-start gap-2 text-[12.5px] text-ink">
                    <AlertTriangle className="w-4 h-4 text-high shrink-0 mt-0.5" />
                    <span>{w}</span>
                  </div>
                ))}
              </div>
            )}
          </Card>

          {/* Build / Train / Versions */}
          <Card padding="lg" className="space-y-5">
            <CardHeader
              title="Train & version management"
              subtitle="Strict split by video · evaluate on unseen split · activate only when better and approved"
            />
            {canEdit && (
              <div className="flex flex-wrap items-end gap-3 bg-subtle/60 border border-line rounded-xl p-4">
                <label className="space-y-1 text-[12px] text-muted">
                  <span>Model task</span>
                  <select
                    value={trainTask}
                    onChange={(e) => setTrainTask(e.target.value as 'weapon' | 'action')}
                    className="block bg-card border border-line rounded-lg px-3 py-1.5 text-[13px] text-ink"
                  >
                    <option value="action">Action classifier (scikit-learn)</option>
                    <option value="weapon">Weapon detector (YOLO fine-tune)</option>
                  </select>
                </label>
                {trainTask === 'weapon' && (
                  <label className="space-y-1 text-[12px] text-muted">
                    <span>Epochs</span>
                    <input
                      type="number"
                      min={1}
                      max={50}
                      value={epochs}
                      onChange={(e) => setEpochs(Number(e.target.value))}
                      className="block w-20 bg-card border border-line rounded-lg px-2.5 py-1.5 text-[13px] text-ink font-mono"
                    />
                  </label>
                )}
                <Button size="sm" variant="secondary" onClick={handleBuildDataset} disabled={buildingDs}>
                  <Database className="w-4 h-4" /> {buildingDs ? 'Building…' : 'Build dataset'}
                </Button>
                <Button size="sm" variant="primary" onClick={handleStartTrain} disabled={startingTrain}>
                  <Play className="w-4 h-4" /> {startingTrain ? 'Starting…' : 'Train model'}
                </Button>
              </div>
            )}

            {datasetInfo && (
              <div className="flex flex-wrap items-center gap-2 text-[12.5px] bg-subtle border border-line rounded-xl px-3.5 py-2.5">
                <span className="font-mono font-semibold text-ink">{datasetInfo.dataset_version}</span>
                <Badge tone="neutral">train: {datasetInfo.train_frames}</Badge>
                <Badge tone="neutral">val: {datasetInfo.val_frames}</Badge>
                <Badge tone="neutral">negatives: {datasetInfo.negatives_count}</Badge>
                <Badge tone={datasetInfo.overlap_videos.length === 0 ? 'low' : 'critical'}>
                  overlap videos: {datasetInfo.overlap_videos.length}
                </Badge>
              </div>
            )}

            {jobs.length > 0 && (
              <div className="space-y-2">
                {jobs.slice(0, 4).map((j) => (
                  <div key={j.job_id} className="border border-line rounded-xl p-3 bg-card space-y-1.5">
                    <div className="flex items-center justify-between text-[13px]">
                      <span className="font-medium text-ink">
                        {j.job_id} ({j.task_type}) — {j.stage}
                      </span>
                      <Badge tone={j.status === 'completed' ? 'low' : j.status === 'error' ? 'critical' : 'accent'}>
                        {j.status}
                      </Badge>
                    </div>
                    {j.status === 'running' && (
                      <div className="w-full h-2 bg-subtle rounded-full overflow-hidden">
                        <div className="h-full bg-accent ui-transition" style={{ width: `${j.progress_pct}%` }} />
                      </div>
                    )}
                    {j.error && <p className="text-[12px] text-critical">{j.error}</p>}
                  </div>
                ))}
              </div>
            )}

            <div className="overflow-x-auto border border-line rounded-xl">
              <table className="w-full text-[13px] border-collapse">
                <thead className="bg-subtle/60">
                  <tr className="border-b border-line text-left text-muted">
                    <th className="py-2.5 px-3 font-medium">Version</th>
                    <th className="py-2.5 px-3 font-medium">Task</th>
                    <th className="py-2.5 px-3 font-medium">Status</th>
                    <th className="py-2.5 px-3 font-medium">Unseen metrics</th>
                    <th className="py-2.5 px-3 font-medium">Comparison</th>
                    <th className="py-2.5 px-3 font-medium text-right">Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {models.length === 0 ? (
                    <tr>
                      <td colSpan={6} className="py-8 px-4 text-center text-muted">
                        No trained custom model versions yet.
                      </td>
                    </tr>
                  ) : (
                    models.map((m) => (
                      <tr key={m.id} className="border-b border-line/60 last:border-b-0">
                        <td className="py-2.5 px-3 font-mono text-[12px] text-ink">{m.version_tag}</td>
                        <td className="py-2.5 px-3 text-muted capitalize">{m.task_type}</td>
                        <td className="py-2.5 px-3">
                          <Badge tone={m.status === 'active' ? 'low' : m.status === 'archived' ? 'neutral' : 'accent'}>
                            {m.status}
                          </Badge>
                        </td>
                        <td className="py-2.5 px-3 font-mono text-[11.5px] text-ink">
                          {Object.entries(m.metrics)
                            .filter(([k]) => k !== 'primary_metric')
                            .map(([k, v]) => `${k}=${v ?? '—'}`)
                            .join(', ') || '—'}
                        </td>
                        <td className="py-2.5 px-3 text-[12px]">
                          {m.comparison ? (
                            <span className={m.comparison.is_better ? 'text-low font-medium' : 'text-high'}>
                              {m.comparison.note}
                            </span>
                          ) : (
                            <span className="text-muted">Not compared</span>
                          )}
                        </td>
                        <td className="py-2.5 px-3">
                          <div className="flex justify-end flex-wrap gap-1.5">
                            {canEdit && (
                              <Button size="sm" variant="secondary" onClick={() => handleCompare(m.id)}>
                                Compare
                              </Button>
                            )}
                            {isAdmin && m.status !== 'active' && m.comparison?.is_better && (
                              <Button size="sm" variant="primary" onClick={() => handleActivate(m.id)}>
                                Approve &amp; activate
                              </Button>
                            )}
                            {isAdmin && m.status === 'archived' && (
                              <Button size="sm" variant="secondary" onClick={() => handleRollback(m.id)}>
                                <RotateCcw className="w-3.5 h-3.5" /> Rollback
                              </Button>
                            )}
                          </div>
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </Card>
        </div>
      )}
    </div>
  );
}
