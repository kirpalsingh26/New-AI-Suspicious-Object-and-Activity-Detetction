import { ChangeEvent, FormEvent, MouseEvent as ReactMouseEvent, useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Database,
  Play,
  Plus,
  RotateCcw,
  ScanSearch,
  Trash2,
  Upload,
  XCircle,
} from 'lucide-react';
import { apiFetch, User } from '../api/client';
import { ErrorState, LoadingState } from '../components/StatusBox';
import { Badge, Button, Card, CardHeader, Toggle } from '../components/ui';

interface TimeRange {
  start_s: number;
  end_s: number;
  label: string;
}

interface TrainerBox {
  label: string;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  confidence?: number;
  source?: string;
}

interface TrainerFrame {
  id: number;
  sample_id: number;
  frame_idx: number;
  time_s: number;
  label: string;
  is_negative: boolean;
  suggested_boxes: TrainerBox[];
  approved_boxes: TrainerBox[];
  gemini_note: string;
  suggestion_source: string;
  approval_status: 'pending_review' | 'approved' | 'rejected';
  approved: boolean;
  approved_by?: string | null;
  include_in_memory: boolean;
  image_data_url: string;
}

interface TrainerSample {
  id: number;
  filename: string;
  media_type: 'video' | 'image';
  task_type: 'weapon' | 'action' | 'negative';
  primary_label: string;
  description: string;
  time_ranges: TimeRange[];
  duration_s: number;
  is_negative: boolean;
  status: string;
  total_frames: number;
  approved_frames: number;
  pending_frames: number;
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

interface MemoryItem {
  id: number;
  sample_id: number;
  label: string;
  is_negative: boolean;
  boxes_count: number;
  description: string;
  approved_by?: string | null;
  image_data_url: string;
}

interface DatasetMeta {
  dataset_version: string;
  task_type: string;
  classes: string[];
  train_frames: number;
  val_frames: number;
  negatives_count: number;
  train_video_ids: number[];
  val_video_ids: number[];
  overlap_videos: number[];
}

interface TrainingJob {
  job_id: string;
  task_type: string;
  status: 'running' | 'completed' | 'error';
  progress_pct: number;
  stage: string;
  version_tag?: string | null;
  error?: string | null;
}

interface ModelComparison {
  metric: string;
  candidate_version: string;
  candidate_score: number | null;
  current_version: string | null;
  current_score: number | null;
  delta: number | null;
  is_better: boolean;
  note: string;
}

interface TrainerModel {
  id: number;
  task_type: 'weapon' | 'action';
  version_tag: string;
  file_path: string;
  base_model: string;
  dataset_version: string;
  status: 'trained' | 'active' | 'archived' | 'failed';
  metrics: Record<string, number | string | null>;
  comparison: ModelComparison | null;
  classes: string[];
  split_summary: Record<string, unknown>;
}

const DEFAULT_LABELS = ['handgun', 'long_gun', 'knife', 'scissors', 'bat', 'stick_rod', 'axe', 'punching', 'fighting', 'normal'];

export function ModelTrainerPage({ user }: { user: User }) {
  const canEdit = user.role === 'admin' || user.role === 'operator';
  const isAdmin = user.role === 'admin';

  const [stats, setStats] = useState<TrainerStats | null>(null);
  const [samples, setSamples] = useState<TrainerSample[]>([]);
  const [memory, setMemory] = useState<MemoryItem[]>([]);
  const [models, setModels] = useState<TrainerModel[]>([]);
  const [jobs, setJobs] = useState<TrainingJob[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');

  // Upload form
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [taskType, setTaskType] = useState<'weapon' | 'action' | 'negative'>('weapon');
  const [primaryLabel, setPrimaryLabel] = useState('handgun');
  const [description, setDescription] = useState('');
  const [isNegative, setIsNegative] = useState(false);
  const [timeRanges, setTimeRanges] = useState<TimeRange[]>([]);
  const [uploading, setUploading] = useState(false);

  // Frame review editor
  const [selectedSampleId, setSelectedSampleId] = useState<number | null>(null);
  const [frames, setFrames] = useState<TrainerFrame[]>([]);
  const [activeFrameIdx, setActiveFrameIdx] = useState(0);
  const [draftBoxes, setDraftBoxes] = useState<TrainerBox[]>([]);
  const [draftLabel, setDraftLabel] = useState('handgun');
  const [draftNeg, setDraftNeg] = useState(false);
  const [draftMemory, setDraftMemory] = useState(true);
  const [suggestUseGemini, setSuggestUseGemini] = useState(true);
  const [suggesting, setSuggesting] = useState(false);
  const [savingFrame, setSavingFrame] = useState(false);

  // Drag-to-draw box
  const imgBoxRef = useRef<HTMLDivElement | null>(null);
  const [dragStart, setDragStart] = useState<{ x: number; y: number } | null>(null);
  const [dragCurr, setDragCurr] = useState<{ x: number; y: number } | null>(null);

  // Dataset & training
  const [trainTask, setTrainTask] = useState<'weapon' | 'action'>('action');
  const [epochs, setEpochs] = useState(5);
  const [datasetMeta, setDatasetMeta] = useState<DatasetMeta | null>(null);
  const [buildingDs, setBuildingDs] = useState(false);
  const [startingTrain, setStartingTrain] = useState(false);

  const loadAll = useCallback(async () => {
    try {
      const [st, sp, mem, md, jb] = await Promise.all([
        apiFetch<TrainerStats>('/api/trainer/stats'),
        apiFetch<TrainerSample[]>('/api/trainer/samples'),
        apiFetch<MemoryItem[]>('/api/trainer/memory'),
        apiFetch<TrainerModel[]>('/api/trainer/models'),
        apiFetch<TrainingJob[]>('/api/trainer/jobs'),
      ]);
      setStats(st);
      setSamples(sp);
      setMemory(mem);
      setModels(md);
      setJobs(jb);
      setError('');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed loading Model Trainer data');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  // Poll active training jobs
  useEffect(() => {
    if (!jobs.some((j) => j.status === 'running')) return;
    const id = window.setInterval(async () => {
      try {
        const jb = await apiFetch<TrainingJob[]>('/api/trainer/jobs');
        setJobs(jb);
        if (!jb.some((j) => j.status === 'running')) {
          await loadAll();
        }
      } catch {
        // ignore transient poll error
      }
    }, 1500);
    return () => window.clearInterval(id);
  }, [jobs, loadAll]);

  const loadFrames = async (sampleId: number) => {
    setSelectedSampleId(sampleId);
    try {
      const list = await apiFetch<TrainerFrame[]>(`/api/trainer/samples/${sampleId}/frames`);
      setFrames(list);
      setActiveFrameIdx(0);
      if (list.length > 0) {
        const f = list[0];
        setDraftBoxes(f.approved ? f.approved_boxes : f.suggested_boxes);
        setDraftLabel(f.label);
        setDraftNeg(f.is_negative);
        setDraftMemory(f.include_in_memory);
      } else {
        setDraftBoxes([]);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed loading sample frames');
    }
  };

  const selectFrame = (idx: number) => {
    setActiveFrameIdx(idx);
    const f = frames[idx];
    if (f) {
      setDraftBoxes(f.approved ? f.approved_boxes : f.suggested_boxes);
      setDraftLabel(f.label);
      setDraftNeg(f.is_negative);
      setDraftMemory(f.include_in_memory);
    }
  };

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
      form.append('time_ranges_json', JSON.stringify(timeRanges));
      form.append('is_negative', String(isNegative || taskType === 'negative'));
      const created = await apiFetch<TrainerSample>('/api/trainer/samples', { method: 'POST', body: form });
      setUploadFile(null);
      setDescription('');
      setTimeRanges([]);
      setNotice(`Uploaded "${created.filename}". Run "Auto-Suggest Boxes" next to review frames.`);
      await loadAll();
      setSelectedSampleId(created.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Upload failed');
    } finally {
      setUploading(false);
    }
  };

  const handleSuggest = async (sampleId: number) => {
    setSuggesting(true);
    setError('');
    setNotice('');
    try {
      const res = await apiFetch<{ sample_id: number; frames: TrainerFrame[] }>(
        `/api/trainer/samples/${sampleId}/suggest?max_frames=6&use_gemini=${suggestUseGemini}`,
        { method: 'POST' }
      );
      setSelectedSampleId(sampleId);
      setFrames(res.frames);
      setActiveFrameIdx(0);
      if (res.frames.length > 0) {
        const f = res.frames[0];
        setDraftBoxes(f.approved ? f.approved_boxes : f.suggested_boxes);
        setDraftLabel(f.label);
        setDraftNeg(f.is_negative);
        setDraftMemory(f.include_in_memory);
      }
      setNotice('Draft boxes generated. Review, correct, and approve each frame before it is saved for training.');
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Auto-suggest failed');
    } finally {
      setSuggesting(false);
    }
  };

  const handleApproveFrame = async (decision: 'approved' | 'rejected') => {
    const f = frames[activeFrameIdx];
    if (!f) return;
    setSavingFrame(true);
    setError('');
    try {
      const updated = await apiFetch<TrainerFrame>(
        `/api/trainer/samples/${f.sample_id}/frames/${f.id}/approve`,
        {
          method: 'POST',
          body: JSON.stringify({
            label: draftNeg ? 'normal' : draftLabel,
            is_negative: draftNeg,
            boxes: draftNeg ? [] : draftBoxes,
            include_in_memory: draftMemory,
            decision,
          }),
        }
      );
      setFrames((prev) => prev.map((item) => (item.id === updated.id ? updated : item)));
      setNotice(
        decision === 'approved'
          ? `Frame #${updated.frame_idx} approved & saved for training${draftMemory ? ' and Instant Memory' : ''}.`
          : `Frame #${updated.frame_idx} rejected (excluded from training).`
      );
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed saving approval');
    } finally {
      setSavingFrame(false);
    }
  };

  const handleDeleteSample = async (id: number) => {
    try {
      await apiFetch(`/api/trainer/samples/${id}`, { method: 'DELETE' });
      if (selectedSampleId === id) {
        setSelectedSampleId(null);
        setFrames([]);
      }
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Delete failed');
    }
  };

  const getRelPoint = (e: ReactMouseEvent<HTMLDivElement>) => {
    const rect = imgBoxRef.current?.getBoundingClientRect();
    if (!rect) return null;
    const x = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    const y = Math.max(0, Math.min(1, (e.clientY - rect.top) / Math.max(1, rect.height)));
    return { x, y };
  };

  const onCanvasMouseDown = (e: ReactMouseEvent<HTMLDivElement>) => {
    if (!canEdit || draftNeg) return;
    const pt = getRelPoint(e);
    if (pt) {
      setDragStart(pt);
      setDragCurr(pt);
    }
  };
  const onCanvasMouseMove = (e: ReactMouseEvent<HTMLDivElement>) => {
    if (!dragStart) return;
    const pt = getRelPoint(e);
    if (pt) setDragCurr(pt);
  };
  const onCanvasMouseUp = () => {
    if (dragStart && dragCurr) {
      const x1 = Math.min(dragStart.x, dragCurr.x);
      const y1 = Math.min(dragStart.y, dragCurr.y);
      const x2 = Math.max(dragStart.x, dragCurr.x);
      const y2 = Math.max(dragStart.y, dragCurr.y);
      if (x2 - x1 >= 0.02 && y2 - y1 >= 0.02) {
        setDraftBoxes((prev) => [
          ...prev,
          {
            label: draftLabel,
            x1: Number(x1.toFixed(4)),
            y1: Number(y1.toFixed(4)),
            x2: Number(x2.toFixed(4)),
            y2: Number(y2.toFixed(4)),
            source: 'human',
          },
        ]);
      }
    }
    setDragStart(null);
    setDragCurr(null);
  };

  const handleBuildDataset = async () => {
    setBuildingDs(true);
    setError('');
    try {
      const meta = await apiFetch<DatasetMeta>('/api/trainer/dataset/build', {
        method: 'POST',
        body: JSON.stringify({ task_type: trainTask }),
      });
      setDatasetMeta(meta);
      setNotice(`Dataset ${meta.dataset_version} built (train: ${meta.train_frames}, val: ${meta.val_frames}, overlap videos: ${meta.overlap_videos.length}).`);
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
      setError(err instanceof Error ? err.message : 'Failed starting training');
    } finally {
      setStartingTrain(false);
    }
  };

  const handleCompare = async (modelId: number) => {
    setError('');
    try {
      const comp = await apiFetch<ModelComparison>(`/api/trainer/models/${modelId}/compare`, { method: 'POST' });
      setNotice(`Comparison result: ${comp.note}`);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Comparison failed');
    }
  };

  const handleActivate = async (modelId: number) => {
    setError('');
    try {
      const ver = await apiFetch<TrainerModel>(`/api/trainer/models/${modelId}/activate`, {
        method: 'POST',
        body: JSON.stringify({ user_approved: true }),
      });
      setNotice(`Activated model ${ver.version_tag}. Previous active version archived for rollback.`);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Activation refused');
    }
  };

  const handleRollback = async (modelId: number) => {
    setError('');
    try {
      const ver = await apiFetch<TrainerModel>(`/api/trainer/models/${modelId}/rollback`, { method: 'POST' });
      setNotice(`Rolled back active model to ${ver.version_tag}.`);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Rollback failed');
    }
  };

  if (loading) return <LoadingState label="Loading Model Trainer…" />;

  const activeFrame = frames[activeFrameIdx] || null;
  const classEntries = Object.entries(stats?.examples_per_class || {});

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="font-display text-[30px] font-semibold text-ink leading-tight">Model Trainer</h1>
          <p className="text-[14.5px] text-muted mt-1">
            Upload examples, correct &amp; approve suggested boxes, feed Gemini Instant Memory, or train real versioned models split by video.
          </p>
        </div>
        {stats?.gemini_quota && (
          <div className="text-[12.5px] font-mono bg-subtle border border-line rounded-lg px-3 py-1.5 text-muted">
            Gemini calls left today: <strong className="text-ink">{stats.gemini_quota.remaining_calls}</strong>/{stats.gemini_quota.daily_limit}
          </div>
        )}
      </header>

      {error && <ErrorState message={error} onRetry={loadAll} />}
      {notice && (
        <div className="text-[13px] bg-accent-soft border border-accent/25 text-ink rounded-lg px-3.5 py-2.5">
          {notice}
        </div>
      )}

      {/* Dataset Stats & Warnings */}
      <Card padding="lg" className="space-y-4">
        <CardHeader title="Examples per class & readiness" subtitle="Only human-approved frames enter Instant Memory or training datasets" />
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
          {[
            ['Samples', stats?.total_samples ?? 0],
            ['Approved frames', stats?.approved_frames ?? 0],
            ['Pending review', stats?.pending_frames ?? 0],
            ['Approved videos', stats?.approved_videos ?? 0],
            ['Negatives', stats?.negatives_count ?? 0],
            ['Memory refs', stats?.memory_count ?? 0],
          ].map(([k, v]) => (
            <div key={String(k)} className="bg-subtle/60 border border-line rounded-xl p-3">
              <div className="text-[11.5px] text-muted">{k}</div>
              <div className="text-[22px] font-semibold text-ink mt-0.5">{v}</div>
            </div>
          ))}
        </div>

        <div className="flex flex-wrap gap-2">
          {classEntries.length === 0 ? (
            <span className="text-[13px] text-muted">No approved classes yet.</span>
          ) : (
            classEntries.map(([cls, count]) => {
              const low = count < 10;
              return (
                <Badge key={cls} tone={low ? 'high' : 'low'}>
                  {cls}: {count} ({stats?.sources_per_class?.[cls] ?? 0} src)
                </Badge>
              );
            })
          )}
        </div>

        {stats?.warnings && stats.warnings.length > 0 && (
          <div className="space-y-1.5 bg-high/5 border border-high/25 rounded-lg p-3">
            {stats.warnings.map((w, i) => (
              <div key={i} className="flex items-start gap-2 text-[12.5px] text-ink">
                <AlertTriangle className="w-4 h-4 text-high shrink-0 mt-0.5" />
                <span>{w}</span>
              </div>
            ))}
          </div>
        )}
      </Card>

      {/* Upload New Video / Image */}
      {canEdit && (
        <Card padding="lg" className="space-y-4">
          <CardHeader title="1. Upload training video or image" subtitle="Describe what happens, mark optional time ranges, and set the label" />
          <form onSubmit={handleUpload} className="space-y-4">
            <div className="grid md:grid-cols-3 gap-3">
              <div>
                <label className="block text-[12.5px] font-medium text-ink mb-1">Video or Image</label>
                <input
                  type="file"
                  accept="video/*,image/*"
                  onChange={(e: ChangeEvent<HTMLInputElement>) => setUploadFile(e.target.files?.[0] || null)}
                  required
                  className="w-full text-[13px] text-ink bg-page border border-line rounded-lg px-2.5 py-1.5"
                />
              </div>
              <div>
                <label className="block text-[12.5px] font-medium text-ink mb-1">Task type</label>
                <select
                  value={taskType}
                  onChange={(e) => {
                    const v = e.target.value as 'weapon' | 'action' | 'negative';
                    setTaskType(v);
                    if (v === 'negative') setIsNegative(true);
                  }}
                  className="w-full bg-page border border-line rounded-lg px-3 py-2 text-[13.5px] text-ink"
                >
                  <option value="weapon">Weapon detection</option>
                  <option value="action">Action classification</option>
                  <option value="negative">Negative (normal / no weapon)</option>
                </select>
              </div>
              <div>
                <label className="block text-[12.5px] font-medium text-ink mb-1">Primary label</label>
                <input
                  list="trainer-labels"
                  value={primaryLabel}
                  onChange={(e) => setPrimaryLabel(e.target.value)}
                  disabled={isNegative || taskType === 'negative'}
                  placeholder="e.g. handgun, knife, normal"
                  className="w-full bg-page border border-line rounded-lg px-3 py-2 text-[13.5px] text-ink"
                />
                <datalist id="trainer-labels">
                  {DEFAULT_LABELS.map((l) => (
                    <option key={l} value={l} />
                  ))}
                </datalist>
              </div>
            </div>

            <div>
              <label className="block text-[12.5px] font-medium text-ink mb-1">What happens in this clip/image?</label>
              <textarea
                value={description}
                onChange={(e) => setDescription(e.target.value)}
                rows={2}
                placeholder="Describe visible objects, actions, lighting, angle (never personal identity)…"
                className="w-full bg-page border border-line rounded-lg px-3 py-2 text-[13.5px] text-ink"
              />
            </div>

            <div className="space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-[12.5px] font-medium text-ink">Time ranges (optional, for videos)</span>
                <Button
                  type="button"
                  variant="secondary"
                  size="sm"
                  onClick={() => setTimeRanges((prev) => [...prev, { start_s: 0, end_s: 5, label: primaryLabel }])}
                >
                  <Plus className="w-3.5 h-3.5" /> Add range
                </Button>
              </div>
              {timeRanges.map((r, i) => (
                <div key={i} className="flex flex-wrap items-center gap-2">
                  <input
                    type="number"
                    step="0.1"
                    min="0"
                    value={r.start_s}
                    onChange={(e) => setTimeRanges((prev) => prev.map((x, idx) => (idx === i ? { ...x, start_s: Number(e.target.value) } : x)))}
                    className="w-24 bg-page border border-line rounded-lg px-2 py-1 text-[13px]"
                    aria-label="Start seconds"
                  />
                  <span className="text-muted text-[12px]">to</span>
                  <input
                    type="number"
                    step="0.1"
                    min="0"
                    value={r.end_s}
                    onChange={(e) => setTimeRanges((prev) => prev.map((x, idx) => (idx === i ? { ...x, end_s: Number(e.target.value) } : x)))}
                    className="w-24 bg-page border border-line rounded-lg px-2 py-1 text-[13px]"
                    aria-label="End seconds"
                  />
                  <input
                    value={r.label}
                    onChange={(e) => setTimeRanges((prev) => prev.map((x, idx) => (idx === i ? { ...x, label: e.target.value } : x)))}
                    className="w-36 bg-page border border-line rounded-lg px-2 py-1 text-[13px]"
                    placeholder="label"
                  />
                  <button
                    type="button"
                    onClick={() => setTimeRanges((prev) => prev.filter((_, idx) => idx !== i))}
                    className="text-muted hover:text-critical cursor-pointer"
                  >
                    <Trash2 className="w-4 h-4" />
                  </button>
                </div>
              ))}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3">
              <Toggle label="Mark as negative (no weapon / normal)" checked={isNegative} onChange={setIsNegative} />
              <Button type="submit" variant="primary" disabled={uploading || !uploadFile}>
                <Upload className="w-4 h-4" />
                {uploading ? 'Uploading…' : 'Upload sample'}
              </Button>
            </div>
          </form>
        </Card>
      )}

      {/* Samples & Frame Review */}
      <Card padding="lg" className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <CardHeader title="2. Auto-suggest & approve frames" subtitle="Suggested boxes are drafts only until you correct and approve them" />
          <Toggle label="Use Gemini for suggestions" checked={suggestUseGemini} onChange={setSuggestUseGemini} />
        </div>

        {samples.length === 0 ? (
          <p className="text-[13px] text-muted">No samples uploaded yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-[13px] border-collapse">
              <thead>
                <tr className="border-b border-line text-left text-muted">
                  <th className="py-2 pr-3 font-medium">File</th>
                  <th className="py-2 pr-3 font-medium">Label</th>
                  <th className="py-2 pr-3 font-medium">Type</th>
                  <th className="py-2 pr-3 font-medium">Approved / Total</th>
                  <th className="py-2 font-medium">Actions</th>
                </tr>
              </thead>
              <tbody>
                {samples.map((s) => (
                  <tr key={s.id} className={`border-b border-line/60 ${selectedSampleId === s.id ? 'bg-accent-soft/40' : ''}`}>
                    <td className="py-2 pr-3 font-medium text-ink">{s.filename}</td>
                    <td className="py-2 pr-3">
                      <Badge tone={s.is_negative ? 'neutral' : 'accent'}>{s.primary_label}</Badge>
                    </td>
                    <td className="py-2 pr-3 text-muted">{s.media_type} · {s.task_type}</td>
                    <td className="py-2 pr-3 font-mono text-[12.5px]">{s.approved_frames} / {s.total_frames}</td>
                    <td className="py-2 flex flex-wrap gap-2">
                      {canEdit && (
                        <Button size="sm" variant="primary" onClick={() => handleSuggest(s.id)} disabled={suggesting}>
                          <ScanSearch className="w-3.5 h-3.5" /> Auto-suggest
                        </Button>
                      )}
                      <Button size="sm" variant="secondary" onClick={() => loadFrames(s.id)}>
                        Review frames
                      </Button>
                      {canEdit && (
                        <Button size="sm" variant="secondary" onClick={() => handleDeleteSample(s.id)}>
                          <Trash2 className="w-3.5 h-3.5" />
                        </Button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {activeFrame && (
          <div className="border-t border-line pt-4 space-y-4">
            <div className="flex flex-wrap items-center gap-2">
              {frames.map((f, idx) => (
                <button
                  key={f.id}
                  type="button"
                  onClick={() => selectFrame(idx)}
                  className={`px-2.5 py-1 rounded-lg text-[12px] border cursor-pointer ${
                    idx === activeFrameIdx ? 'border-accent bg-accent-soft font-medium text-ink' : 'border-line text-muted'
                  }`}
                >
                  Frame #{f.frame_idx} ({f.time_s}s) {f.approved ? '✓' : f.approval_status === 'rejected' ? '✗' : '•'}
                </button>
              ))}
            </div>

            <div className="grid lg:grid-cols-3 gap-4 items-start">
              <div className="lg:col-span-2 space-y-2">
                <div
                  ref={imgBoxRef}
                  onMouseDown={onCanvasMouseDown}
                  onMouseMove={onCanvasMouseMove}
                  onMouseUp={onCanvasMouseUp}
                  onMouseLeave={onCanvasMouseUp}
                  className="relative select-none border border-line rounded-xl overflow-hidden bg-[#1F1E1C] cursor-crosshair"
                >
                  <img
                    src={activeFrame.image_data_url}
                    alt={`Training frame ${activeFrame.frame_idx}`}
                    draggable={false}
                    className="w-full h-auto block"
                  />
                  <svg className="absolute inset-0 w-full h-full pointer-events-none" viewBox="0 0 100 100" preserveAspectRatio="none">
                    {!draftNeg && draftBoxes.map((b, i) => (
                      <g key={i}>
                        <rect
                          x={b.x1 * 100}
                          y={b.y1 * 100}
                          width={(b.x2 - b.x1) * 100}
                          height={(b.y2 - b.y1) * 100}
                          fill="rgba(217, 119, 6, 0.14)"
                          stroke={b.source === 'gemini' ? '#38bdf8' : b.source === 'human' ? '#22c55e' : '#f59e0b'}
                          strokeWidth="0.6"
                        />
                        <text x={b.x1 * 100 + 0.6} y={Math.max(3, b.y1 * 100 - 0.8)} fill="#ffffff" fontSize="3" fontWeight="bold">
                          {b.label} ({b.source || 'box'})
                        </text>
                      </g>
                    ))}
                    {dragStart && dragCurr && (
                      <rect
                        x={Math.min(dragStart.x, dragCurr.x) * 100}
                        y={Math.min(dragStart.y, dragCurr.y) * 100}
                        width={Math.abs(dragCurr.x - dragStart.x) * 100}
                        height={Math.abs(dragCurr.y - dragStart.y) * 100}
                        fill="rgba(34, 197, 94, 0.2)"
                        stroke="#22c55e"
                        strokeWidth="0.6"
                        strokeDasharray="1.5 1"
                      />
                    )}
                  </svg>
                </div>
                <p className="text-[12px] text-muted">
                  Drag directly on the image to draw a box. Suggestions source: <strong>{activeFrame.suggestion_source}</strong>
                  {activeFrame.gemini_note && ` · Note: ${activeFrame.gemini_note}`}
                </p>
              </div>

              <div className="space-y-3">
                <div>
                  <label className="block text-[12.5px] font-medium text-ink mb-1">Frame label</label>
                  <input
                    list="trainer-labels"
                    value={draftLabel}
                    onChange={(e) => setDraftLabel(e.target.value)}
                    disabled={draftNeg}
                    className="w-full bg-page border border-line rounded-lg px-2.5 py-1.5 text-[13px]"
                  />
                </div>
                <Toggle label="Negative (no weapon / normal)" checked={draftNeg} onChange={setDraftNeg} />
                <Toggle label="Include in Instant Memory" checked={draftMemory} onChange={setDraftMemory} />

                <div className="space-y-1.5">
                  <div className="text-[12.5px] font-medium text-ink">Boxes ({draftNeg ? 0 : draftBoxes.length})</div>
                  {!draftNeg && draftBoxes.map((b, i) => (
                    <div key={i} className="flex items-center justify-between gap-2 bg-subtle border border-line rounded-lg px-2.5 py-1.5 text-[12px]">
                      <input
                        value={b.label}
                        onChange={(e) => setDraftBoxes((prev) => prev.map((x, idx) => (idx === i ? { ...x, label: e.target.value } : x)))}
                        className="w-28 bg-page border border-line rounded px-1.5 py-0.5 text-[12px]"
                      />
                      <span className="font-mono text-muted text-[11px]">
                        [{b.x1.toFixed(2)},{b.y1.toFixed(2)},{b.x2.toFixed(2)},{b.y2.toFixed(2)}]
                      </span>
                      <button
                        type="button"
                        onClick={() => setDraftBoxes((prev) => prev.filter((_, idx) => idx !== i))}
                        className="text-muted hover:text-critical cursor-pointer"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  ))}
                </div>

                {canEdit && (
                  <div className="flex flex-wrap gap-2 pt-2">
                    <Button variant="primary" size="sm" onClick={() => handleApproveFrame('approved')} disabled={savingFrame}>
                      <CheckCircle2 className="w-4 h-4" /> Approve &amp; save
                    </Button>
                    <Button variant="secondary" size="sm" onClick={() => handleApproveFrame('rejected')} disabled={savingFrame}>
                      <XCircle className="w-4 h-4" /> Reject
                    </Button>
                  </div>
                )}
              </div>
            </div>
          </div>
        )}
      </Card>

      {/* A) Instant Memory */}
      <Card padding="lg" className="space-y-4">
        <CardHeader
          title="A) Instant Memory (Gemini references)"
          subtitle="Approved examples automatically shared with Gemini as references on new videos and live checks"
        />
        {memory.length === 0 ? (
          <p className="text-[13px] text-muted">No approved Instant Memory examples yet.</p>
        ) : (
          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-3">
            {memory.map((m) => (
              <div key={m.id} className="border border-line rounded-lg overflow-hidden bg-subtle/40">
                {m.image_data_url && (
                  <img src={m.image_data_url} alt={m.label} className="w-full h-24 object-cover" />
                )}
                <div className="p-2 space-y-0.5">
                  <Badge tone={m.is_negative ? 'neutral' : 'accent'}>{m.label}</Badge>
                  <div className="text-[11px] text-muted truncate">{m.boxes_count} box(es) · {m.approved_by || 'user'}</div>
                </div>
              </div>
            ))}
          </div>
        )}
      </Card>

      {/* B) Real Training, Versions, Compare & Rollback */}
      <Card padding="lg" className="space-y-4">
        <CardHeader
          title="B) Real Training, Compare & Rollback"
          subtitle="Builds dataset with negatives, splits strictly by video, compares on unseen data, activates only if better and approved"
        />

        {canEdit && (
          <div className="flex flex-wrap items-end gap-3 bg-subtle/50 border border-line rounded-xl p-3.5">
            <div>
              <label className="block text-[12px] font-medium text-ink mb-1">Model task</label>
              <select
                value={trainTask}
                onChange={(e) => setTrainTask(e.target.value as 'weapon' | 'action')}
                className="bg-page border border-line rounded-lg px-3 py-1.5 text-[13px]"
              >
                <option value="action">Action classifier (scikit-learn)</option>
                <option value="weapon">Weapon detector (YOLO fine-tune)</option>
              </select>
            </div>
            {trainTask === 'weapon' && (
              <div>
                <label className="block text-[12px] font-medium text-ink mb-1">Epochs</label>
                <input
                  type="number"
                  min={1}
                  max={50}
                  value={epochs}
                  onChange={(e) => setEpochs(Number(e.target.value))}
                  className="w-20 bg-page border border-line rounded-lg px-2.5 py-1.5 text-[13px]"
                />
              </div>
            )}
            <Button variant="secondary" size="sm" onClick={handleBuildDataset} disabled={buildingDs}>
              <Database className="w-4 h-4" /> {buildingDs ? 'Building…' : 'Build dataset'}
            </Button>
            <Button variant="primary" size="sm" onClick={handleStartTrain} disabled={startingTrain}>
              <Play className="w-4 h-4" /> {startingTrain ? 'Starting…' : 'Train model'}
            </Button>
          </div>
        )}

        {datasetMeta && (
          <div className="text-[12.5px] bg-subtle border border-line rounded-lg px-3 py-2 text-ink">
            <strong>{datasetMeta.dataset_version}</strong> · train: {datasetMeta.train_frames} · val: {datasetMeta.val_frames} ·
            negatives: {datasetMeta.negatives_count} · video overlap: <strong>{datasetMeta.overlap_videos.length}</strong> (strictly split by video)
          </div>
        )}

        {jobs.length > 0 && (
          <div className="space-y-2">
            {jobs.slice(0, 3).map((j) => (
              <div key={j.job_id} className="border border-line rounded-lg p-3 space-y-1.5">
                <div className="flex items-center justify-between text-[13px]">
                  <span className="font-medium text-ink">{j.job_id} ({j.task_type}) — {j.stage}</span>
                  <Badge tone={j.status === 'completed' ? 'low' : j.status === 'error' ? 'critical' : 'accent'}>{j.status}</Badge>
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

        <div className="overflow-x-auto">
          <table className="w-full text-[13px] border-collapse">
            <thead>
              <tr className="border-b border-line text-left text-muted">
                <th className="py-2 pr-3 font-medium">Version</th>
                <th className="py-2 pr-3 font-medium">Task</th>
                <th className="py-2 pr-3 font-medium">Status</th>
                <th className="py-2 pr-3 font-medium">Measured metrics (unseen split)</th>
                <th className="py-2 pr-3 font-medium">Comparison</th>
                <th className="py-2 font-medium">Actions</th>
              </tr>
            </thead>
            <tbody>
              {models.length === 0 ? (
                <tr>
                  <td colSpan={6} className="py-4 text-muted text-[13px]">No custom models trained yet.</td>
                </tr>
              ) : (
                models.map((m) => (
                  <tr key={m.id} className="border-b border-line/60">
                    <td className="py-2 pr-3 font-mono text-[12.5px] text-ink">{m.version_tag}</td>
                    <td className="py-2 pr-3 text-muted">{m.task_type}</td>
                    <td className="py-2 pr-3">
                      <Badge tone={m.status === 'active' ? 'low' : m.status === 'archived' ? 'neutral' : 'accent'}>{m.status}</Badge>
                    </td>
                    <td className="py-2 pr-3 font-mono text-[11.5px] text-ink">
                      {Object.entries(m.metrics)
                        .filter(([k]) => k !== 'primary_metric')
                        .map(([k, v]) => `${k}=${v ?? '—'}`)
                        .join(', ')}
                    </td>
                    <td className="py-2 pr-3 text-[12px] text-muted">
                      {m.comparison ? (
                        <span className={m.comparison.is_better ? 'text-low font-medium' : 'text-high'}>
                          {m.comparison.note}
                        </span>
                      ) : (
                        'Not compared'
                      )}
                    </td>
                    <td className="py-2 flex flex-wrap gap-1.5">
                      {canEdit && (
                        <Button size="sm" variant="secondary" onClick={() => handleCompare(m.id)}>Compare</Button>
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
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
