import { AlertTriangle, Inbox, Loader2 } from 'lucide-react';
import { Button } from './ui/Button';

export function LoadingState({ label = 'Loading…' }: { label?: string }) {
  return (
    <div className="flex items-center justify-center gap-2.5 py-16 text-muted text-[14px]">
      <Loader2 className="w-4 h-4 animate-spin text-accent" />
      <span>{label}</span>
    </div>
  );
}

export function ErrorState({
  title = 'Unable to load data',
  message,
  onRetry,
}: {
  title?: string;
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div className="bg-critical-soft border border-critical/30 rounded-xl p-5 flex items-start justify-between gap-4">
      <div className="flex items-start gap-3">
        <AlertTriangle className="w-5 h-5 text-critical shrink-0 mt-0.5" />
        <div>
          <p className="text-[14px] font-medium text-critical">{title}</p>
          <p className="text-[13px] text-ink mt-0.5">{message}</p>
        </div>
      </div>
      {onRetry && (
        <Button variant="secondary" size="sm" onClick={onRetry}>
          Retry
        </Button>
      )}
    </div>
  );
}

export function EmptyState({ title, description }: { title: string; description: string }) {
  return (
    <div className="bg-subtle/60 border border-dashed border-line-strong rounded-xl py-12 px-6 text-center">
      <Inbox className="w-7 h-7 text-muted mx-auto mb-2.5" />
      <p className="text-[14px] font-medium text-ink">{title}</p>
      <p className="text-[13px] text-muted mt-1 max-w-md mx-auto">{description}</p>
    </div>
  );
}
