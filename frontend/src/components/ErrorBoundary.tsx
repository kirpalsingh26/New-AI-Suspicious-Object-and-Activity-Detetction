import { Component, ErrorInfo, ReactNode } from 'react';
import { AlertTriangle, RotateCcw } from 'lucide-react';
import { Button } from './ui/Button';

interface ErrorBoundaryProps {
  children: ReactNode;
  /** Changing this key resets a caught error (e.g. when navigating between tabs). */
  resetKey?: string | number;
  title?: string;
  onReset?: () => void;
}

interface ErrorBoundaryState {
  hasError: boolean;
  errorMessage: string;
}

export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { hasError: false, errorMessage: '' };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      errorMessage: error?.message || 'An unexpected error occurred while rendering this view.',
    };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('ErrorBoundary caught render error:', error, info.componentStack);
  }

  componentDidUpdate(prevProps: ErrorBoundaryProps) {
    if (this.state.hasError && prevProps.resetKey !== this.props.resetKey) {
      this.setState({ hasError: false, errorMessage: '' });
    }
  }

  private handleReset = () => {
    this.setState({ hasError: false, errorMessage: '' });
    this.props.onReset?.();
  };

  render() {
    if (!this.state.hasError) {
      return this.props.children;
    }

    return (
      <div
        role="alert"
        className="bg-card border border-critical/30 rounded-xl p-6 max-w-xl mx-auto my-8 space-y-4 card-shadow"
      >
        <div className="flex items-start gap-3">
          <div className="w-9 h-9 rounded-lg bg-critical-soft flex items-center justify-center shrink-0">
            <AlertTriangle className="w-5 h-5 text-critical" />
          </div>
          <div className="min-w-0">
            <h2 className="font-display text-[20px] font-semibold text-ink">
              {this.props.title || 'Something went wrong'}
            </h2>
            <p className="text-[13.5px] text-muted mt-1 break-words">{this.state.errorMessage}</p>
          </div>
        </div>
        <div className="flex justify-end">
          <Button variant="primary" onClick={this.handleReset}>
            <RotateCcw className="w-4 h-4" />
            Try again
          </Button>
        </div>
      </div>
    );
  }
}
