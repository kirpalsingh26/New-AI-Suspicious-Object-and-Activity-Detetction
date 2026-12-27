import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { ErrorBoundary } from './ErrorBoundary';

describe('ErrorBoundary', () => {
  it('shows error message and Try again button instead of white screen, then recovers', async () => {
    const consoleSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    const user = userEvent.setup();
    let shouldThrow = true;

    function FlakyChild() {
      if (shouldThrow) throw new Error('Simulated render crash');
      return <div>Recovered content</div>;
    }

    render(
      <ErrorBoundary
        title="Page crashed"
        onReset={() => {
          shouldThrow = false;
        }}
      >
        <FlakyChild />
      </ErrorBoundary>
    );

    expect(screen.getByRole('alert')).toBeInTheDocument();
    expect(screen.getByText('Page crashed')).toBeInTheDocument();
    expect(screen.getByText('Simulated render crash')).toBeInTheDocument();

    const retry = screen.getByRole('button', { name: /try again/i });
    await user.click(retry);

    expect(screen.getByText('Recovered content')).toBeInTheDocument();
    consoleSpy.mockRestore();
  });
});
