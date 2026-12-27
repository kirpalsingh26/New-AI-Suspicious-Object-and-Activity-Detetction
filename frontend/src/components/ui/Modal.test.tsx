import { useState } from 'react';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeAll, describe, expect, it } from 'vitest';
import { Modal } from './Modal';

function CameraModalHarness() {
  const [open, setOpen] = useState(false);

  return (
    <>
      <button type="button" onClick={() => setOpen(true)}>Add camera</button>
      <Modal
        open={open}
        onClose={() => setOpen(false)}
        title="Add camera"
        subtitle="Connect a camera"
      >
        <label>
          Camera name
          <input
            aria-label="Camera name"
            defaultValue=""
            placeholder="e.g. Front entrance"
          />
        </label>
        <label>
          Detector mode
          <select aria-label="Detector mode" defaultValue="cctv">
            <option value="cctv">Standard (CCTV)</option>
            <option value="aerial">Aerial</option>
          </select>
        </label>
      </Modal>
    </>
  );
}

afterEach(cleanup);

beforeAll(() => {
  Object.defineProperty(HTMLElement.prototype, 'offsetParent', {
    configurable: true,
    get() {
      return this.parentElement ? this : null;
    },
  });
});

describe('Modal input focus', () => {
  it('keeps typing focus in the first input while an onClose closure changes on render', async () => {
    const user = userEvent.setup();
    render(<CameraModalHarness />);

    const opener = screen.getByRole('button', { name: 'Add camera' });
    opener.focus();
    await user.click(opener);

    const input = await screen.findByRole('textbox', { name: 'Camera name' });
    await waitFor(() => expect(input).toHaveFocus());

    await user.type(input, 'Front entrance');
    expect(input).toHaveValue('Front entrance');
    expect(input).toHaveFocus();

    await user.keyboard('{Escape}');
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
    expect(opener).toHaveFocus();
  });

  it('traps Tab and Shift+Tab inside the modal', async () => {
    const user = userEvent.setup();
    render(<CameraModalHarness />);

    await user.click(screen.getByRole('button', { name: 'Add camera' }));
    const input = await screen.findByRole('textbox', { name: 'Camera name' });
    await waitFor(() => expect(input).toHaveFocus());

    const close = screen.getByRole('button', { name: 'Close' });
    close.focus();
    fireEvent.keyDown(window, { key: 'Tab', shiftKey: true });
    expect(screen.getByRole('combobox', { name: 'Detector mode' })).toHaveFocus();

    fireEvent.keyDown(window, { key: 'Tab', shiftKey: false });
    expect(close).toHaveFocus();
  });
});
