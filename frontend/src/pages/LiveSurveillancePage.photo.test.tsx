import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { LiveSurveillancePage } from './LiveSurveillancePage';

const ADMIN_USER = {
  id: 1,
  username: 'admin',
  role: 'admin' as const,
  is_active: true,
};

afterEach(() => {
  vi.restoreAllMocks();
});

describe('LiveSurveillancePage photo mode', () => {
  it('handles legacy API response missing raw_weapon_candidates and hides video controls', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = typeof input === 'string' ? input : input.toString();
      if (url.startsWith('/api/cameras/analyze-photo')) {
        // Deliberately omit raw_weapon_candidates and summary (exact old backend shape)
        return new Response(
          JSON.stringify({
            filename: 'old_backend_photo.jpg',
            width: 640,
            height: 480,
            detector_mode: 'cctv',
            inference_ms: 120.5,
            people_count: 1,
            suppressed_coco_count: 0,
            weapon_model: 'weapons',
            weapon_model_status: 'ready',
            annotated_image_data_url: 'data:image/jpeg;base64,/9j/4AAQ',
            detections: [{ class_name: 'person', confidence: 0.91, bbox: [10, 20, 100, 200] }],
            weapons: [],
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      if (url === '/api/cameras') {
        return new Response(
          JSON.stringify([
            {
              id: 1,
              name: 'Demo Video',
              source_type: 'file',
              source_uri: '/tmp/demo.mp4',
              location: 'Test',
              zone_group: 'default',
              detector_mode: 'cctv',
              enabled: true,
              status: 'online',
              fps: 25,
              width: 1280,
              height: 720,
            },
          ]),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      if (url.includes('/deep-analysis')) {
        return new Response(JSON.stringify({ status: 'idle', progress: 0, message: '', timeline: [] }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        });
      }
      if (url.includes('/report')) {
        return new Response(
          JSON.stringify({
            header: {
              report_id: 'RPT-1',
              camera_name: 'Demo Video',
              source_type: 'file',
              time_range: 'Full video',
              duration_s: 10,
              generated_at: '2026-12-28T00:00:00Z',
            },
            summary: {
              unique_tracked_ids: 0,
              tracked_ids_note: 'not guaranteed unique',
              peak_people_count: 0,
              events_by_type: {},
              events_by_severity: {},
              objects_detected: [],
              possible_weapons_detected: [],
            },
            events: [],
            system_info: { fps: 0, models: [], unavailable_or_proxy_features: [] },
            limitations: [],
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      return new Response(JSON.stringify({ camera_id: 1, status: 'online', tracks: [], weapons: [] }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      });
    });

    const user = userEvent.setup();
    const { container } = render(<LiveSurveillancePage user={ADMIN_USER} />);

    await waitFor(() => expect(screen.getAllByText('Demo Video').length).toBeGreaterThan(0));

    const photoInput = container.querySelector('input[accept="image/*"]') as HTMLInputElement;
    expect(photoInput).not.toBeNull();
    const file = new File([new Uint8Array([0xff, 0xd8, 0xff])], 'old_backend_photo.jpg', {
      type: 'image/jpeg',
    });
    await user.upload(photoInput, file);

    await waitFor(() =>
      expect(screen.getByText(/Photo Analysis: old_backend_photo\.jpg/)).toBeInTheDocument()
    );
    expect(screen.getByText('Photo Report')).toBeInTheDocument();
    expect(screen.getByText(/Raw weapon boxes \(0\)/)).toBeInTheDocument();
    // Video-only controls must be hidden in photo mode
    expect(screen.queryByText('Deep Analysis')).not.toBeInTheDocument();
    expect(screen.queryByText('Set Start')).not.toBeInTheDocument();
    expect(screen.queryByText('Boxes')).not.toBeInTheDocument();
    expect(screen.queryAllByText('Demo Video')).toHaveLength(0);

    // Clearing returns to video view
    await user.click(screen.getByRole('button', { name: /clear photo/i }));
    await waitFor(() => expect(screen.getAllByText('Demo Video').length).toBeGreaterThan(0));

    expect(fetchMock).toHaveBeenCalled();
  });

  it('shows a clear error message for HEIC uploads', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(JSON.stringify([]), { status: 200, headers: { 'Content-Type': 'application/json' } })
    );
    const user = userEvent.setup();
    const { container } = render(<LiveSurveillancePage user={ADMIN_USER} />);
    await waitFor(() => expect(screen.getByText(/No cameras connected/i)).toBeInTheDocument());

    const photoInput = container.querySelector('input[accept="image/*"]') as HTMLInputElement;
    const heic = new File([new Uint8Array([1, 2, 3])], 'IMG_0001.heic', { type: 'image/heic' });
    await user.upload(photoInput, heic);

    expect(screen.getByText('Photo upload failed')).toBeInTheDocument();
    expect(screen.getByText(/HEIC\/HEIF photos are not supported/i)).toBeInTheDocument();
  });
});
