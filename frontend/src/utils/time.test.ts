import { describe, expect, it } from 'vitest';
import { formatIST, formatISTTime } from './time';

describe('IST time formatting', () => {
  it('converts UTC timestamps with or without Z into Asia/Kolkata IST', () => {
    expect(formatIST('2026-12-27T10:00:00Z')).toContain('15:30:00 IST');
    expect(formatIST('2026-12-27T10:00:00')).toContain('15:30:00 IST');
    expect(formatISTTime('2026-12-27T10:00:00')).toBe('15:30:00 IST');
    expect(formatIST(null)).toBe('Never');
  });
});
