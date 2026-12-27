const istDateTimeFormatter = new Intl.DateTimeFormat('en-IN', {
  timeZone: 'Asia/Kolkata',
  day: '2-digit',
  month: 'short',
  year: 'numeric',
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
  hour12: false,
});

const istTimeFormatter = new Intl.DateTimeFormat('en-IN', {
  timeZone: 'Asia/Kolkata',
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
  hour12: false,
});

function parseTimestamp(value: string): Date {
  // SQLite/FastAPI may emit naive UTC ISO strings without a trailing Z or offset.
  const hasTz = /(Z|[+-]\d{2}:\d{2})$/i.test(value.trim());
  return new Date(hasTz ? value : `${value.trim()}Z`);
}

export function formatIST(value?: string | null): string {
  if (!value) return 'Never';
  const d = parseTimestamp(value);
  if (Number.isNaN(d.getTime())) return 'Invalid time';
  return `${istDateTimeFormatter.format(d)} IST`;
}

export function formatISTTime(value?: string | null): string {
  if (!value) return '—';
  const d = parseTimestamp(value);
  if (Number.isNaN(d.getTime())) return 'Invalid time';
  return `${istTimeFormatter.format(d)} IST`;
}
