import type { Algorithm, StudyNode, TripResult } from '../../api/routeService';

export type Coordinate = [number, number]; // longitude, latitude
export interface GpsFix { longitude: number; latitude: number; accuracy: number; timestamp: number; speed: number | null; heading: number | null }
export interface DriveSession {
  id: string; algorithm: Algorithm; startedAt: number; endedAt: number | null;
  origin: StudyNode; destinations: StudyNode[];
  predictions: { antroute: TripResult | null; cheng: TripResult | null };
  fixes: GpsFix[]; distanceM: number; rejectedFixes: number; gaps: number; notes: string;
  interrupted?: boolean;
}
export const position = (fix: GpsFix): Coordinate => [fix.longitude, fix.latitude];
export const radians = (x: number) => x * Math.PI / 180;
export function distance(a: Coordinate, b: Coordinate): number {
  const q = Math.sin(radians(b[1] - a[1]) / 2) ** 2 + Math.cos(radians(a[1])) * Math.cos(radians(b[1])) * Math.sin(radians(b[0] - a[0]) / 2) ** 2;
  return 6371008.8 * 2 * Math.asin(Math.min(1, Math.sqrt(q)));
}

/** Project GPS onto an ordered route, retaining progress on loops and shared roads. */
export function routeProgress(geometry: Coordinate[], point: Coordinate, previousM = 0) {
  let along = 0, best = { alongM: 0, awayM: Infinity, remainingM: 0, segment: 0 };
  for (let i = 1; i < geometry.length; i++) {
    const a = geometry[i - 1], b = geometry[i], scale = Math.cos(radians(point[1]));
    const ax = (a[0] - point[0]) * scale, ay = a[1] - point[1];
    const dx = (b[0] - a[0]) * scale, dy = b[1] - a[1];
    const fraction = Math.max(0, Math.min(1, -(ax * dx + ay * dy) / (dx * dx + dy * dy || 1)));
    const length = distance(a, b), progress = along + length * fraction;
    const away = distance(point, [a[0] + (b[0] - a[0]) * fraction, a[1] + (b[1] - a[1]) * fraction]);
    // Avoid jumping to a later visit to the same junction. Distance wins except near ties.
    if (away < best.awayM - 5 || (Math.abs(away - best.awayM) <= 5 && Math.abs(progress - previousM) < Math.abs(best.alongM - previousM)))
      best = { alongM: progress, awayM: away, remainingM: 0, segment: i - 1 };
    along += length;
  }
  return { ...best, remainingM: Math.max(0, along - best.alongM), totalM: along };
}

/** Reject poor fixes and implausible jumps; apply an accuracy-based deadband to stationary jitter. */
export function recordFix(session: DriveSession, fix: GpsFix): DriveSession {
  const last = session.fixes.at(-1);
  if (fix.timestamp < session.startedAt || (last && fix.timestamp <= last.timestamp)) return session;
  const dt = last ? (fix.timestamp - last.timestamp) / 1000 : 0;
  if (last && dt < 1) return session;
  const step = last ? distance(position(last), position(fix)) : 0;
  if (fix.accuracy > 50 || (last && step / dt > 55)) return { ...session, rejectedFixes: session.rejectedFixes + 1 };
  // Keep the last accepted point as the distance anchor until movement exceeds uncertainty.
  if (last && step < Math.max(3, (last.accuracy + fix.accuracy) / 2) && dt < 30) return session;
  return { ...session, fixes: [...session.fixes, fix], distanceM: session.distanceM + step,
    gaps: session.gaps + (dt > 30 ? 1 : 0) };
}

export const manilaTime = (time: number) => new Date(time).toLocaleString('en-PH', { timeZone: 'Asia/Manila', hour12: false });
export const algorithmName = (algorithm: Algorithm) => algorithm === 'antroute' ? 'ANTROUTE' : 'Cheng baseline';
export function download(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob), link = document.createElement('a');
  link.href = url; link.download = name; link.click(); window.setTimeout(() => URL.revokeObjectURL(url), 30000);
}
export function downloadTrack(session: DriveSession) {
  const rows = ['timestamp_utc,latitude,longitude,accuracy_m,speed_mps,heading_deg', ...session.fixes.map(f =>
    [new Date(f.timestamp).toISOString(), f.latitude, f.longitude, f.accuracy, f.speed ?? '', f.heading ?? ''].join(','))];
  download(new Blob([rows.join('\r\n')], { type: 'text/csv;charset=utf-8' }), `${session.id}_gps.csv`);
  download(new Blob([JSON.stringify(session, null, 2)], { type: 'application/json' }), `${session.id}_evidence.json`);
}
