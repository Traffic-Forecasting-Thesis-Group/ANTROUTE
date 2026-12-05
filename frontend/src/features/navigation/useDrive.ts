import { useEffect, useRef, useState } from 'react';
import type { Algorithm, StudyNode, TripResult } from '../../api/routeService';
import { distance, position, recordFix } from './drive';
import type { DriveSession, GpsFix } from './drive';

const STORAGE = 'antroute-last-drive-v1';
function restore(): DriveSession | null {
  try {
    const value = JSON.parse(localStorage.getItem(STORAGE) ?? 'null') as DriveSession | null;
    return value && typeof value.startedAt === 'number' && Array.isArray(value.fixes) && value.predictions
      && ['antroute', 'cheng'].includes(value.algorithm) && value.origin && Array.isArray(value.destinations)
      ? { ...value, interrupted: !value.endedAt } : null;
  } catch { return null; }
}

export default function useDrive() {
  const [session, setSession] = useState<DriveSession | null>(restore);
  const [fix, setFix] = useState<GpsFix | null>(null);
  const [watching, setWatching] = useState(false);
  const [recording, setRecording] = useState(false);
  const [error, setError] = useState('');
  const [storageError, setStorageError] = useState('');
  const [now, setNow] = useState(Date.now());
  const watchId = useRef<number | null>(null);
  const active = useRef(false);
  const lastSaved = useRef(0);
  const save = (value: DriveSession) => {
    try { localStorage.setItem(STORAGE, JSON.stringify(value)); setStorageError(''); }
    catch { setStorageError('This device could not save the trip. Download the GPS evidence before leaving this page.'); }
  };
  useEffect(() => {
    if (!session) return;
    if (!recording || Date.now() - lastSaved.current > 5000) { save(session); lastSaved.current = Date.now(); }
  }, [session, recording]);
  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => { clearInterval(timer); if (watchId.current !== null) navigator.geolocation.clearWatch(watchId.current); };
  }, []);
  useEffect(() => {
    const persist = () => { if (session) save(session); };
    const warn = (event: BeforeUnloadEvent) => { if (active.current) { persist(); event.preventDefault(); } };
    window.addEventListener('pagehide', persist); window.addEventListener('beforeunload', warn);
    return () => { window.removeEventListener('pagehide', persist); window.removeEventListener('beforeunload', warn); };
  }, [session]);

  const enableGps = () => {
    if (watchId.current !== null) return;
    if (!window.isSecureContext) { setError('Location needs HTTPS on your phone. Open the secure app address and allow location access.'); return; }
    if (!navigator.geolocation) { setError('This browser does not support GPS location.'); return; }
    setError(''); setWatching(true);
    watchId.current = navigator.geolocation.watchPosition(value => {
      const c = value.coords;
      if (![c.longitude, c.latitude, c.accuracy, value.timestamp].every(Number.isFinite)) return;
      const point = { longitude: c.longitude, latitude: c.latitude, accuracy: c.accuracy, timestamp: value.timestamp,
        speed: Number.isFinite(c.speed) ? c.speed : null, heading: Number.isFinite(c.heading) ? c.heading : null };
      setFix(point); setError('');
      if (active.current) setSession(previous => previous ? recordFix(previous, point) : null);
    }, reason => {
      setError(reason.code === 1 ? 'Location permission was denied. Allow location access in your browser settings, then try again.'
        : 'GPS signal is unavailable. Move to an open area and keep this page visible.');
      if (reason.code === 1) {
        if (watchId.current !== null) navigator.geolocation.clearWatch(watchId.current);
        watchId.current = null; setWatching(false);
      }
    }, { enableHighAccuracy: true, maximumAge: 0, timeout: 15000 });
  };
  const stopGps = () => {
    if (active.current) return;
    if (watchId.current !== null) navigator.geolocation.clearWatch(watchId.current);
    watchId.current = null; setWatching(false); setFix(null);
  };
  const start = (algorithm: Algorithm, predictions: DriveSession['predictions'], origin: StudyNode, destinations: StudyNode[]) => {
    const trip: TripResult | null = predictions[algorithm];
    if (!trip || !fix || Date.now() - fix.timestamp > 15000 || fix.accuracy > 50) { setError('Wait for a fresh GPS location with accuracy within 50 m before starting.'); return; }
    if (distance(position(fix), [origin.longitude, origin.latitude]) > 150) { setError('Move within 150 m of the selected start point before starting this drive.'); return; }
    if (session && !window.confirm('Start a new drive? Download the previous drive evidence first. The previous saved drive will be replaced.')) return;
    const startedAt = Date.now();
    setSession({ id: `trip_${algorithm}_${startedAt}`,
      algorithm, predictions, origin, destinations, startedAt, endedAt: null, fixes: [{ ...fix, timestamp: startedAt }],
      distanceM: 0, rejectedFixes: 0, gaps: 0, notes: '' });
    active.current = true; setRecording(true); setError('');
  };
  const finish = () => {
    active.current = false; setRecording(false);
    setSession(previous => previous ? { ...previous, endedAt: Date.now() } : null);
  };
  const notes = (value: string) => setSession(previous => previous ? { ...previous, notes: value } : null);
  return { fix, watching, recording, session, error, storageError, now, enableGps, stopGps, start, finish, notes };
}
