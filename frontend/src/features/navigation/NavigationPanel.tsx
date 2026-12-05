import { useMemo, useRef, useState } from 'react';
import type { Algorithm, StudyNode, TripResult } from '../../api/routeService';
import type useDrive from './useDrive';
import { algorithmName, downloadTrack, manilaTime, position, routeProgress } from './drive';
import { downloadReport } from './report';

interface Props {
  drive: ReturnType<typeof useDrive>; result: TripResult | null; baseline: TripResult | null;
  origin: StudyNode | null; destinations: StudyNode[]; busy: boolean;
}
export default function NavigationPanel({ drive, result, baseline, origin, destinations, busy }: Props) {
  const [algorithm, setAlgorithm] = useState<Algorithm>('antroute');
  const previousProgress = useRef(0);
  const trip = drive.session && drive.recording ? drive.session.predictions[drive.session.algorithm] : algorithm === 'antroute' ? result : baseline;
  const progress = useMemo(() => {
    if (!trip || !drive.fix) return null;
    const value = routeProgress(trip.route.geometry, position(drive.fix), previousProgress.current);
    previousProgress.current = value.alongM; return value;
  }, [trip, drive.fix]);
  const staleGps = !!drive.fix && drive.now - drive.fix.timestamp > 15000;
  const roadIndex = trip?.route.segments?.findIndex(s => progress && s.geometry_start <= progress.segment && s.geometry_end > progress.segment) ?? -1;
  const currentRoad = trip?.route.segments?.[roadIndex];
  const nextRoad = trip?.route.segments?.slice(roadIndex + 1).find(s => s.road_name !== currentRoad?.road_name);
  const offRoute = progress && drive.fix && progress.awayM > Math.max(50, drive.fix.accuracy * 2);
  const session = drive.session, own = session?.predictions[session.algorithm];
  const capture = trip?.decision.conditions.live_at ?? trip?.trip.departure;
  const staleTraffic = capture && Math.abs(drive.now - Date.parse(capture)) > 3600000;
  return <section className="navigation-panel" aria-label="Driving navigation">
    <h2>On-road navigation</h2>
    <div className="drive-controls">
      <button type="button" onClick={drive.watching ? drive.stopGps : drive.enableGps} disabled={drive.recording && drive.watching}>{drive.watching ? 'Disable GPS' : 'Enable GPS'}</button>
    </div>
    {drive.error && <p className="error" role="alert">{drive.error}</p>}
    {drive.storageError && <p className="error" role="alert">{drive.storageError}</p>}
    <p role="status">{drive.fix ? `GPS: ${drive.fix.latitude.toFixed(6)}, ${drive.fix.longitude.toFixed(6)} · accuracy ±${Math.round(drive.fix.accuracy)} m${staleGps ? ' · signal is stale' : ''}`
      : drive.watching ? 'Waiting for your GPS location…' : 'GPS is off.'}</p>
    {capture && <p className={staleTraffic ? 'drive-notice' : 'muted'}>Route conditions: {capture}. {staleTraffic ? 'Saved conditions are over one hour old. GPS movement does not update traffic; this is not a current-traffic prediction.' : 'GPS movement does not automatically update the route conditions.'}</p>}
    <div className="drive-controls">
      <label>Route to follow<select value={algorithm} disabled={drive.recording} onChange={event => { setAlgorithm(event.target.value as Algorithm); previousProgress.current = 0; }}>
        <option value="antroute">ANTROUTE</option><option value="cheng">Cheng baseline</option>
      </select></label>
      <button type="button" disabled={!trip || !origin || !drive.fix || staleGps || drive.recording || busy} onClick={() => origin && drive.start(algorithm, { antroute: result, cheng: baseline }, origin, destinations)}>Start drive</button>
      {drive.recording && <button type="button" onClick={drive.finish}>Finish drive</button>}
      {result && origin && <button type="button" onClick={() => downloadReport({ origin, destinations, antroute: result, cheng: baseline })}>Download route PDF</button>}
    </div>
    {progress && <p className="drive-guidance" role="status">{offRoute ? 'You are away from the selected route. Check the highlighted route before continuing.'
      : progress.remainingM < 30 ? 'Near the end of the route. Finish recording when you reach the destination.'
      : `Follow the highlighted ${algorithmName(drive.recording && session ? session.algorithm : algorithm)} route · ${(progress.remainingM / 1000).toFixed(2)} km remaining`}</p>}
    {currentRoad && !offRoute && <p>Continue on <strong>{currentRoad.road_name}</strong>{nextRoad ? `; next road: ${nextRoad.road_name}.` : '; continue toward the destination.'}</p>}
    {session && <div className="drive-record">
      <h3>{algorithmName(session.algorithm)} · {drive.recording ? 'Recording' : session.endedAt ? 'Finished' : 'Interrupted'}</h3>
      <p>{session.origin.label} → {session.destinations.map(stop => stop.label).join(' → ')}</p>
      {!drive.recording && !session.endedAt && <p className="drive-notice">This saved drive was interrupted. Download its evidence; the missing period is not recorded.</p>}
      <dl className="drive-stats">
        <div><dt>{session.interrupted ? 'Recorded time before interruption' : 'Elapsed time'}</dt><dd>{(((session.endedAt ?? (session.interrupted ? session.fixes.at(-1)?.timestamp ?? session.startedAt : drive.now)) - session.startedAt) / 60000).toFixed(1)} min</dd></div>
        <div><dt>GPS distance estimate</dt><dd>{(session.distanceM / 1000).toFixed(3)} km</dd></div>
        <div><dt>Started</dt><dd>{manilaTime(session.startedAt)}</dd></div>
        <div><dt>Original field ETA</dt><dd>{own ? manilaTime(session.startedAt + own.trip.travel_time_s * 1000) : 'Unavailable'}</dd></div>
      </dl>
      <p className="muted">{session.fixes.length} accepted points · {session.rejectedFixes} rejected fixes · {session.gaps} GPS gaps. Distance filters poor fixes and stationary jitter; record personal stops in the notes.</p>
      <label>Observer notes<textarea value={session.notes} onChange={event => drive.notes(event.target.value)} placeholder="Stops, closures, route deviations, GPS problems…" /></label>
      <div className="drive-controls">
        <button type="button" onClick={() => downloadReport({ origin: session.origin, destinations: session.destinations, ...session.predictions, session })}>Download drive PDF</button>
        <button type="button" onClick={() => downloadTrack(session)}>Download GPS evidence</button>
      </div>
    </div>}
  </section>;
}
