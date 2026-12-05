import { useEffect, useMemo, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { RouteError, explainRoute, loadLiveStatus, loadNetwork, planTrip, snapNode } from './api/routeService';
import type { DataMode, LiveStatus, NetworkInfo, RoadSelection, StudyNode, TripResult } from './api/routeService';
import RouteMap, { BASELINE_COLOR, ROUTE_COLOR } from './features/map/RouteMap';
import PlaceInput from './features/trip/PlaceInput';
import CostBreakdown from './features/trip/CostBreakdown';
import DatasetExplorer from './features/study/DatasetExplorer';
import StatisticalComparison from './features/study/StatisticalComparison';
import type { DatasetMap, RouteExplanation } from './api/routeService';
import RouteExplanationPanel, { COSTLIER_COLOR, MISSED_COLOR } from './features/map/RouteExplanation';
import useDrive from './features/navigation/useDrive';
import NavigationPanel from './features/navigation/NavigationPanel';

const features = ['Distance', 'Traffic Congestion', 'Travel Time', 'Number of Intersections', 'Traffic Signal', 'Road Type', 'Time of Day', 'Weather', 'Flood Risk', 'Road Capacity'];
const cities = ['San Juan', 'Manila', 'Mandaluyong', 'Makati', 'Pasig'];
const emptyGeometry: [number, number][] = [];
const emptyBoundaries = {};
const emptyClosures: RoadSelection[] = [];
const seconds = (milliseconds: number) => `${(milliseconds / 1000).toFixed(2)} s`;
// Each search outcome in its own words; a time-limited search that found a route is a result, not an error.
const failureText = (reason: Error) => {
  const outcome = reason instanceof RouteError ? reason.outcome : '';
  if (outcome === 'no_feasible_route') return 'No route exists under these conditions; the closures may disconnect the origin from the destination.';
  if (outcome === 'search_time_limit') return 'The search reached its time budget before finding any route. Connectivity is not disproved; try again or simplify the trip.';
  if (outcome === 'search_exhausted') return 'The search found no route within its limits. Connectivity is not disproved.';
  if (outcome === 'data_unavailable') return `Required study data is unavailable: ${reason.message}`;
  return reason.message;
};
const STOP_REASONS: Record<string, string> = {
  converged: 'converged', iteration_limit: 'iteration limit reached (not converged)', time_limit: 'time budget reached (best route so far)',
  search_exhausted: 'search failed', no_feasible_route: 'no feasible route',
};
// Paired difference of the statistical treatment, d = C_baseline − C_ANTROUTE; lower is better, so d > 0 favours ANTROUTE.
const pairedDifference = (proposed: number | null, baseline: number | null, show: (value: number) => string) => {
  if (proposed === null || baseline === null) return 'Not paired: a run did not converge';
  const difference = baseline - proposed;
  if (difference === 0) return 'd = 0 · no difference';
  return `d = ${difference > 0 ? '+' : '−'}${show(Math.abs(difference))} · favours ${difference > 0 ? 'ANTROUTE' : 'baseline'}`;
};
const convergenceText = ({ iterations_to_convergence: n, stop_reason: stop, mean_iterations_to_convergence: mean, searches_not_converged: missed }: TripResult['evaluation']['convergence']) =>
  `${n === null ? `Not converged: ${STOP_REASONS[stop] ?? stop}` : `Converged at ${n} iteration${n === 1 ? '' : 's'}`}${mean === null ? '' : ` (all searches: ${mean.toFixed(1)})`}${missed ? ` · ${missed} search${missed === 1 ? '' : 'es'} not converged` : ''}`;
/** "2026-10-22T08:15:00+08:00" -> "Thu, Oct 22 · 08:15" (the capture's own Asia/Manila clock). */
const captureLabel = (iso: string) => {
  const day = new Date(`${iso.slice(0, 10)}T00:00:00`);
  return `${day.toLocaleDateString('en-US', { weekday: 'short', month: 'short', day: 'numeric' })} · ${iso.slice(11, 16)}`;
};
const closeIcon = <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18" stroke="currentColor" strokeWidth="2" strokeLinecap="round" /></svg>;
/** The named road the trip spends the most segments on, for the route card title. */
const mainRoad = (trip: TripResult) => {
  const counts = new Map<string, number>();
  trip.route.road_names.filter(name => !/^\d/.test(name)).forEach(name => counts.set(name, (counts.get(name) ?? 0) + 1));
  return [...counts].sort((a, b) => b[1] - a[1])[0]?.[0] ?? 'unnamed roads';
};

function CostHistory({ values, caption, color, marker }: { values: (number | null)[]; caption: string; color: string; marker: number | null }) {
  const costs = values.filter((value): value is number => value !== null);
  if (!costs.length) return null;
  const high = Math.max(...costs), low = Math.min(...costs);
  const x = (i: number) => 20 + i / Math.max(values.length - 1, 1) * 560;
  const points = values.flatMap((value, i) => value === null ? [] : [`${x(i)},${110 - (value - low) / (high - low || 1) * 90}`]).join(' ');
  return <figure>
    <figcaption>{caption}</figcaption>
    <svg viewBox="0 0 600 140" role="img" aria-label={`${caption}: best cost over ${values.length} iterations, ${marker === null ? 'not converged' : `converged at iteration ${marker}`}`}>
      <path d="M20 15V115H585" fill="none" stroke="#cbd5e1" />
      {marker !== null && <line x1={x(marker - 1)} x2={x(marker - 1)} y1="15" y2="115" stroke={color} strokeDasharray="4 4" />}
      <polyline points={points} fill="none" stroke={color} strokeWidth="3" />
      <text x="20" y="135" fontSize="11">Iteration 1</text>
      <text x={marker === null ? 380 : Math.min(x(marker - 1) + 4, 470)} y="28" fontSize="11">{marker === null ? 'Not converged (iteration limit)' : `Converged at ${marker}`}</text>
      <text x="510" y="135" fontSize="11">Iteration {values.length}</text>
    </svg>
    <p className="muted">Best cost (own objective): {low.toFixed(4)} – {high.toFixed(4)}</p>
  </figure>;
}

export default function App() {
  const drive = useDrive();
  const dataMode: DataMode = 'live';
  const live = true;
  const [liveStatus, setLiveStatus] = useState<LiveStatus | null>(null);
  const liveReady = !!liveStatus?.ready;
  const liveAt = liveStatus?.latest_capture ?? null;
  const [network, setNetwork] = useState<NetworkInfo | null>(null);
  const [origin, setOrigin] = useState<StudyNode | null>(null);
  const [originKey, setOriginKey] = useState(0);
  const [destination, setDestination] = useState<StudyNode | null>(null);
  const [destinationKey, setDestinationKey] = useState(0);
  const chosenStops = destination ? [destination] : [];
  const [pickMode, setPickMode] = useState<'origin' | 'destination'>('origin');
  const [result, setResult] = useState<TripResult | null>(null);
  const [baseline, setBaseline] = useState<TripResult | null>(null);
  const [error, setError] = useState('');
  const [baselineError, setBaselineError] = useState('');
  const [busy, setBusy] = useState(false);
  const [baselineBusy, setBaselineBusy] = useState(false);
  const [picking, setPicking] = useState(false);
  const [loading, setLoading] = useState(true);
  const [statusesLoaded, setStatusesLoaded] = useState(false);
  const [datasetMap, setDatasetMap] = useState<DatasetMap | null>(null);
  const [explanation, setExplanation] = useState<RouteExplanation | null>(null);
  const explanationNote = '';
  const [focusedStretch, setFocusedStretch] = useState<number | null>(null);
  const activeRequest = useRef<AbortController | null>(null);
  // Weather and provider-reported closures are resolved by the captured conditions.
  const conditions = useMemo(() => ({
    departure_date: liveAt?.slice(0, 10) ?? '', time_of_day: Number(liveAt?.slice(11, 13) ?? 0),
    weather: 'live', live_at: liveAt, closed_road_ids: [],
  }), [liveAt]);

  useEffect(() => {
    const controller = new AbortController();
    loadLiveStatus(controller.signal).catch(() => null).then(status => {
      if (!controller.signal.aborted) { setLiveStatus(status); setStatusesLoaded(true); }
    });
    return () => { controller.abort(); activeRequest.current?.abort(); };
  }, []);
  useEffect(() => {
    if (!statusesLoaded || !liveReady) { if (statusesLoaded) setLoading(false); return; }
    const controller = new AbortController();
    setLoading(true);
    loadNetwork(controller.signal, dataMode).then(setNetwork).catch((reason: Error) => {
      if (reason.name !== 'AbortError') setError(reason.message);
    }).finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [statusesLoaded, liveReady, dataMode]);
  useEffect(() => {
    if (!liveReady) return;
    const timer = window.setInterval(() => {
      loadLiveStatus().then(status => setLiveStatus(previous =>
        status.ready && (status.latest_capture !== previous?.latest_capture || (!previous?.latest?.segments && !!status.latest?.segments))
          ? status : previous)).catch(() => undefined);
    }, 60000);
    return () => window.clearInterval(timer);
  }, [liveReady]);

  const invalidate = () => {
    activeRequest.current?.abort(); activeRequest.current = null;
    setResult(null); setBaseline(null); setError(''); setBaselineError('');
    setBusy(false); setBaselineBusy(false); setExplanation(null); setFocusedStretch(null);
  };
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!origin || !destination) { setError('Choose the start location and destination from the search results or map.'); return; }
    if (!liveAt) { setError('No traffic capture is available for this route.'); return; }
    if (origin.id === destination.id) { setError('The destination must differ from the start location.'); return; }
    invalidate();
    const controller = new AbortController(); activeRequest.current = controller;
    setBusy(true);
    let recommended: TripResult;
    try {
      recommended = await planTrip('antroute', origin.id, [destination.id], conditions, 0, [], controller.signal);
      setResult(recommended);
    } catch (reason) {
      if (reason instanceof Error && reason.name !== 'AbortError') setError(failureText(reason));
      return;
    } finally { if (!controller.signal.aborted) setBusy(false); }
    setBaselineBusy(true);
    try { setBaseline(await planTrip('cheng', origin.id, [destination.id], conditions, 0, [], controller.signal)); }
    catch (reason) { if (reason instanceof Error && reason.name !== 'AbortError') setBaselineError(failureText(reason)); }
    finally { if (!controller.signal.aborted) setBaselineBusy(false); }
    try { setExplanation(await explainRoute(recommended.decision.search_id, controller.signal)); }
    catch { setExplanation(null); }
  };
  const pickPoint = async (latitude: number, longitude: number) => {
    setPicking(true); setError('');
    try {
      const node = await snapNode(latitude, longitude);
      if (pickMode === 'origin') setOrigin(node); else setDestination(node);
      invalidate();
    } catch (reason) { if (reason instanceof Error) setError(reason.message); }
    finally { setPicking(false); }
  };
  const disabled = busy || baselineBusy || picking || !network || drive.recording;
  const runs = [result && { name: 'ANTROUTE', color: ROUTE_COLOR, trip: result },
    baseline && { name: 'Baseline IACO', color: BASELINE_COLOR, trip: baseline }]
    .filter((run): run is { name: string; color: string; trip: TripResult } => !!run);

  return <>
    <header className="topbar">
      <a className="logo" href="#planner" aria-label="ANTRoute home"><img src="/logo-no-bg.png" alt="" /><span>ANT<b>Route</b></span></a>
      <nav aria-label="Sections"><a href="#planner">Planner</a><a href="#evaluation">Evaluation</a><a href="#features">Routing features</a><a href="#dataset">Dataset</a></nav>
      <span className="topbar-note">Ant Colony Optimization</span>
    </header>
    <div className="shell">
        <aside className="sidebar planner" id="planner">
          <h2>Plan a route</h2>
          {loading && <p role="status">Loading the study network…</p>}
          {statusesLoaded && !liveReady && <p className="error" role="alert">{liveStatus?.message ?? 'HERE traffic data is unavailable. Please try again later.'}</p>}
          <form onSubmit={submit}>
            <fieldset disabled={disabled}>
              <div className="form-section first">
                <p className="field-label" aria-hidden="true">Origin</p>
                <PlaceInput key={`origin-${originKey}`} label="Start location" marker="origin" placeholder="Enter start location" value={origin}
                  onSelect={node => { setOrigin(node); invalidate(); }}
                  actions={<button type="button" className="icon-button" aria-label="Clear start location" onClick={() => { setOrigin(null); setOriginKey(key => key + 1); invalidate(); }}>{closeIcon}</button>} />
                <p className="field-label" aria-hidden="true">Destination</p>
                <PlaceInput key={`destination-${destinationKey}`} label="Destination 1" marker={1} placeholder="Enter destination" value={destination}
                  onSelect={node => { setDestination(node); invalidate(); }}
                  actions={<button type="button" className="icon-button" aria-label="Clear destination" onClick={() => { setDestination(null); setDestinationKey(key => key + 1); invalidate(); }}>{closeIcon}</button>} />
              </div>
              <button type="submit">{busy ? 'Running ANTROUTE…' : baselineBusy ? 'Running baseline…' : 'Calculate route'}</button>
            </fieldset>
          </form>
          {error && <p className="error" role="alert">{error}</p>}
          <NavigationPanel drive={drive} result={result} baseline={baseline} origin={origin} destinations={chosenStops}
            busy={busy || baselineBusy || picking} />
        </aside>
      <main className="content">
        <div className="page-title"><div><h1>ROUTE PLANNER</h1><p>{cities.join(' · ')}</p></div><span className="badge" title={liveAt ? `Latest capture: ${captureLabel(liveAt)} · Asia/Manila` : undefined}>{live ? `HERE traffic · ${liveStatus?.collector?.enabled ? 'Live collection' : 'Saved capture'}` : 'Five-city study'}</span></div>
        <section className="card map-card" id="route-map">
          <div className="map-head">
            <h2>Route within the study area</h2>
            <div className="map-toolbar" role="group" aria-label="Map selection mode">{(['origin', 'destination'] as const).map(mode => <button type="button" key={mode} disabled={disabled} aria-pressed={pickMode === mode} onClick={() => setPickMode(mode)}>{`Set ${mode}`}</button>)}</div>
          </div>
          <p className="muted" role="status">{picking ? 'Finding the nearest study road…' : `Click the map to choose the ${pickMode}.`}</p>
          <div className="map">
            <RouteMap geometry={result?.route.geometry ?? emptyGeometry} baselineGeometry={baseline?.route.geometry ?? emptyGeometry} boundaries={network?.boundaries ?? emptyBoundaries} origin={origin} destinations={chosenStops} closures={emptyClosures} datasetMap={datasetMap} explanation={explanation} focusedStretch={focusedStretch} onFocusStretch={setFocusedStretch} onPick={pickPoint} disabled={disabled}
              navigationFix={drive.fix} followLocation gpsTrail={drive.session?.fixes ?? []} />
            <ul className="map-legend" aria-label="Map legend">
              <li><i className="line" style={{ background: ROUTE_COLOR }} />ANTROUTE{result ? ` · ${(result.evaluation.distance_travel_m / 1000).toFixed(2)} km` : ''}</li>
              <li><i className="line" style={{ background: BASELINE_COLOR }} />Baseline IACO{baseline ? ` · ${(baseline.evaluation.distance_travel_m / 1000).toFixed(2)} km` : baselineBusy ? ' · running…' : ''}</li>
              <li><i className="dot" style={{ background: '#15803d' }} />Start location</li>
              <li><i className="dot" style={{ background: '#be123c' }} />Destination</li>
              {explanation && explanation.stretches.length > 0 && <><li><i className="line dashed" style={{ borderColor: MISSED_COLOR }} />Better road the ants never found</li><li><i className="line dashed" style={{ borderColor: COSTLIER_COLOR }} />Shorter road, worse on the ten features</li></>}
            </ul>
          </div>
          {datasetMap && <><p className="muted">{datasetMap.segment_count.toLocaleString()} road segments included in the study area, colored by city.</p><div className="feature-list">{datasetMap.bands.map(band => <span key={band.label} style={{ color: band.color }}>{band.label}: {band.lines.length.toLocaleString()}</span>)}</div></>}
          <p className="muted">{result ? `${result.route.road_ids.length} road segments driven by ANTROUTE, including any re-routing.` : 'Search road names or select points on the map.'} Blue boundaries mark the study area.</p>
          {explanation && <RouteExplanationPanel explanation={explanation} note={explanationNote} hour={conditions.time_of_day} onShow={index => { setFocusedStretch(index); document.getElementById('route-map')?.scrollIntoView({ behavior: 'smooth' }); }} />}
          <p className="attribution">Roads and boundaries © <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">OpenStreetMap contributors</a>. Flood hazard source: Project NOAH.</p>
        </section>
      {runs.length > 0 && <section className="card route-summary">
        <h2>Route summary</h2>
          <div className="route-cards">
            {runs.map((run, index) => <article key={run.name} className={index === 0 ? 'route-card proposed' : 'route-card'}>
              <span className="route-badge" style={{ color: run.color }}>{index === 0 ? 'Recommended route' : 'Baseline route'}</span>
              <h4>{run.name}</h4>
              <p className="route-via">Via {mainRoad(run.trip)}</p>
              <dl>
                <div><dt>Travel time</dt><dd>{(run.trip.trip.travel_time_s / 60).toFixed(0)} min</dd></div>
                <div><dt>Distance</dt><dd>{(run.trip.evaluation.distance_travel_m / 1000).toFixed(1)} km</dd></div>
                <div><dt>Path cost</dt><dd>{run.trip.evaluation.path_cost.toFixed(2)}</dd></div>
              </dl>
              {run.trip.evaluation.convergence.stop_reason === 'time_limit' && <p className="muted">Best route found within the search time budget.</p>}            </article>)}
            {!baseline && <article className="route-card pending"><span className="route-badge" style={{ color: BASELINE_COLOR }}>Baseline route</span><h4>Baseline IACO</h4><p className="route-via">{baselineBusy ? 'Running on the same trip…' : baselineError ? 'Not available' : '–'}</p></article>}
          </div>
      </section>}
      <section className="card evaluation" id="evaluation">
        <h2>Evaluation of this trip</h2>
        {runs.length ? <>
          <p className="muted" id="trip-measures">Both algorithms drive the same trip, departure and mid-trip changes with the same search kernel; only their edge costs and re-planning rules differ.
            Path cost is the common evaluation cost: the CRITIC ten-criterion cost of each road when entered, for both. ACO search time is the search alone; response time is the whole request.
            Convergence behavior: N<sub>conv</sub> is the iteration at which the best path cost had not improved over a 20-iteration window (Aadil et al., 2016); a search that hits its iteration limit or time budget first is reported as such.
            Lower is better for every measure. One trip is a single pair; the significance test is in the statistical comparison below.</p>
          <div className="audit-table"><table><thead><tr><th>Measure</th>{runs.map(run => <th key={run.name}><span className="legend-dot" style={{ background: run.color }} />{run.name}</th>)}{!baseline && <th>Baseline IACO</th>}<th>Paired difference (baseline − ANTROUTE)</th></tr></thead><tbody>
            {([
              ['Distance travelled', trip => `${(trip.evaluation.distance_travel_m / 1000).toFixed(3)} km`, trip => trip.evaluation.distance_travel_m, value => `${(value / 1000).toFixed(3)} km`],
              ['Path cost', trip => trip.evaluation.path_cost.toFixed(4), trip => trip.evaluation.path_cost, value => value.toFixed(4)],
              ['ACO search time', trip => seconds(trip.evaluation.search_time_ms), trip => trip.evaluation.search_time_ms, seconds],              ['Convergence behavior', trip => convergenceText(trip.evaluation.convergence), trip => trip.evaluation.convergence.iterations_to_convergence, value => `${value} iteration${value === 1 ? '' : 's'}`],
            ] as [string, (trip: TripResult) => string, (trip: TripResult) => number | null, (value: number) => string][]).map(([name, show, value, unit]) => <tr key={name}><th scope="row">{name}</th>
              {runs.map(run => <td key={run.name}>{show(run.trip)}</td>)}{!baseline && <td>{baselineBusy ? 'Running…' : '–'}</td>}
              <td>{result && baseline ? pairedDifference(value(result), value(baseline), unit) : '–'}</td></tr>)}
          </tbody></table></div>
          {baselineError && <p className="error" role="alert">Baseline: {baselineError}</p>}
          <CostBreakdown runs={runs} />
          <div className="chart-pair">{runs.map(run => <CostHistory key={run.name} caption={`${run.name}: initial search`} color={run.color}
            values={run.trip.evaluation.convergence.searches[0].best_cost_by_iteration} marker={run.trip.evaluation.convergence.iterations_to_convergence} />)}</div>
          {runs.some(run => run.trip.trip.changes_without_replanning.length > 0) && <p className="muted">Changes that did not require re-routing: {runs.map(run => run.trip.trip.changes_without_replanning.map(change => `${run.name} at minute ${change.at_minute.toFixed(1)} (${change.change})`).join('; ')).filter(Boolean).join('; ')}.</p>}
          {result && <details><summary>Roads driven by ANTROUTE</summary><p>{result.route.road_names.filter((name, index, array) => index === 0 || name !== array[index - 1]).join(' → ')}</p></details>}
        </> : <p className="muted">Distance travelled, path cost, ACO search time and convergence behavior appear for both algorithms after a completed trip.</p>}
      </section>
      <StatisticalComparison mode={dataMode} />
      <section className="card" id="features"><h2>Routing features</h2><div className="feature-list">{features.map(feature => <span key={feature}>{feature}</span>)}</div>
        <details className="source-details"><summary>Where each feature and estimate comes from</summary>
          <div className="audit-table"><table><thead><tr><th>Feature</th><th>Classification</th><th>Basis and assumptions</th><th>Reference</th></tr></thead><tbody>
            {Object.entries(network?.data_quality.estimation_registry ?? {}).map(([name, entry]) => <tr key={name}><th scope="row">{name.replaceAll('_', ' ')}</th><td>{entry.classification.replaceAll('_', ' ')}</td><td>{entry.basis}</td><td>{entry.source.startsWith('https://') ? <a href={entry.source} target="_blank" rel="noreferrer">Source</a> : entry.source}</td></tr>)}
          </tbody></table></div>
        </details>
        <details className="source-details"><summary>Data sources and estimate limitations</summary><ul>{network?.data_quality.limitations.map(item => <li key={item}>{item}</li>)}</ul></details>
      </section>
      <div id="dataset">{network && <DatasetExplorer conditions={conditions} mode={dataMode} onMap={setDatasetMap} disabled={disabled} />}</div>
      </main>
    </div>
  </>;
}
