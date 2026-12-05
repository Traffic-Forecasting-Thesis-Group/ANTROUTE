import type { StudyNode, TripResult } from '../../api/routeService';
import { algorithmName, download, manilaTime } from './drive';
import type { Coordinate, DriveSession } from './drive';

interface Report { origin: StudyNode; destinations: StudyNode[]; antroute: TripResult | null; cheng: TripResult | null; session?: DriveSession | null }
const ascii = (value: string) => value.normalize('NFKD').replace(/[\u0300-\u036f]/g, '').replace(/[\u2010-\u2015]/g, '-').replace(/[^\x20-\x7e]/g, ' ');
const escape = (value: string) => ascii(value).replace(/([\\()])/g, '\\$1');
const label = (value: string) => value.replaceAll('_', ' ');

/** A self-contained, paginated PDF with standard fonts and vector route geometry. No online service receives GPS data. */
export function makeReport(report: Report): Blob {
  const pages: string[] = []; let content = '', y = 790;
  const nextPage = () => { if (content) pages.push(content); content = ''; y = 790; };
  const line = (value: string, size = 10) => {
    const words = ascii(value).split(/\s+/); let row = '';
    const emit = () => {
      if (y < 48) nextPage();
      content += `BT /F1 ${size} Tf 42 ${y} Td (${escape(row)}) Tj ET\n`; y -= size + 5; row = '';
    };
    for (const word of words) {
      // Split long search IDs and road IDs as well as ordinary prose.
      const chunks = word.match(/.{1,78}/g) ?? [''];
      for (const chunk of chunks) { if ((row + chunk).length > (size > 12 ? 55 : 88)) emit(); row += (row ? ' ' : '') + chunk; }
    }
    emit();
  };
  const title = (value: string) => { y -= 8; line(value, 14); };
  line('ANTROUTE and Cheng - route and driving report', 16);
  line(`Exported: ${manilaTime(Date.now())} (Asia/Manila)`);
  line(`Start: ${report.origin.label} | ${report.origin.id} | ${report.origin.latitude}, ${report.origin.longitude}`);
  report.destinations.forEach((stop, i) => line(`Destination ${i + 1}: ${stop.label} | ${stop.id} | ${stop.latitude}, ${stop.longitude}`));
  line('Predictions are model estimates. Actual measurements are listed separately. GPS distance is approximate.');

  const trips = [report.antroute, report.cheng].filter((t): t is TripResult => !!t);
  for (const trip of trips) {
    title(algorithmName(trip.algorithm.name));
    const d = trip.decision;
    line(`Search ID: ${d.search_id}`); line(`Calibration: ${d.calibration_id} | seed ${d.seed} | contract ${d.contract_version}`);
    line(`Condition snapshot: ${d.snapshot_id}`);
    line(`Traffic capture: ${d.conditions.live_at ?? trip.trip.departure} | weather: ${d.conditions.weather}`);
    line(`Closed road IDs: ${d.conditions.closed_road_ids.join(', ') || 'none'}`);
    const capture = Date.parse(d.conditions.live_at ?? trip.trip.departure);
    if (Math.abs(Date.now() - capture) > 3600000) line('SAVED / OLD CONDITIONS: This prediction is not based on present-day traffic. GPS tracking does not refresh traffic.');
    line(`Predicted distance: ${(trip.evaluation.distance_travel_m / 1000).toFixed(3)} km`);
    line(`Predicted duration: ${(trip.trip.travel_time_s / 60).toFixed(2)} minutes`);
    line(`Model departure: ${trip.trip.departure}`);
    line(`Model arrival: ${manilaTime(Date.parse(trip.trip.departure) + trip.trip.travel_time_s * 1000)}`);
    line(`Post-selection common evaluation cost: ${trip.evaluation.path_cost.toFixed(6)}`);
    line(`Native objective: ${d.native_objective} | native departure cost: ${d.native_cost.toFixed(6)}`);
    line(`Search time: ${trip.evaluation.search_time_ms.toFixed(1)} ms | stopping: ${trip.evaluation.convergence.stop_reason}`);
    if (trip.algorithm.name === 'cheng') {
      title('Cheng routing objective - 3 criteria');
      line('Distance: 63.7%; travel time: 25.8%; estimated traffic flow: 10.5%.');
      line('Routing cost = 0.637 x distance / distance reference + 0.258 x travel time / time reference + 0.105 x estimated flow / flow reference.');
      line('References are frozen development values. Traffic flow is an inverse-BPR estimate, not a measured vehicle count.');
      line('Cheng does not use the ten CRITIC weights to select its route. The separate common evaluation below scores the already selected route for comparison.');
    } else {
      title('ANTROUTE routing objective - 10 criteria');
      line('ANTROUTE selects its route using the ten-criterion CRITIC objective. Each criterion is scaled by its development maximum and multiplied by its fixed CRITIC weight.');
      line('The detailed criterion values and contributions are listed in the common evaluation section below.');
    }
    title('Road sequence');
    line(trip.route.road_names.filter((name, i, array) => i === 0 || name !== array[i - 1]).join(' -> '));
    line(`Road IDs: ${trip.route.road_ids.join(', ')}`);
  }

  nextPage();
  title('Common evaluation after route selection');
  line('This section applies the same ten-criterion scoring rule to each selected path for study comparison. It is separate from the algorithms\' routing objectives.');
  line('ANTROUTE routes with 10 criteria. Cheng routes with 3 criteria. A ten-criterion assessment of Cheng\'s selected path does not mean Cheng optimized those ten criteria.');
  line('Native routing costs use different objectives and should not be compared directly across models. The common evaluation score is the shared comparison measure.');
  for (const trip of trips) {
    title(`${algorithmName(trip.algorithm.name)} - common evaluation breakdown`);
    line(`Common evaluation total: ${trip.evaluation.path_cost.toFixed(6)}`);
    trip.contributions.forEach(item => {
      line(`${label(item.feature)}: ${item.route_value.toPrecision(6)} ${item.unit}; common evaluation weight ${item.weight.toFixed(6)}; contribution ${item.contribution.toFixed(6)}`);
      line(`Basis: ${item.classification}; ${item.basis}`);
      line(`Sources: ${Object.entries(item.data_sources).map(([s, n]) => `${s} (${n})`).join('; ')}`);
    });
  }

  const session = report.session;
  if (session) {
    title(`Actual drive: ${algorithmName(session.algorithm)}`);
    line(`Run ID: ${session.id}`);
    line(`Started: ${manilaTime(session.startedAt)}`);
    line(`Finished: ${session.endedAt ? manilaTime(session.endedAt) : 'NOT FINISHED - provisional / interrupted record'}`);
    const duration = ((session.endedAt ?? (session.interrupted ? session.fixes.at(-1)?.timestamp ?? session.startedAt : Date.now())) - session.startedAt) / 60000;
    line(`Recorded elapsed time: ${duration.toFixed(2)} minutes (includes traffic and personal stops)`);
    line(`GPS distance estimate: ${(session.distanceM / 1000).toFixed(3)} km`);
    line(`Accepted GPS points: ${session.fixes.length}; rejected fixes: ${session.rejectedFixes}; gaps over 30 s: ${session.gaps}`);
    const own = session.predictions[session.algorithm];
    if (own) {
      line(`Field arrival estimate using frozen duration: ${manilaTime(session.startedAt + own.trip.travel_time_s * 1000)}`);
      if (session.endedAt) {
        line(`Duration error (actual - predicted): ${(duration - own.trip.travel_time_s / 60).toFixed(2)} minutes`);
        line(`Absolute duration error: ${Math.abs(duration - own.trip.travel_time_s / 60).toFixed(2)} minutes`);
        line(`Distance error (GPS - predicted): ${((session.distanceM - own.evaluation.distance_travel_m) / 1000).toFixed(3)} km`);
      }
    }
    line(`Observer notes: ${session.notes || 'None entered'}`);
    line('GPS points with reported accuracy over 50 m and implausible jumps are excluded. Stationary jitter is filtered. Gaps and deviations can affect distance. Save the GPS CSV and JSON evidence for analysis.');
  }

  nextPage(); title('Route map');
  line('Blue: ANTROUTE | purple: Cheng | green: recorded GPS track. Coordinates use WGS84.');
  line('Route geometry sketch, not a street basemap. Roads: OpenStreetMap contributors (openstreetmap.org/copyright).');
  const tracks = [...trips.map(t => ({ geometry: t.route.geometry, color: t.algorithm.name === 'antroute' ? '.15 .35 .85' : '.6 .2 .8' })),
    ...(session ? [{ geometry: session.fixes.map(f => [f.longitude, f.latitude] as Coordinate), color: '.05 .55 .3' }] : [])];
  const coordinates = tracks.flatMap(t => t.geometry);
  if (coordinates.length) {
    const west = Math.min(...coordinates.map(p => p[0])), east = Math.max(...coordinates.map(p => p[0]));
    const south = Math.min(...coordinates.map(p => p[1])), north = Math.max(...coordinates.map(p => p[1]));
    const ratio = Math.cos((south + north) / 2 * Math.PI / 180);
    const scale = Math.min(500 / ((east - west) * ratio || .001), 540 / (north - south || .001));
    const xy = ([lng, lat]: Coordinate) => `${(48 + (lng - west) * ratio * scale).toFixed(2)} ${(110 + (lat - south) * scale).toFixed(2)}`;
    tracks.forEach(t => {
      content += `q ${t.color} RG 1.5 w\n`;
      t.geometry.forEach((p, i) => { content += `${xy(p)} ${i === 0 ? 'm' : 'l'}\n`; });
      content += 'S Q\n';
    });
  }
  nextPage();
  const objects: string[] = [];
  objects.push('<< /Type /Catalog /Pages 2 0 R >>');
  objects.push(`<< /Type /Pages /Kids [${pages.map((_, i) => `${4 + i * 2} 0 R`).join(' ')}] /Count ${pages.length} >>`);
  objects.push('<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>');
  pages.forEach((page, i) => {
    page += `BT /F1 8 Tf 42 24 Td (ANTROUTE | Page ${i + 1} of ${pages.length}) Tj ET\n`;
    objects.push(`<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 3 0 R >> >> /Contents ${5 + i * 2} 0 R >>`);
    objects.push(`<< /Length ${page.length} >>\nstream\n${page}endstream`);
  });
  let output = '%PDF-1.4\n'; const offsets = [0];
  objects.forEach((object, i) => { offsets.push(output.length); output += `${i + 1} 0 obj\n${object}\nendobj\n`; });
  const start = output.length;
  output += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n${offsets.slice(1).map(offset => `${String(offset).padStart(10, '0')} 00000 n \n`).join('')}`;
  output += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${start}\n%%EOF\n`;
  return new Blob([output], { type: 'application/pdf' });
}
export function downloadReport(report: Report) {
  download(makeReport(report), `${report.session?.id ?? `antroute_routes_${Date.now()}`}.pdf`);
}
