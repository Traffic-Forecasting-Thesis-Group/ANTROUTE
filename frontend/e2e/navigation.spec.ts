import { expect, test } from '@playwright/test';
import type { Page } from '@playwright/test';
import { readFile } from 'node:fs/promises';
import { distance, recordFix, routeProgress } from '../src/features/navigation/drive';
import type { DriveSession } from '../src/features/navigation/drive';

const origin = { id: 'a', city: 'Manila', label: 'Test start', latitude: 14.607294, longitude: 120.9624301 };
const destination = { ...origin, id: 'b', label: 'Test finish', latitude: 14.609294 };
const geometry: [number, number][] = [[origin.longitude, origin.latitude], [origin.longitude, origin.latitude + .001], [destination.longitude, destination.latitude]];
const featureNames = ['distance', 'congestion', 'travel_time', 'intersections', 'signals', 'road_type', 'time_profile', 'weather', 'flood_exposure', 'capacity_burden'];
function trip(algorithm: string) {
  return {
    algorithm: { name: algorithm, description: algorithm },
    decision: { search_id: algorithm, algorithm, calibration_id: 'test-calibration', seed: 0, contract_version: 2,
      conditions: { live_at: '2026-11-14T08:00:00+08:00', weather: 'live', closed_road_ids: [] }, snapshot_id: 'fixture-snapshot', native_objective: algorithm, native_cost: 2 },
    route: { node_ids: ['a', 'b'], road_ids: ['ab'], geometry, road_names: ['Test Road'],
      segments: [{ road_id: 'ab', road_name: 'Test Road', distance_m: 222, geometry_start: 0, geometry_end: 2 }] },
    trip: { departure: '2026-11-14T08:00:00+08:00', travel_time_s: algorithm === 'cheng' ? 90 : 60, stops: ['b'], stop_arrival_minutes: [1], changes_without_replanning: [] },
    evaluation: { distance_travel_m: 222, path_cost: 1, search_time_ms: 100, initial_search_time_ms: 100, response_time_ms: 120,
      convergence: { iterations_to_convergence: 20, stop_reason: 'converged', mean_iterations_to_convergence: 20, searches_not_converged: 0,
        searches: [{ best_cost_by_iteration: [2, 1] }] } },
    contributions: featureNames.map(feature => ({ feature, weight: .1, contribution: .1, share: .1, route_value: 1, unit: 'km',
      mean_severity: null, development_max: 1, classification: 'fixture', basis: 'Test only', reference: '', data_sources: { fixture: 1 } })),
  };
}
async function mockApi(page: Page) {
  await page.route('**/api/**', async route => {
    const url = new URL(route.request().url()); let body: unknown;
    if (!url.pathname.startsWith('/api/')) { await route.continue(); return; }
    if (url.pathname.endsWith('/conditions/live')) body = { ready: true, latest_capture: '2026-11-14T08:00:00+08:00', latest: { weather: {} }, collector: { enabled: false } };
    else if (url.pathname.endsWith('/study/status')) body = { ready: false };
    else if (url.pathname.endsWith('/network')) body = { cities: ['Manila'], nodes: [], weather_conditions: ['live'], boundaries: {}, data_quality: { limitations: [], estimation_registry: {} } };
    else if (url.pathname.endsWith('/places/search')) body = { results: [url.searchParams.get('query')?.includes('finish') ? destination : origin] };
    else if (url.pathname.endsWith('/places/nearest')) body = origin;
    else if (url.pathname.endsWith('/routes/trip')) body = trip(route.request().postDataJSON().algorithm);
    else if (url.pathname.includes('/explanation')) { await route.fulfill({ status: 404, json: { detail: 'Fixture has no explanation' } }); return; }
    else { await route.fulfill({ status: 404, json: { detail: 'Not part of this navigation fixture' } }); return; }
    await route.fulfill({ json: body });
  });
}
async function plan(page: Page) {
  await page.getByRole('combobox', { name: 'Start location', exact: true }).fill('start');
  await page.getByRole('option', { name: 'Test start', exact: true }).click();
  await page.getByRole('combobox', { name: 'Destination 1', exact: true }).fill('finish');
  await page.getByRole('option', { name: 'Test finish', exact: true }).click();
  await page.getByRole('button', { name: 'Calculate route', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Calculate route', exact: true })).toBeEnabled();
  await expect(page.getByRole('button', { name: 'Download route PDF', exact: true })).toBeVisible();
}
test('GPS moves, baseline drive records and finishes, PDF preserves both predictions, session survives reload', async ({ page, context }) => {
  await context.grantPermissions(['geolocation']); await context.setGeolocation({ ...origin, accuracy: 5 });
  await mockApi(page); await page.goto('/'); await plan(page);
  await page.getByRole('button', { name: 'Enable GPS', exact: true }).click();
  await expect(page.getByTestId('gps-map-marker')).toHaveAttribute('data-latitude', String(origin.latitude));
  await page.getByLabel('Route to follow').selectOption('cheng');
  await page.getByRole('button', { name: 'Start drive', exact: true }).click();
  await expect(page.getByText('Cheng baseline · Recording', { exact: true })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Calculate route', exact: true })).toBeDisabled();
  await page.waitForTimeout(1200);
  await context.setGeolocation({ longitude: origin.longitude, latitude: origin.latitude + .0002, accuracy: 5 });
  await expect(page.getByTestId('gps-map-marker')).toHaveAttribute('data-latitude', String(origin.latitude + .0002));
  await expect(page.getByText(/2 accepted points/)).toBeVisible();
  await page.getByLabel('Observer notes').fill('Stopped at a red light.');
  await page.getByRole('button', { name: 'Finish drive', exact: true }).click();
  const saved = await page.evaluate(() => JSON.parse(localStorage.getItem('antroute-last-drive-v1')!));
  expect(saved.algorithm).toBe('cheng'); expect(saved.distanceM).toBeGreaterThan(15); expect(saved.distanceM).toBeLessThan(30);
  expect(saved.endedAt).toBeGreaterThan(saved.startedAt);
  const file = page.waitForEvent('download'); await page.getByRole('button', { name: 'Download drive PDF', exact: true }).click();
  const download = await file; expect(download.suggestedFilename()).toMatch(/cheng.*\.pdf$/);
  const bytes = await readFile((await download.path())!); const pdf = bytes.toString('ascii');
  expect(pdf.startsWith('%PDF-1.4')).toBe(true); expect(pdf).toContain('Cheng baseline'); expect(pdf).toContain('ANTROUTE');
  expect(pdf).toContain('Actual drive: Cheng baseline'); expect(pdf).toContain('Test start'); expect(pdf).toContain('Test finish'); expect(pdf).toContain('Stopped at a red light.');
  expect(pdf).toContain('capacity burden'); expect(pdf).toContain('SAVED / OLD CONDITIONS');
  expect(pdf).toContain('Cheng routing objective - 3 criteria');
  expect(pdf).toContain('ANTROUTE routing objective - 10 criteria');
  expect(pdf).toContain('Distance: 63.7%; travel time: 25.8%; estimated traffic flow: 10.5%.');
  expect(pdf).toContain('Common evaluation after route selection');
  const chengRouting = pdf.slice(pdf.indexOf('(Cheng routing objective - 3 criteria)'), pdf.indexOf('(Common evaluation after route selection)'));
  expect(chengRouting).not.toContain('common evaluation weight');
  const xrefOffset = Number(pdf.match(/startxref\n(\d+)/)![1]); expect(pdf.slice(xrefOffset, xrefOffset + 4)).toBe('xref');
  const offsets = [...pdf.matchAll(/(\d{10}) 00000 n/g)].map(m => Number(m[1]));
  offsets.forEach((offset, i) => expect(pdf.slice(offset)).toMatch(new RegExp(`^${i + 1} 0 obj`)));
  await page.reload(); await expect(page.getByText('Cheng baseline · Finished', { exact: true })).toBeVisible();
  await expect(page.getByLabel('Observer notes')).toHaveValue('Stopped at a red light.');
});

test('location denial is explained and mobile layout does not overflow', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 }); await mockApi(page);
  await page.addInitScript(() => Object.defineProperty(navigator, 'geolocation', { value: {
    watchPosition: (_success: unknown, fail: (error: { code: number }) => void) => { setTimeout(() => fail({ code: 1 }), 0); return 1; }, clearWatch: () => {},
  } }));
  await page.goto('/'); await plan(page); await page.getByRole('button', { name: 'Enable GPS', exact: true }).click();
  await expect(page.getByRole('alert').filter({ hasText: 'Location permission was denied' })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Start drive', exact: true })).toBeDisabled();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.screenshot({ path: 'test-results/navigation-mobile.png', fullPage: true });
});

test('route projection and GPS filtering preserve genuine movement and reject jumps', () => {
  const progress = routeProgress(geometry, [origin.longitude, origin.latitude + .001]);
  expect(progress.awayM).toBeLessThan(1); expect(progress.remainingM).toBeGreaterThan(100); expect(progress.remainingM).toBeLessThan(120);
  expect(distance(geometry[0], geometry[2])).toBeGreaterThan(220);
  const start = { longitude: origin.longitude, latitude: origin.latitude, accuracy: 5, timestamp: 1000, speed: null, heading: null };
  const session = { startedAt: 1000, fixes: [start], distanceM: 0, rejectedFixes: 0, gaps: 0 } as DriveSession;
  const bad = recordFix(session, { ...start, latitude: 15, timestamp: 3000 });
  expect(bad.rejectedFixes).toBe(1); expect(bad.distanceM).toBe(0);
  const inaccurate = recordFix(session, { ...start, accuracy: 100, timestamp: 3000 });
  expect(inaccurate.fixes).toHaveLength(1);
  const moved = recordFix(session, { ...start, latitude: start.latitude + .0002, timestamp: 4000 });
  expect(moved.distanceM).toBeGreaterThan(20); expect(moved.fixes).toHaveLength(2);
});
