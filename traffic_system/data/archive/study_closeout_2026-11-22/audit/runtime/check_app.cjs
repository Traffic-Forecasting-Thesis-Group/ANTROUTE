const path = require('path');
const fs = require('fs');
const root = path.resolve(__dirname, '../../../../..');
const { chromium } = require(path.join(root, 'frontend/node_modules/@playwright/test'));
(async () => {
  const browser = await chromium.launch({ channel: 'msedge', headless: true });
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
    const pageErrors = [];
    page.on('pageerror', error => pageErrors.push(error.message));
    await page.goto('http://127.0.0.1:5173/', { waitUntil: 'domcontentloaded' });
    await page.getByRole('combobox', { name: 'Start location', exact: true }).waitFor({ timeout: 180000 });
    const start = page.getByRole('combobox', { name: 'Start location', exact: true });
    await start.fill('Manila', { timeout: 180000 });
    await page.getByRole('listbox', { name: 'Start location suggestions', exact: true }).getByRole('option').first().click({ timeout: 30000 });
    await page.getByRole('combobox', { name: 'Destination 1', exact: true }).fill('Makati');
    await page.getByRole('listbox', { name: 'Destination 1 suggestions', exact: true }).getByRole('option').first().click({ timeout: 30000 });
    await page.screenshot({ path: path.join(__dirname, 'app_loaded.png'), fullPage: true });
    const statusResponse = await page.request.get('http://127.0.0.1:8000/conditions/live', { timeout: 180000 });
    const status = await statusResponse.json();
    const capture = status.latest_capture;
    const manifest = JSON.parse(fs.readFileSync(path.join(root, 'traffic_system/configs/live_experiment_manifest.json'), 'utf8'));
    const request = manifest.requests.find(r => r.id === 'r016');
    const route = await page.request.post('http://127.0.0.1:8000/routes/plan', { timeout: 180000, data: {
      origin: request.origin, destination: request.destination,
      conditions: { departure_date: capture.slice(0, 10), time_of_day: Number(capture.slice(11, 13)), weather: 'live', live_at: capture, closed_road_ids: [] }
    }});
    const result = await route.json();
    const summary = { page_loaded: true, place_search_working: true, page_errors: pageErrors,
      live_status: statusResponse.status(), capture, collector: status.collector,
      route_http_status: route.status(), route_evaluation: result.evaluation, route_error: result.detail,
      route_road_count: result.route?.road_ids?.length };
    fs.writeFileSync(path.join(__dirname, 'smoke_check.json'), JSON.stringify(summary, null, 2));
    console.log(JSON.stringify(summary, null, 2));
    if (!route.ok() || pageErrors.length) process.exitCode = 1;
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
