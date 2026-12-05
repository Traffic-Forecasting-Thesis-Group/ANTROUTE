# On-road navigation and downloadable reports

Calculate both routes, then use **On-road navigation** in the left panel. Click **Enable GPS** and allow location access. Choose **ANTROUTE** or **Cheng baseline**, and click **Start drive** at the selected origin. Start requires a GPS fix no older than 15 seconds, reported accuracy within 50 m, and proximity within 150 m of the origin.

The blue GPS position follows the device on the map. The map automatically follows your GPS position. The panel shows distance remaining along the planned geometry, the current/next road when segment metadata is available, and an alert when the device is away from the route. GPS never changes the chosen algorithm or automatically recalculates its frozen prediction. This is foreground GPS route following, without voice instructions or automatic rerouting.

Click **Finish drive** at the destination. Include traffic queues and red-light waiting; record personal stops and deviations in the notes. Elapsed time starts/ends when these buttons are pressed. GPS distance is approximate: poor fixes and implausible jumps are rejected, and an accuracy-based threshold reduces stationary jitter. The evidence files contain accepted GPS points, rather than a complete raw sensor feed.

## Download instead of taking screenshots

- **Download route PDF** saves both currently calculated models' predictions, snapshot/capture times, calibration and seed, endpoint coordinates, ten-criterion values and contributions with their sources, native/common costs, search outcome, road sequence, and vector route map. It works before GPS is enabled. Routing objectives are shown separately: ANTROUTE uses ten CRITIC criteria, and Cheng uses distance, travel time, and estimated flow. The shared ten-criterion comparison appears in a separate common evaluation section.
- **Download drive PDF** saves the predictions frozen when that drive started plus the selected algorithm's recorded elapsed time, GPS distance, start/finish, prediction errors, notes, and track. It remains available after reload and does not use later routes calculated in the planner.
- **Download GPS evidence** saves a CSV of accepted GPS points and a JSON file containing the trip's frozen predictions, notes, and measurements. These files are intended for the detailed field analysis.

Only the most recent drive is retained in browser storage. Download the evidence before starting a new drive. An unfinished drive restored after reload is marked interrupted and does not resume recording automatically. Keep the page visible and the device awake; browsers can pause GPS in the background. Denied permission, stale fixes, storage failures, and GPS gaps are shown rather than treated as a successful complete track.

For five paired cases, collect ten measured drives, using a separate device in each vehicle. Assign one vehicle to each model and alternate assignments as described in the field-validation plan. GPS and notes stay on the device; reports are generated locally. Drives are identified by their origin and destination; no Case ID entry is required.

## Access from a phone

Browser geolocation requires a secure context and permission. A phone opening an ordinary `http://192.168...` laptop address cannot normally use GPS. Localhost on the laptop is an exception, but localhost on a phone refers to the phone itself. See [browser geolocation requirements](https://developer.mozilla.org/en-US/docs/Web/API/Geolocation/watchPosition).

Use an HTTPS address trusted by the phone, through your established HTTPS reverse proxy or a trusted local TLS certificate. The development server supports a certificate/key supplied through environment variables. From the frontend folder in PowerShell:

```powershell
$env:ANTROUTE_HTTPS_CERT = 'C:\path\to\trusted-certificate.pem'
$env:ANTROUTE_HTTPS_KEY = 'C:\path\to\private-key.pem'
$env:VITE_API_URL = '/api'
npm run dev -- --host 0.0.0.0
```

The certificate must cover the hostname/IP used by the phone and be trusted on that device. Keep the backend on the same laptop at `http://127.0.0.1:8000`; Vite forwards `/api` to it. `ANTROUTE_API_TARGET` can override that backend address. The same proxy is configured for Vite preview. This avoids asking the phone to connect to its own loopback backend or making insecure API requests from an HTTPS page. An existing `.env.local` with an explicit loopback API URL must be overridden with `VITE_API_URL=/api` for phone use. Restrict access to the intended local network; configuring a publicly reachable hostname is separate deployment work.

The ordinary `python scripts/start.py` launcher uses saved data. To run with current provider collection, use `python scripts/start.py --live` with the existing HERE and Weatherstack keys configured in `traffic_system/.env`. Traffic/incident capture runs every 15 minutes and weather hourly while the app is running. Neither command configures phone certificates. The optional Google Maps browser key provides the street basemap. The key-free preview also follows GPS and draws the route, but is a boundary/route preview without a street basemap.

## Traffic and ETA interpretation

Live GPS movement is separate from traffic collection. The saved November release can still display a moving GPS marker; this does not make its traffic observations current. The panel and PDFs show the exact capture date and flag conditions older than one hour. Configure and verify contemporaneous provider collection and field-date routing before claiming current-traffic predictions.

Model arrival is based on the model's recorded departure. The drive's **Original field ETA** adds its frozen predicted duration to the actual recording start time. It is not a new traffic forecast and does not update with GPS movement. Actual elapsed time and GPS distance remain separate from simulated outcomes and ACO computation time.

## Verification

Run `npm run build` and `npm run test:navigation` from `frontend`. The latter uses mocked route responses and simulated device positions, with no provider collection. Backend segment-coordinate ranges are checked by `tests/test_dynamic_trip.py`. An actual phone/vehicle drive is still needed to verify device accuracy, permissions, and foreground behavior.
