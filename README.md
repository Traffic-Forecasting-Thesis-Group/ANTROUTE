# ANTROUTE

ACO routing for **San Juan, Manila, Mandaluyong, Makati, and Pasig**, with hourly modeled snapshots during **June 1, 2025–May 31, 2026**. Estimates are permitted and explicitly disclosed.

The system uses exactly the requested ten features: distance, traffic congestion, travel time, number of intersections, traffic signal, road type, time of day, weather, flood risk, and road capacity. Dynamics are time of day, manual road-closure scenarios, and weather. Evaluations are distance traveled, path cost, computational time, and convergence rule.

**This is not a fully measured historical traffic archive.** Traffic/capacity/travel-time/weather effects are modeled. Historical provider weather has 8,760 timestamps for each assigned city grid. The September 2026 road inventory and static NOAH hazards are temporal proxies. Missing signal tags are assumed absent. All caveats are visible in the app.

Read [input feature preprocessing](traffic_system/docs/feature_preprocessing.md), [estimation methods and sources](traffic_system/docs/estimation_methods.md), [architecture](traffic_system/docs/aco_system_architecture.md), and [network/API contract](traffic_system/docs/network_data.md). The executable parameters and literature links are in [study_assumptions.json](traffic_system/configs/study_assumptions.json). Formulas from published references are distinguished from manually chosen, uncalibrated inputs.

## Build and run

### Groupmates: install the complete prepared system

Use the **`antroute-live` branch**. The default `main` branch may contain an older system.
Install **Python 3.12** and **Node.js 22.12 or newer**, with both added to PATH.
Allow **30 GB of free disk space** for the data, download cache, and dependencies.
Run these commands in PowerShell, Terminal, or Command Prompt:

```sh
git clone --branch antroute-live https://github.com/Traffic-Forecasting-Thesis-Group/ANTROUTE.git
cd ANTROUTE
python scripts/setup.py
python scripts/start.py
```

On macOS/Linux, use `python3.12` if `python` is not Python 3.12.
Setup creates a separate Python environment, installs frontend and backend dependencies,
creates local configuration from templates, builds the frontend, downloads the prepared
data from [the team data release](https://github.com/Traffic-Forecasting-Thesis-Group/ANTROUTE/releases/tag/team-data-2026-12-02),
and checks both routing releases against their original calibration hashes.
The first setup downloads several GB and can take a while. If a download fails, rerun the same command;
completed parts are reused and partial downloads are resumed when the server supports it.

Start opens **http://127.0.0.1:5173/** and runs both services. Keep its terminal open;
**Ctrl+C** stops both. Repeat only `python scripts/start.py` on subsequent runs.
Startup verifies the prepared data and can take several minutes on a slower disk.
Both historical mode and saved live mode are included. Saved live captures retain their original
observation dates; this installation does not fetch present-day traffic automatically.
No HERE or Weatherstack credentials are needed for the included data.
Without an optional Google Maps browser key, the built-in map preview and place search remain available.
To enable Google Maps, add your own browser key to `frontend/.env.local` and restart.
Existing `.env` files are preserved. The team launcher disables collection for its backend process,
including on a machine with existing provider keys. The designated collection PC can continue
using the direct backend/collection commands below.

For a smaller installation that only needs saved live mode, use `python scripts/setup.py --live-only`;
this skips the 16 GB historical traffic table. Run setup again without that flag to enable historical mode.
To verify data later, run `python scripts/team_data.py verify` (add `--live-only` for a live-only installation).
Keep the data manifest and code on the same branch; if configuration hashes differ, use a fresh clone.
On updates, run `git pull` followed by `python scripts/setup.py` again.

Do not commit API keys, Python environments, `node_modules`, or the downloaded cache.
Required data is shared through versioned release assets, whose SHA-256 hashes are pinned in
`traffic_system/configs/team_data.json`. ZIP parts are downloaded and extracted automatically;
do not unpack the individual parts manually. After installation, the ignored `.antroute/cache`
folder can be removed to recover disk space; the extracted runtime data must stay in place.

### Developers: rebuild from source inputs

From `traffic_system` with the Python environment installed:

```powershell
.\venv\Scripts\python -m pip install -r requirements.txt
.\venv\Scripts\python -m scripts.preprocess_road_features
.\venv\Scripts\python -m scripts.preprocess_traffic          # per-road hourly traffic, ~16 GB, ~6 min
.\venv\Scripts\python -m scripts.build_study_network
.\venv\Scripts\python -m scripts.audit_historical_inputs
.\venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The build works offline with the retained road/flood inputs, sourced city boundaries, historical weather CSV, and assumption settings. It writes a scoped network, date-indexed provider weather, the per-road hourly traffic table (`traffic_hourly.csv`, 30,511 segments × 8,760 hours) with its index, estimation registry, summary, and release manifest. Large generated files are gitignored and must be rebuilt on a fresh checkout. Rebuild after changing policy or assumption files; hash mismatches block routing.

Place search covers road names plus 4,006 named OSM places (barangays, malls, schools, stations, landmarks) in `data/raw/study/places_gazetteer.csv`. To refresh it, download `https://download.geofabrik.de/asia/philippines-latest.osm.pbf` and run `.\venv\Scripts\python -m scripts.fetch_places --extract <path to .pbf>`.

In a second terminal:

```powershell
cd frontend
npm ci
if (-not (Test-Path .env.local)) { Copy-Item .env.example .env.local }
npm run dev -- --host 127.0.0.1
```

Open **http://127.0.0.1:5173/**. The frontend connects to the backend on port 8000. Existing Maps credentials are preserved; a key-free boundary/route preview is available. No TomTom, HERE, or new weather API requests are required to use the prepared release.

Choose an origin and destination, a study date, local hour, and historical weather or an explicit scenario. Optional map-selected closures are hypothetical conditions, not verified historical closure records. Calculate the ACO route, inspect the evaluation (common path cost, ACO search time, convergence behavior), and expand **Where each feature and estimate comes from** for the full basis. The routing contract (criteria, calibration, search, evaluation) is in [routing_contract.md](traffic_system/docs/routing_contract.md).

## Live data (HERE traffic and incidents, Weatherstack weather)

To run the website with current provider collection on the collection PC, use **`python scripts/start.py --live`** from the repository root. This explicitly enables live mode and collection for its backend, including when the saved-data configuration disables collection. Existing provider keys in `traffic_system/.env` are required. Traffic and incidents are collected every 15 minutes and weather hourly while the system runs. New captures are appended; the original calibration and frozen November evaluation are retained. Without `--live`, the launcher continues to use saved data only.

The served release is now live (`ANTROUTE_MODE=live`, the default; set `historical` for the June 2025 – May 2026
estimation release). Put `HERE_API_KEY` and `WEATHERSTACK_API_KEY` in `traffic_system/.env`.

| Step | When | Command (from `traffic_system`) |
|---|---|---|
| Collect every 15 min (Task Scheduler task "ANTROUTE live collection"; the app also collects while running, and a saved slot is never requested twice) | Oct 22 – Nov 21, 2026 | `python -m scripts.collect_live --once` |
| Check coverage of the latest snapshot | any time | `python -m scripts.live_coverage` |
| Calibrate on the development period (Oct 22 – Nov 8, Undas included) | Nov 9 | `python -m scripts.calibrate_live` |
| Freeze the 30 test requests (before the test period) | Nov 9 – 10 | `python -m scripts.evaluate_sop --live freeze` |
| Tune q0, beta and the time limit (Nov 9–10) | Nov 11 | `python -m scripts.tune_search --live` |
| Run and analyse the comparison (test period Nov 11–21) | Nov 22 | `python -m scripts.evaluate_sop --live run --dynamic` |

`configs/live_study.json` declares the periods (Undas, Oct 31 – Nov 2, is part of development) and `configs/live_assumptions.json`
the assumed capacity, flood and matching values. `python -m scripts.calibrate_live --provisional` checks the pipeline
on whatever has been collected; a provisional release is labelled and refused by tuning and evaluation. Raw responses
are kept unchanged in `data/live/raw` (not in git — back them up). The collecting PC must stay on and awake.

## Algorithms and dynamic experiment

- `POST /routes/plan`: ANTROUTE ACO on the ten features with CRITIC weights, one date/hour snapshot.
- `POST /routes/baseline`: Cheng (2023) improved ACO baseline on the same snapshot.
- `POST /routes/trip`: a simulated trip with `algorithm` = `antroute` (proposed) or `cheng` (baseline). Conditions change as the trip crosses into the next hour, and `events` can close/reopen roads or change the weather at a given minute.

Calibration is fitted on development dates only. Declare `calibration_split` (development, tuning, test) in
`traffic_system/configs/historical_study.json` before building; until then `scripts.build_study_network` stops with
`CalibrationBlocked` and routing reports why. Then freeze and run the comparison (writes `outputs/sop_runs.csv`,
`outputs/sop_results.json` and `outputs/sop_report.md`):

```powershell
.\venv\Scripts\python -m scripts.evaluate_sop freeze --requests 30 --seeds 5
.\venv\Scripts\python -m scripts.evaluate_sop run --dynamic
```

- Primary outcomes: common evaluation path cost and ACO search time, one unit per test-period request (median over a complete matched seed set), d = baseline − ANTROUTE, two-sided Wilcoxon signed-rank, Holm over the two outcomes (α = 0.05). Failures are reported, never counted as zero.
- Secondary (descriptive): distance travelled, convergence behavior, and dynamic trips under peak onset, road closure and heavy-rain onset.
- Historical outputs of earlier contracts are kept in `traffic_system/outputs/archive/`.

See [architecture](traffic_system/docs/aco_system_architecture.md#algorithms) for how the three differ.

## On-road GPS and PDF reports

For teammates at different locations, run `python scripts/start.py --live`, then `python scripts/share.py` in a second terminal. Send the printed temporary HTTPS link and the private team login from `.antroute/share/team_login.json` to your teammates. They use the same live backend without local data downloads or provider keys. The login is required for the website and API; it is not committed to GitHub. Keep the host computer and both commands running. See [shared live website instructions](traffic_system/docs/shared_live_website.md).

The planner now includes **On-road navigation**: enable GPS, select ANTROUTE or the Cheng baseline, and start/finish a recorded drive identified by its origin and destination. The map follows the device and shows a GPS trail, route progress, and current/next road. **Download route PDF** preserves both model predictions and their ten-criterion explanations; **Download drive PDF** adds recorded measurements and notes. CSV/JSON GPS evidence is also available.

Phone GPS requires a trusted HTTPS address and location permission. The app supports a same-origin `/api` proxy and optional TLS certificates; see [phone setup, recording behavior, and PDF contents](traffic_system/docs/on_road_navigation.md). Saved traffic captures remain dated: moving GPS does not refresh traffic. This is foreground route following, without automatic rerouting or voice guidance.

## Verify

```powershell
cd traffic_system
.env\Scripts\python -m pytest tests -q
.env\Scripts\python -m scripts.validate_system
.env\Scripts\python -m scripts.estimate_sensitivity
cd ../frontend
npm run build
npm run test:e2e
```

Real-network functional results and demand sensitivity appear under `traffic_system/outputs/`. The latter varies assumed demand by -20%, baseline, and +20%, keeping the ACO seed fixed. Neither report establishes empirical historical accuracy or global route optimality. No evaluation metrics beyond the requested four are introduced.

The active release is rebuilt with documented estimation methods; the earlier prototype remains archived. The previously required five-year, estimates-prohibited policy is superseded by the current one-year estimation authorization.
