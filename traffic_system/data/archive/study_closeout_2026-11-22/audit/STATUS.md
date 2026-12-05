# Live study closeout status

Collection task: disabled and stopped. In-app collection: ANTROUTE_COLLECT=0.

Backup: study_backup.zip, 6,394 files verified against backup_sha256.json. This is a local backup; an independent off-device copy is still advisable.

Archive integrity: no corrupt capture files.
Frozen calibration, network and tuning identifiers match; search defaults match tuning selection.

Test-period missing scheduled slots: 31 flow, 33 incidents, 8 on-hour weather observations. Weather retries may cover an hour whose on-hour request is absent.
All 30 static departures have capture/weather available. Dynamic first_peak_onset for r004 on 2026-11-12 at 06:45 Asia/Manila is unavailable and will remain a failed run.

Evaluation: COMPLETE at 2026-11-22 17:52 Asia/Manila. All 1,500 expected runs were recorded and their identities verified. Final output files and archived copies passed SHA-256 verification.
Expected output: 300 static runs and 1,200 dynamic runs. No request replacement or retuning.

Progress: evaluation.log and evaluation_checkpoint.jsonl. Errors: evaluation.err.
Completed outputs: evaluation_complete.json, closeout_review.md and copies of all three live_sop output files with SHA-256 hashes.
The full audit is in collection_audit.json. Collector task settings before shutdown are in collector_task_before.xml.

Do not start a second evaluator concurrently; it would affect the search timing measurements.

Final review: [closeout_review.md](closeout_review.md). Final statistical report: [live_sop_report.md](live_sop_report.md).
