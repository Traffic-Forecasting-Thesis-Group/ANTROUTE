# Live study closeout review

Completed 2026-11-22T09:52:19.614660+00:00

Collection task disabled and stopped; in-app collection disabled with ANTROUTE_COLLECT=0.
Backup is a verified local archive in this closeout folder; copy it to another drive or storage account for an independent backup.

Archive payloads that failed integrity checks: 0.
Frozen departure availability checks: {'available': 149, 'unavailable': 1}.
Availability at departure does not guarantee an entire replay trip is usable; dynamic failures below are retained.

## Collection audit

| Period | Source | Expected scheduled | Saved in period | Missing scheduled |
|---|---|---:|---:|---:|
| collection | flow | 2976 | 2808 | 168 |
| collection | incidents | 2976 | 2806 | 170 |
| collection | weather | 744 | 704 | 43 |
| development | flow | 1728 | 1591 | 137 |
| development | incidents | 1728 | 1591 | 137 |
| development | weather | 432 | 399 | 35 |
| tuning | flow | 192 | 192 | 0 |
| tuning | incidents | 192 | 192 | 0 |
| tuning | weather | 48 | 48 | 0 |
| test | flow | 1056 | 1025 | 31 |
| test | incidents | 1056 | 1023 | 33 |
| test | weather | 264 | 257 | 8 |

Missing scheduled weather observations may have later retries; see collection_audit.json for all exact gaps.

## Evaluation completeness

Verified 1500 unique expected runs: 300 static and 1,200 dynamic.
Paired static requests: 30/30; excluded requests: [].

## Four primary outcomes

| Outcome | Matched requests | ANTROUTE mean | Cheng mean | Mean Cheng minus ANTROUTE | Holm p | Significant |
|---|---:|---:|---:|---:|---:|---|
| path_cost | 30 | 42.983606 | 43.732268 | 0.74866204 | 0.30852077 | False |
| search_time_ms | 30 | 5612.1056 | 4074.4049 | -1537.7007 | 7.4505806e-09 | True |
| distance_travel_m | 30 | 12220.255 | 11024.309 | -1195.9458 | 2.4028122e-07 | True |
| convergence_rate | 30 | 0.85733333 | 0.827 | -0.030333333 | 0.073731273 | False |

Positive mean differences favor ANTROUTE under the frozen lower-is-better definitions. A nonsignificant result does not establish equivalence.
Results describe this frozen sample, adapted Cheng baseline and recorded conditions. They do not establish global optimality or universal superiority.

## Run outcomes

| Experiment | Algorithm | Status | Runs |
|---|---|---|---:|
| dynamic:first_peak_onset | antroute | LiveDataUnavailable: No live capture within 0:15:00 before 2026-11-12 06:45 | 5 |
| dynamic:first_peak_onset | antroute | SearchTimeLimit: The search time budget ran out before a route was found; connectivity is not disproved | 13 |
| dynamic:first_peak_onset | antroute | converged | 90 |
| dynamic:first_peak_onset | antroute | iteration_limit | 42 |
| dynamic:first_peak_onset | cheng | LiveDataUnavailable: No live capture within 0:15:00 before 2026-11-12 06:45 | 5 |
| dynamic:first_peak_onset | cheng | SearchTimeLimit: The search time budget ran out before a route was found; connectivity is not disproved | 13 |
| dynamic:first_peak_onset | cheng | converged | 101 |
| dynamic:first_peak_onset | cheng | iteration_limit | 31 |
| dynamic:live_replay | antroute | SearchTimeLimit: The search time budget ran out before a route was found; connectivity is not disproved | 15 |
| dynamic:live_replay | antroute | converged | 98 |
| dynamic:live_replay | antroute | iteration_limit | 37 |
| dynamic:live_replay | cheng | SearchTimeLimit: The search time budget ran out before a route was found; connectivity is not disproved | 15 |
| dynamic:live_replay | cheng | converged | 104 |
| dynamic:live_replay | cheng | iteration_limit | 31 |
| dynamic:road_closure | antroute | converged | 107 |
| dynamic:road_closure | antroute | iteration_limit | 43 |
| dynamic:road_closure | cheng | converged | 116 |
| dynamic:road_closure | cheng | iteration_limit | 34 |
| dynamic:second_peak_onset | antroute | SearchTimeLimit: The search time budget ran out before a route was found; connectivity is not disproved | 14 |
| dynamic:second_peak_onset | antroute | converged | 98 |
| dynamic:second_peak_onset | antroute | iteration_limit | 38 |
| dynamic:second_peak_onset | cheng | SearchTimeLimit: The search time budget ran out before a route was found; connectivity is not disproved | 13 |
| dynamic:second_peak_onset | cheng | converged | 106 |
| dynamic:second_peak_onset | cheng | iteration_limit | 31 |
| static | antroute | converged | 107 |
| static | antroute | iteration_limit | 43 |
| static | cheng | converged | 116 |
| static | cheng | iteration_limit | 34 |

Failures remain in the run outputs and are never scored as zero. Dynamic results are descriptive and are not part of the four primary tests.
Search times were measured on this computer during this run; machine load and hardware limit their generalization.

## Preservation

The frozen manifest, calibration, network, tuning results and search defaults were preserved. No retuning or request replacement was performed.
