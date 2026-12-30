# Post-processing metrics: one row per job, segments, cohorts, the summary (#26)

- **Date:** 2026-12-29 23:45
- **Status:** Done (tier 1, post-processed metrics only). The simulator's
  results and run logs are byte-identical on both Kestrel baselines; the
  printed end-of-run summary is new (see Verification).
- **Scope:** Issue #26: PP1, PP2, PP3, M1 and Q8′, plus the
  window-truncated waits and not-started counts decided for #29 (R8).
  Findings are in `dev/202612101234-codebase-audit.md` (PP1–PP3, M1, Q8′
  in the Phase 3c table, R8 and decision 6 in Phase 5). Builds on #25's
  `node_changes` and trace `submit`
  (`dev/202612292221-node-changes-and-held-submit.md`). Design agreed in
  chat on 2026-12-29 and posted on #26.

## Summary

| Finding | Before | After |
|---|---|---|
| PP1 | `sim_jobs_df` had a row per simulated piece: 39,631 rows (no plug-in), 39,759 (power plug-in) for 39,582 trace jobs | one row per trace job (39,582); `resub_*` pieces folded in, counted in `pieces` |
| PP2 | shrunk jobs split into `resub_shrunk_<jid>_<k>` rows that copied the job's submit, so later segments showed fake waits; `root_jid` misread their IDs; `compare_df` compared a piece | new `sim_segments_df`: one row per stretch with a constant node set, from `node_changes`; no segment counts as a job |
| PP3 | initial-state jobs found by matching submit to the second; their waits mixed in with window jobs' | found by `submit_priority`; a wrong `--sim-start` is an error; every frame has `cohort` |
| M1 | the end-of-run summary kept no jobs for a window of 4 days or less, printed `nan`, and `max()` raised on an empty run | `window_summary` per cohort, printed at the end of a run and saved as `summary.csv` |
| Q8′ | `compare_df`'s sim wait counted from `submit`, reset at a hold release before #25 | counts from the trace `submit` (#25); a test with a held job keeps it so |
| #29 metrics | waits only from submit to start | `window_wait_time = min(start, sim_end) − max(submit, sim_start)` and `started_by_end`, for the trace and the sim alike |

## Design

The design follows #29's decision (only the window matters): metrics treat
the trace and the sim the same way, waits are counted up to `sim_end`, and
jobs not started by then are counted rather than dropped.

### Cohorts

`data_reader.py` builds the initial state by giving jobs running at
`sim_start` a submit of `sim_start − 1 s` and jobs queued at `sim_start` one
of `sim_start + 5 s`, and keeps their real submit in `SubmitPriority`
(`submit_priority` in the results). Only those jobs have it. So
`prepare_jobs_df` finds them by `submit_priority` and checks the submit
against `--sim-start`; one that fits neither marker raises `ValueError`
("use the run's own sim_start"). Before, a wrong `--sim-start` matched no
job and the rewrite was skipped without a word.

| `cohort` | Jobs (both baselines) | Times restored | Window wait |
|---|---|---|---|
| `window` | 31,846 | none | `min(start, sim_end) − submit` |
| `queued_at_start` | 6,129 | `submit`, `true_submit` ← real submit | `min(start, sim_end) − sim_start` |
| `running_at_start` | 1,607 | also `start` ← real start; `runtime` + time run before `sim_start` | none (NaN): its start is fixed by construction |

A `resub_*` piece takes its root's cohort. `wait_time` stays the full wait
from submit, so for jobs queued at start it includes the wait before the
window, which the trace and the sim share by construction.

### Root IDs

The controller names pieces `resub_<parent>` (a one-node job ended at a
down event) and `resub_<parent>_<node>` (the node a shrunk job lost), and a
parent can be a piece itself. `root_jid(jid, roots)` strips the `resub_`
prefixes and takes the longest `_`-separated prefix that is a trace job.
The old version took the first `\d+(?:_\d+)?` of the name, so
`resub_shrunk_123_0` gave `123_0`, and a node name of digits only would read
as an array suffix. An ID like `resub_123_4`, where both `123` and `123_4`
exist and a node is named `4`, is ambiguous whatever the method; the
longest match wins.

### Frames

| File | One row per | Notes |
|---|---|---|
| `true_jobs_df.pkl` | trace job | trace submit, start, end = start + runtime; `nodes` as it started |
| `sim_jobs_df.pkl` | trace job | first start, last piece's end, `nodes` as it started, `pieces`; `runtime = end − start`, `runtime_orig` the work |
| `sim_segments_df.pkl` (new) | stretch of a job or piece with a constant node set | `piece`, `segment`, `submit`, `start`, `end`, `nodes`, `assigned_nodes`, `runtime` (the job's or piece's work) |
| `compare_df.pkl` | trace job | trace and sim side by side; `*_wait_time`, `*_window_wait_time`, `*_started_by_end` |
| `summary.csv` (new) | cohort × source | the summary |
| `jobs_df_processed.pkl` | results row | the results plus `root_jid` and `cohort`, initial-state times restored; no longer exploded |

Segments come from `node_stretches`, which undoes a job's changes last-first
to get its first nodes (as `check_placement.py` does) and walks forward,
applying changes at the same time together. `node_intervals` moved from
`scripts/check_placement.py` into `post_process.py`; the script imports it.
`explode_shrunk_jobs` and the `orig_`/`resub_shrunk_` rows are gone.

Trace jobs' `nodes` is the first count in `node_timeline`: the results'
`nodes` is lowered by a shrink. The first version of this change took it
from the results, which the figure comparison caught (the trace's own node
use changed for the 8 shrunk jobs); a test now covers it.

### Summary (M1)

`summarise` reports, per cohort, for the trace and the sim: jobs, not
started by `sim_end`, mean and median window wait (hours), and mean
bounded slowdown over the jobs started by `sim_end`,
`max((window wait + runtime) / max(runtime, bd_threshold), 1)` with the
job's runtime (its work). Bounded slowdown over started jobs only drops the
longest waiters, so the headline numbers are the waits and the not-started
counts (agreed in chat). `ignore_in_eval` jobs are skipped, as the old
summary did. `main.py` prints it from the DataFrame it pickles, in place of
`print_sim_result`'s old body; `post_process.run` prints it and saves it.
`--bd-threshold` (minutes, default 60, the config's default) sets the floor
for post-processing.

### Figures

| Figures | Source | Changed? |
|---|---|---|
| 1–3 wait over time | per-job frames, without `running_at_start` | yes: pieces and shrunk segments are no longer waiting jobs |
| 4–6 mean wait per user/account/partition, 7 wait histogram | `compare_df` / per-job frames, without `running_at_start`, `window_wait_time` | yes: window waits; 7's title and axis say so |
| 8, 9, 15 allocated nodes; 17 power | the sim's segments joined across swaps (`_node_count_spans`) | identical within the window (see Verification) |
| 10 trace queue; 11–14, 16 sim queue | the sim's queue from each job's and piece's first segment (`_queue_entries`) | yes: shrunk jobs are back on the queue; 16 loses the fake queue time of shrunk segments |

A swap changes which nodes a job holds, not how many, so node use and power
join segments across swaps: an event there would add a point to the line
plots. Figures 15–17 drew a running total after every event, so two events
at the same time (a job ending as another starts) drew a spike whose shape
depended on row order. They now sum events at the same time first, as
figure 8 effectively did (`drop_duplicates(keep="last")`) and 9–11 did
(`groupby`). Not changed: figure 11 is saved as figure 10 (`save_fig(fig_dir,
10, ...)`), and the `exclude_shrunk` options are now no-ops.

## Before and after (both baselines)

Post-processing run on `results/baseline_2092853.pkl` and
`results/baseline_power_2092853.pkl` (2024-09-01 to 2024-09-04) with
master's code and this branch's.

| | No plug-in | Power plug-in |
|---|---|---|
| `sim_jobs_df` rows before → after | 39,631 → 39,582 | 39,759 → 39,582 |
| of which `resub_shrunk_*` / `resub_*` before | 19 / 38 | 66 / 142 |
| shrunk jobs | 8 | 31 |
| later-segment rows with a fake wait before | 11 (1.3–19.3 h, mean 11.1) | 35 (0.5–115.7 h, mean 25.2) |
| segment rows `root_jid` got wrong before | 19 of 19 | 66 of 66 |
| `compare_df` rows that were a piece before | 8 | 31 |
| of those, labelled as window jobs though initial-state | 0 | 3 |
| `sim_segments_df` rows (job / resub) | 40,559 (40,513 / 46) | 40,630 (40,458 / 172) |
| trace jobs with more than one piece | 35 | 136 |

Because the old `root_jid` misread every shrunk segment, the only sim row
left with the job's root was its `resub_<jid>_<node>` splinter, so
`compare_df` compared each shrunk job's splinter (submitted at the shrink)
with the trace job.

Mean waits per cohort, hours (trace / sim). Before: `compare_df`'s full
waits; after: `window_wait_time`, all jobs, then without `ignore_in_eval`
as the summary reports.

| Cohort | Jobs | Before, full wait | After, window wait | After, summary (n) |
|---|---|---|---|---|
| window, no plug-in | 31,846 | 4.91 / 1.38 | 4.91 / 1.38 | 4.91 / 1.38 (31,846) |
| queued at start, no plug-in | 6,129 | 180.50 / 178.18 | 28.35 / 26.02 | 25.47 / 28.13 (5,617) |
| running at start, no plug-in | 1,607 | 88.75 / 88.75 | – | – (1,400) |
| window, power | 31,846 | 4.91 / 0.94 | 4.91 / 0.94 | 4.91 / 0.94 (31,846) |
| queued at start, power | 6,129 | 180.53 / 179.13 | 28.35 / 26.97 | 25.47 / 29.17 (5,617) |
| running at start, power | 1,607 | 88.74 / 88.74 | – | – (1,400) |

The old single mean (`sim_jobs_df`, 32.27 h and 31.98 h) was dominated by
the initial-state jobs' pre-window waits. All 719 `ignore_in_eval` trace
jobs are initial-state jobs (512 queued, 207 running). The 512 queued ones
all have reason `ReqNodeNotAvail`, which the sim does not model: in the
window they wait 59.85 h in the trace and 2.89 h (power: 2.87 h) in the
sim. That is why leaving them out, as the summary does, turns the queued
cohort from "sim shorter" to "sim longer".

Window truncation: 33 (no plug-in) and 32 (power) window jobs start after
`sim_end` in the sim, none in the trace (R8 drops them from the input; #29).
The window cohort's mean sim wait moves from 1.381 to 1.378 h (no plug-in)
and 0.942 to 0.939 h (power); the longest sim window wait from 51.5 to
46.8 h and 54.1 to 46.8 h.

End-of-run summary (both baselines; the old one printed `nan` for every
value):

| Cohort | Source | Jobs | Not started | Mean wait h | Median wait h | Mean bsld (started) |
|---|---|---|---|---|---|---|
| window | trace | 31,846 | 0 | 4.91 | 2.26 | 5.04 |
| window | sim, no plug-in | 31,846 | 33 | 1.38 | 0.55 | 1.69 |
| window | sim, power | 31,846 | 32 | 0.94 | 0.43 | 1.35 |
| queued at start | trace | 5,617 | 0 | 25.47 | 23.66 | 6.28 |
| queued at start | sim, no plug-in | 5,617 | 0 | 28.13 | 26.28 | 5.61 |
| queued at start | sim, power | 5,617 | 0 | 29.17 | 29.32 | 6.21 |
| running at start | both | 1,400 | 0 | – | – | – |

## Verification

**Simulator output.** Master and this branch run on both configs
(`configs/kestrel_baseline_conf.yaml`, `configs/kestrel_power_baseline_conf.yaml`):

- `scripts/compare_results.py` against `baseline_2092853` and
  `baseline_power_2092853`: IDENTICAL; branch against master's runs:
  IDENTICAL.
- sreport and power logs: byte-identical (`cmp`).
- logfiles: identical once paths and the wall-time line are removed.
- printed output: only the summary block differs (and the numpy
  `RuntimeWarning`s the old one raised are gone), plus a warning line's
  path.

**Node use.** The swap-joined spans are exactly the old frame's intervals
(start, end, nodes, partition, node power) on the no-plug-in baseline. On
the power baseline 2 of 39,759 differ: two shrunk jobs running at sim start,
whose first span now starts at their real start; the old explode reset it
to `sim_start − 1 s`, losing 639,509 node-seconds before the window. Total
node-seconds are now the same on both baselines (885,589,545), as they
should be: the plug-in changes the order of work, not the work. The
allocated-nodes curves agree from `sim_start` on.

**Figures.** `plotting.py` on both baselines with this branch, and with
master's `plotting.py` given the same same-time summing in figures 15–17, so
only intended changes remain. Pixel comparison of the 47 figures: no
plug-in, 25 identical, including every node-use and power figure; power,
25 identical, with differences of 32 px (15e) and 6 px (17a) from the two
jobs above. The rest are the wait figures (1–7; 7 is renamed) and the sim
queue figures (11–14, 16), as expected.

**Tests.** `tests/test_post_process.py` (new, 23 tests): `root_jid` (9
cases), `node_stretches`, a shrunk job (one job, segments, node sets, work
kept), a swap, cohorts and restored times, a wrong `sim_start`, a piece's
cohort, waits up to `sim_end` (started after it, no start), the summary
(`ignore_in_eval`, the bounded-slowdown floor, started only), a held job,
the summary of a 1-day window and of an empty run, the figures, and node
use and queue entries. `tests/test_output_paths.py` lists the new outputs.
241 passed, 1 xfailed (#49).

Mutation checks (each breaks one fix; failures in the three output test
files): `root_jid` by name 7, pieces kept 2, own end 1, shrunk `nodes` 1,
segments without changes 2, no `sim_start` error 1, no cut at `sim_end` 1,
queued wait from real submit 1, window wait for running jobs 1, running
start not restored 2, piece cohort `window` 1, summary with `ignore_in_eval`
1, no slowdown floor 1, slowdown over all jobs 1, compare sim wait shifted
1, summary not printed 1, spans not joined 1, queue entries per root 1.

## Not changed

- The simulator, its results and its run logs.
- `resub_*` jobs link to their parent only by name, as before.
- Figure 11's file name (saved as figure 10).
