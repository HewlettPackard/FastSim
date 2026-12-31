# `default_queue_depth` read from slurm.conf (R7) and the standard delta report (#27)

- **Date:** 2026-12-31 01:45
- **Status:** Done (branch `fix/default-queue-depth-27`).
- **Scope:** Issue #27, the first tier-2 (behaviour-changing) fix of the
  audit (`dev/202612101234-codebase-audit.md`, finding R7 in Phase 3b; the
  delta report is specified in Phase 5, "Rules for the fix phase"). One
  new finding, L7, recorded and not changed.

## Summary

`config.read_slurm_conf_params` put the SchedulerParameters value through
`str.lstrip("SchedulerParameters=")`. `lstrip` strips a *set of
characters*, not a prefix, and `read_slurm_conf` had already split the
key from the value, so the line did nothing but eat the leading letters
of the first entry that are in that set. Kestrel's line starts
`default_queue_depth=10750`; it was stored as `fault_queue_depth`, and
event-triggered scheduling passes used the built-in depth of 100. The
line is removed.

The fix changes nothing but the depth: on both Kestrel baselines its
results and run logs are byte-identical to master run with
`default_queue_depth: 10750` set in the YAML. Against the baselines
(measured with the new `scripts/delta_report.py`):

| | no plug-in | power plug-in |
|---|---|---|
| starts moved (matched rows) | 7,960 of 39,593 (20%) | 26,464 of 39,598 (67%) |
| earlier / later | 1,524 / 6,436 | 19,357 / 7,107 |
| size: median / p95 / max | 8 s / 3 min 28 s / 1 h 01 min | 1 min 24 s / 1 h 06 min / 9 h 38 min |
| mean wait, original jobs (`start − submit`) | 5.140 → 5.142 h | 4.935 → 4.947 h |
| median wait, original jobs | 0.651 → 0.652 h | 0.565 → 0.536 h |
| `resub_*` rows | 38 → 52 | 142 → 148 |
| window cohort: not started by `sim_end` | 33 → 33 | 32 → 48 |
| window cohort: mean wait to `sim_end` | 1.378 → 1.380 h | 0.939 → 0.967 h |
| queued-at-start cohort: mean wait to `sim_end` | 28.132 → 28.132 h | 29.172 → 29.075 h |
| multi-rack placements | 3 → 3 (of 953 multi-node jobs) | 3 → 3 |

The no-plug-in numbers are the audit's 3b counterfactual exactly (7,960
of 39,593; 5.140 → 5.142 h; `resub_*` 38 → 52), as expected: that run set
the same depth in the YAML, and nothing since has changed the schedule.

## SLURM

SLURM 24.05 (`src/slurmctld/job_scheduler.c`, tag `slurm-24-05-3-1`):

- **Parsing** (`_schedule`, `:1147`): `xstrcasestr(slurm_conf.sched_params,
  "default_queue_depth=")` finds the option anywhere in the
  SchedulerParameters string, ignoring case; the value is `atoi`'d; a
  negative value is ignored with an error; absent, the depth is 100.
- **Use** (`:1574`): `if (!full_queue && (job_depth++ > def_job_limit))
  break;`. The limit applies to passes that are not full-queue. The
  periodic pass every `sched_interval` (`controller.c:2294`) is full-queue;
  passes triggered by events (a job ending, a submit, ...) use the depth.
  slurm.conf(5): "The default number of jobs to attempt scheduling (i.e.
  the queue depth) when a running job completes or other routine actions
  occur ... The main scheduling loop will run (ignoring this limit) on a
  less frequent basis as defined by the sched_interval option."

FastSim already models the two kinds of pass the same way
(`controller.py`, `run_sim`: the depth is set only on the event-triggered
branch, and a periodic pass tests the whole queue). Its entry loop already
parses SchedulerParameters as SLURM does (keys case-insensitive,
`key=value`, a bare flag is True). The negative-value check is not added
(no change beyond R7 in this PR).

## The fix

`scheduler/config.py`: the `value.lstrip(key + "=")` line and the comment
that kept it until this PR are removed. Tests (`tests/test_config.py`):

- `SchedulerParameters=default_queue_depth=10750,bf_continue` gives
  `default_queue_depth == 10750` and no `fault_queue_depth` field;
- `SchedulerParameters=sched_interval=30` (also starts with stripped
  letters) gives 30 s and no `_interval` field.

The test fails on master's `config.py` and passes with the fix.

No config needs changing: `default_conf.yaml` documents 100 (SLURM's
default), and the Kestrel configs have the option commented out, so the
slurm.conf value now applies.

## Where the delta comes from

Both runs first differ at 2024-09-02 17:19:01, a day and a half in: until
then no event-triggered pass reached a 101st job that could start. After
that the moves spread through the rest of the window (no-plug-in moved
starts per 6 h of baseline start: 1, 37, 133, 1,281, 2,479, 3,997 from
2024-09-02 12:00 to 2024-09-03 18:00). Without the plug-in they stay
small: 6,658 of the 7,960 moves are a minute or less, 7,928 ten minutes
or less, and only one is over an hour. Periodic passes (every
`sched_interval`) and backfill start most jobs, and they never had the
limit, so a job the shallow pass missed was usually started within a
minute or two anyway.

With the power plug-in the same first change spreads much further (5,799
moves over ten minutes, 1,447 over an hour, 16 more window jobs not
started by `sim_end`). Only 173 matched jobs have a different
`site_factor`, so the plug-in's own inputs barely change (its fallback
power reads the jobs that ended in the last 24 h); the larger spread is
the ordinary knock-on of different starts under that config's priority
order. Not investigated further: the cause isn't needed to accept the
fix, and both baselines move to the fixed code.

The queue never reaches the new depth: on the baselines at most about
6,129 jobs are pending at once (upper bound from `submit`/`start` in the
results), so with 10,750 every event-triggered pass now tests the whole
queue on Kestrel.

## The delta report (`scripts/delta_report.py`)

Specified in the audit note's Phase 5 ("Standard delta report"); every
tier-2 PR measures its delta with it, against the baseline it was made
on. `python scripts/delta_report.py BASELINE.pkl CANDIDATE.pkl --sim-start
... --sim-end ...` prints:

1. both paths (name the baseline by its commit; deltas depend on the order
   fixes land in);
2. **rows** matched by `uniq_id`: original, `resub_*` and all, on each
   side, and rows only in the candidate (added) or only in the baseline
   (removed). `resub_*` rows' `uniq_id` comes from their own name and
   submit time, so a different node-failure history shows as added and
   removed rows (41 and 27 here without the plug-in);
3. **starts**: matched rows that started at a different time, earlier and
   later, the size of the moves (median, p95, max, as H:MM:SS), and rows
   that started on one side only;
4. **wait** (`start − submit`, hours): mean, median and p95 over original
   jobs and over all rows that started, baseline / candidate / delta;
5. **window metrics**: the simulator side of
   `post_process.window_summary` (#26) per cohort: jobs, not started by
   `sim_end`, mean and median wait counted up to `sim_end`, mean bounded
   slowdown. Added beyond the Phase 5 list: once #29 keeps jobs that
   haven't started by `sim_end`, `start − submit` leaves them out, and
   these are the metrics decided for comparing runs;
6. **multi-rack placements**: jobs whose *first* nodes span more than one
   rack (the first placement is rebuilt from `assigned_nodes` and
   `node_changes` with `post_process._first_nodes`, as
   `scripts/check_placement.py` does), out of the multi-node jobs.

It always exits 0 (it reports; `compare_results.py` is the identity
check). It takes about a second on a 3-day Kestrel run.

The rack rule (`nid[:5]`) moved from `Node.__init__` into
`partition.node_rack`, used by both the simulator and the report, so the
report follows when #37 makes the rule configurable. Behaviour-preserving:
that commit's results and run logs are byte-identical to master on both
baselines.

Tests (`tests/test_delta_report.py`, 9): `Node.rack` is `node_rack`; a run
against itself has no delta; on a small two-rack run with a candidate
derived from it (one start moved 90 s, one row removed, a `resub_` row
added): row counts per set, start moves, waits, the window cohorts, a
3-node job counted as multi-rack, a job swapped into a second rack after
it started not counted (and counted when the change record is missing),
every section printed, duplicate `uniq_id` an error.

## New finding: L7 (not changed)

**L7 — the event-triggered depth is counted differently from SLURM.**
SLURM breaks when `job_depth++ > def_job_limit`, so a pass tests
`default_queue_depth + 1` jobs; the sim stops after exactly
`default_queue_depth` (`if self.num_sched_test_step >= sched_depth:
break`). SLURM also counts a job only once it passes the earlier checks
in the loop (partition limits via `job_limits_check`, `partition_job_depth`,
array limits, `max_sched_time`, `sched_max_job_start`), while the sim
counts every job it looks at, including ones it then skips for a QOS hold
or a failed partition (SLURM counts those too: its QOS checks and
`_failed_partition` come after the depth test). No effect on Kestrel
after this fix, since the queue never exceeds the depth; it matters for a
site with a small depth. For #35 (when scheduling passes run), with L4's
missing limits in #36.

## Verification

All runs: 3-day Kestrel window (2024-09-01 → 2024-09-04), local configs
`configs/kestrel_baseline_conf.yaml` (no plug-in) and
`configs/kestrel_power_baseline_conf.yaml` (power plug-in), each commit in
its own worktree.

- Commit 1 (rack function and delta report): results identical to
  `results/baseline_6b77a21.pkl` and `results/baseline_power_6b77a21.pkl`
  (`compare_results.py`); `logfile`, power log and sreport log
  byte-identical to master's on both configs.
- Commit 2 (the fix): results and all three run logs byte-identical to
  master with `default_queue_depth: 10750` in the YAML, on both configs.
  Delta against the baselines as in the summary.
- `python -m pytest`: 281 passed, 1 expected failure (#49).
- The delta report on a baseline against itself: every delta 0.

After merge, master's output is the new baseline (tier-2 rule):
`baseline_<merge commit>.pkl` and `baseline_power_<merge commit>.pkl`.
