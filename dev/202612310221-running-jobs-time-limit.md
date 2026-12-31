# Jobs running at sim start keep only what is left of their time limit (R9, #28)

- **Date:** 2026-12-31 02:21
- **Status:** Done (branch `fix/running-jobs-time-limit-28`).
- **Scope:** The first of issue #28's two PRs (part of #28; R10 follows in
  its own PR). Finding R9 of the audit (`dev/202612101234-codebase-audit.md`,
  Phase 3b). Tier 2: behaviour-changing, delta measured against the
  9a858c7 baselines.

## Summary

The initial state starts the jobs that were running at `sim_start` one
second before it, with the runtime they had left. Their time limit was
not cut the same way, so each one's limit ended a full limit after
`sim_start`. That is late by the time the job had already run: median
9.5 h, mean 14.7 h, max 38.3 h for the 1,607 such jobs in the Kestrel
window. Backfill plans a running job's nodes free at the end of its
limit, so it saw these nodes busy for too long.

SLURM's end time for a running job is its real start plus its limit. The
limit now runs from the real start, as the runtime does:
`Timelimit − (sim_start − Start)`. Post-processing restores the full limit
along with the real start and runtime.

The change is large in this window. Against the 9a858c7 baselines
(`scripts/delta_report.py`, original rows, waits are `start − submit`):

| | no plug-in | power plug-in |
|---|---|---|
| starts moved (matched rows) | 35,463 of 39,583 (90%) | 35,214 of 39,583 (89%) |
| earlier / later | 19,593 / 15,870 | 20,316 / 14,898 |
| size: median / p95 / max | 13 min 50 s / 2 h 26 min / 39 h 09 min | 7 min 55 s / 2 h 18 min / 38 h 03 min |
| mean wait | 5.142 → 5.101 h | 4.947 → 4.751 h |
| median wait | 0.652 → 0.764 h | 0.536 → 0.439 h |
| p95 wait | 34.54 → 36.36 h | 36.36 → 34.54 h |
| `resub_*` rows | 52 → 66 | 148 → 55 |
| window jobs: not started by `sim_end` | 33 → 16 | 48 → 48 |
| window jobs: mean wait to `sim_end` | 1.380 → 1.191 h | 0.967 → 0.948 h |
| queued at start: mean wait to `sim_end` | 28.13 → 28.93 h | 29.08 → 27.78 h |
| multi-rack placements (of 953) | 3 → 2 | 3 → 1 |

No job is added or removed, and every job starts on both sides.

## SLURM

SLURM 24.05 (tag `slurm-24-05-3-1`):

- **A running job's end time** is `start_time + time_limit · 60`
  (`job_end_time_reset`, `src/slurmctld/job_mgr.c:18013`). It is fixed
  from the job's real start. A restart of slurmctld keeps it, since the
  job's start and limit are in its saved state.
- **Backfill** plans each running job's nodes free at that end time. In
  `select/cons_tres`'s will-run test (`job_test.c:2400`), the running jobs
  are sorted by `end_time` and removed one at a time until the pending job
  fits.
- **A job already past its end time** is guessed to end at
  `end_time + KillWait` (with `OverTimeLimit` 0), or at `now + 1` if that
  has passed too (`_guess_job_end`, `job_test.c:738`). The sim already does
  nearly the same: a running job's nodes are planned free at
  `max(endlimit − now + OverTimeLimit + KillWait, 1)` seconds from now
  (`controller.py`, `_prep_bf_map`).

So a job that has run for 9 hours of a 48-hour limit has 39 hours left in
SLURM's plans, not 48.

## The fix

- **`scheduler/data_reader.py`**, initial state: `Timelimit` of a job
  running at `sim_start` loses the time it ran before `sim_start`, next to
  the same cut to `Elapsed`. In the sim, `reqtime` is then what is left of
  the limit, and `endlimit = start + reqtime` (`Job.start_job`) is the real
  start plus the limit.
  - **The 1 s offset.** The sim starts these jobs at `sim_start − 1 s`
    (their injected submit), so their `end` and their `endlimit` are both
    1 s early. That was already so for `end`; it is kept, so the two stay
    consistent.
  - **A limit that ran out before `sim_start`** comes out negative. It is
    left negative: in SLURM the job's end time is in the past too, and the
    sim's backfill already plans such a job's nodes free at
    `now + OverTimeLimit + KillWait`, or 1 s from now. The main scheduler
    only checks `job_end` for pending jobs, and a node counts as free only
    when nothing runs on it, so nothing else reads it. There is no such job
    on Kestrel (the shortest remaining limit of the 1,607 is 2 h 12 min).
    A test covers it.
- **`scheduler/post_process.py`**, `prepare_jobs_df`: a job running at
  start gets back its full `reqtime`, as it already got back its real
  start and its full `runtime`. So `reqtime` in the post-processed frames
  (trace and sim side) is the job's real limit.
- **README**: in the results, `runtime` and `reqtime` of a job running at
  `sim_start` are what was left at `sim_start`; post-processing restores
  both.

No column or config key is added.

### The Kestrel jobs

All 1,607 jobs running at `sim_start` are started at 23:59:59 on both
baselines. None has a remaining limit ≤ 0. 518 end 1–33 s after their
(remaining) limit; that is SLURM's kill delay, and 1,087 jobs of the whole
trace do the same (`scripts/check_invariants.py`'s `end − start <=
reqtime` row now counts these 518 too).

## Where the delta comes from

The direct effect is in backfill's plans at the start of the window. The
running jobs' nodes now come free in the plans when their real limits
end, hours earlier than before, so the highest-priority jobs waiting for
many nodes get a planned start within reach, and backfill holds nodes for
them. The clearest case is the two 150-node `standard` jobs queued at
start:

| | baseline start | candidate start | trace start |
|---|---|---|---|
| no plug-in, job A | 09-03 05:09 | 09-03 01:09 | 09-01 22:51 |
| no plug-in, job B | 09-03 01:09 | 09-01 10:00 | 09-01 20:08 |
| power plug-in, job A | 09-03 00:03 | 09-01 10:06 | 09-01 22:51 |
| power plug-in, job B | 09-03 00:11 | 09-01 10:07 | 09-01 20:08 |

Before the fix they waited about two days, while backfill filled the
nodes with smaller jobs; now they start on the first day (job A without
the plug-in still waits). This is read from the outputs: the run logs do
not record backfill's plans, so the mechanism is inferred, not traced.

Everything after that is the knock-on effect of a different machine
state, and its sign depends on the run:

- The first start to move is at 00:25 without the plug-in and at 00:00:34
  with it. 3,109 of the 3,709 starts on 09-01 move without the plug-in,
  3,410 of 3,602 with it.
- **Jobs queued at start** are 5,763 one-node `standard-stdby` jobs
  (standby filler), 360 `short` jobs and a few others. The standby ones
  start 0.78 h later on average without the plug-in and 1.21 h earlier
  with it.
- **Window jobs** (mostly `short`: 26,594 of 31,846) start 0.19 h earlier
  on average without the plug-in and 0.05 h earlier with it.
- Started by the main scheduler / by backfill, over the whole run (the
  end-of-run counts): 6,355 / 33,279 → 6,198 / 33,450 without the
  plug-in, 15,461 / 24,269 → 15,588 / 24,049 with it. Backfill does most
  of the starting in both, and the split moves by under 1%.
- `resub_*` rows (pieces of jobs on nodes that went down) depend on which
  jobs run on a node when it fails, so they move with the placement:
  52 → 66 and 148 → 55.

As context, not a target: starts move a little closer to the trace. Over
the 37,975 jobs not running at start that really started in the window,
the median |sim start − trace start| goes from 1.78 to 1.50 h without the
plug-in (mean 6.24 → 6.16 h) and from 2.21 to 2.20 h with it (mean 5.77 →
5.63 h).

## Verification

All runs: 3-day Kestrel window (2024-09-01 → 2024-09-04), local configs
`configs/kestrel_baseline_conf.yaml` (no plug-in) and
`configs/kestrel_power_baseline_conf.yaml` (power plug-in).

- **Tests** (`python -m pytest`): 285 passed, 1 expected failure (#49);
  4 new tests and one extended:
  - `tests/test_data_reader.py`: a running job's limit becomes what is
    left; a limit that ran out before `sim_start` is negative; queued and
    window jobs keep theirs.
  - `tests/test_initial_state.py` (new): a running job's `endlimit` is its
    real start plus its limit (− 1 s); a job past its limit still runs to
    its trace end; backfill holds the free node for a 2-node job waiting
    on the running job's node, so a 1-node, 90-minute job does not start
    ahead of it.
  - `tests/test_post_process.py`: the results hold the remaining runtime
    and limit, and post-processing restores the full limit on the trace
    and sim side.

  With only `scheduler/` reverted, all five fail, each for its reason
  (e.g. on master the 1-node job is backfilled at 00:10:19).
- **State at load.** A probe dumped every job's scalar fields right after
  `Controller` initialization, on master (9a858c7, its own worktree) and
  on the branch, for both configs. Of 39,582 jobs, only `reqtime`
  differs, only for the 1,607 jobs running at start, and for each by
  exactly the time it ran before `sim_start`.
- **Full runs.** For all 1,607 jobs running at start, `endlimit` is the
  trace start plus the trace limit, minus 1 s, on both configs.
- **Baseline reproduces.** Master (9a858c7) rerun in its own worktree on
  both configs: results identical to `results/baseline_9a858c7.pkl` and
  `results/baseline_power_9a858c7.pkl` (`compare_results.py`). These
  reruns give the start counts in "Where the delta comes from".
- **Delta** against `results/baseline_9a858c7.pkl` and
  `results/baseline_power_9a858c7.pkl`, as in the summary.

After merge, master's output is the new baseline (tier-2 rule):
`baseline_<merge commit>.pkl` and `baseline_power_<merge commit>.pkl`.

## Next

R10 (node events that began before `sim_start` are replayed in full from
the first step) is #28's second PR. Those events fire at the first step,
`init_time` (the first submit minus 1 minute), and each node stays down
for the event's whole length from there. The fix clips them to the
window, so a node down at `sim_start` comes back at the event's real
`TimeEnd`. Open for that PR: whether a node's up time should be the
event's `TimeEnd` itself rather than the firing step plus the duration,
which would also move the up times of events inside the window by the
gap between steps.
