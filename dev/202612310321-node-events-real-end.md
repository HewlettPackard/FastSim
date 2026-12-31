# A node comes back at its event's real end (R10, #28)

- **Date:** 2026-12-31 03:21
- **Status:** Done (branch `fix/node-events-at-sim-start-28`).
- **Scope:** The second and last of issue #28's two PRs (closes #28; the
  first, R9, is `dev/202612310221-running-jobs-time-limit.md`). Finding R10
  of the audit (`dev/202612101234-codebase-audit.md`, Phase 3b), plus the
  up-time question R9's note left open. Tier 2: behaviour-changing, delta
  measured against the 3a9fbdd baselines. Design posted on #28.

## Summary

Node events kept a duration, `TimeEnd − TimeStart`, and the controller
brought a node back at the step that fired the event plus that duration.
Two things followed:

- **R10.** An event that began before `sim_start` fires at the first step,
  so the node stayed down for the event's whole length again from there:
  31 events on 31 simulated nodes, each down too long by a median 38.4 h
  (max 54.8 h).
- **The firing lag.** An event inside the window fires at the first step
  at or after its `TimeStart`, a median 1 s later in the window (max
  22.5 s), and the node came back late by the same amount. Back-to-back
  events added their lags together.

In SLURM an event's `TimeEnd` is when the node was resumed; there is no
duration. Each down-schedule entry now holds the event's real `TimeEnd`,
and the node is back at the first step at or after it. One change fixes
both: a pre-window event still fires at the first step, and the node is
back at its real end.

Against the 3a9fbdd baselines (`scripts/delta_report.py`, original rows,
waits are `start − submit`), for the fix and for a probe-only variant that
gives the real end to pre-window events only (so in-window events keep the
firing step + duration):

| | no plug-in: fix | no plug-in: pre-window only | power: fix | power: pre-window only |
|---|---|---|---|---|
| starts moved (matched rows) | 32,346 of 39,583 | 19,189 of 39,588 | 31,547 of 39,584 | 18,158 of 39,592 |
| earlier / later | 19,762 / 12,584 | 11,359 / 7,830 | 19,764 / 11,783 | 13,341 / 4,817 |
| size: median / p95 / max | 6 min 15 s / 3 h 42 min / 8 h 57 min | 1 min 22 s / 9 min 35 s / 6 h 12 min | 2 min 18 s / 1 h 54 min / 11 h 19 min | 55 s / 1 h 37 min / 1 h 59 min |
| first start to move | 09-01 09:56 | 09-03 07:58 | 09-01 09:56 | 09-03 07:58 |
| mean wait | 5.101 → 5.202 h | 5.101 → 5.093 h | 4.751 → 4.646 h | 4.751 → 4.689 h |
| median wait | 0.764 → 0.616 h | 0.764 → 0.770 h | 0.439 → 0.419 h | 0.439 → 0.420 h |
| `resub_*` rows | 66 → 49 | 66 → 25 | 55 → 50 | 55 → 55 |
| window jobs: not started by `sim_end` | 16 → 15 | 16 → 13 | 48 → 30 | 48 → 48 |
| window jobs: mean wait to `sim_end` | 1.191 → 1.341 h | 1.191 → 1.182 h | 0.948 → 0.820 h | 0.948 → 0.871 h |
| queued at start: mean wait to `sim_end` | 28.93 → 28.80 h | 28.93 → 28.93 h | 27.78 → 27.79 h | 27.78 → 27.78 h |
| multi-rack placements (of 953) | 2 → 2 | 2 → 2 | 1 → 1 | 1 → 1 |

No job is added or removed, and every job starts on both sides. The
pre-window part alone shortens waits a little on both configs, as more
nodes are up. The in-window part moves node returns by seconds, starting
on the first day, and that spreads to most starts; its sign differs
between the configs (see "Where the delta comes from").

## SLURM

SLURM 24.05 (tag `slurm-24-05-3-1`):

- **Event rows are written when a node's state changes.** Going down,
  `as_mysql_node_down` closes the node's open row (`time_end =
  event_time`) and inserts one with `time_start = event_time`
  (`src/plugins/accounting_storage/mysql/as_mysql_cluster.c`). A resume
  calls `clusteracct_storage_g_node_up(..., now)`, and `as_mysql_node_up`
  sets the open row's `time_end` to that time (`node_mgr.c:1827`, the
  `NODE_RESUME` path of `update_node`; slurmd registration has its own
  calls). slurmctld passes `now` each time.
- **There is no duration.** Nothing in SLURM schedules a node's return. It
  comes back when an admin resumes it or slurmd registers again, and that
  moment is the row's `TimeEnd`.
- **A node down at sim start.** Node state is saved in `StateSaveLocation`
  and reloaded when slurmctld restarts, so a node with an open event at
  `sim_start` is down (or drained) then and back at `TimeEnd`.
- **One node's events never overlap.** A node has at most one open row
  (`time_end = 0`), and the next down closes it before opening another.

## The fix

- **`scheduler/data_reader.py`**:
  - `get_node_events` no longer adds a `Duration` column; `TimeEnd` is
    kept as read (or the dump time, for an event still open, DR4).
  - Each node's `down_schedule` entry is `[TimeStart, TimeEnd, State,
    Reason]`.
  - `merge_adjacent_down_events` merges an event that starts at the
    previous one's end with the same state, as before, by comparing with
    that end.
- **`scheduler/controller.py`**, `_check_down_nodes`:
  - A node brought down is set down until the event's `TimeEnd`. It comes
    back at the first step at or after that, since node returns are
    checked at each step (unchanged).
  - **A node already down when its next event starts** means the two
    events overlap (SLURM never records that; hand-made input can). It
    stays down until the later of the two ends, and `down_nodes` is
    re-sorted. Before, the second event was put off until the node came
    back and then ran its whole length, so the node was down longer than
    either event.
  - Comments and docstrings say "end time" instead of "duration"
    (`partition.py` too).
- **README** ("Down nodes"): when a node goes down and comes back,
  including an event that began before `sim_start`.

No column or config key changes. The order of the step is unchanged: node
returns, then node downs, then scheduling. So with back-to-back events
(the second starting at the first's end, with a different state, so not
merged) the node comes up and goes down again in one step, and no job is
placed in between.

### When pre-window events fire

`init_time` is 23:58:59 (the first submit, the running jobs' injected
`sim_start − 1 s`, minus 1 minute), but the loop's first step is the first
event after it, the first backfill pass at 23:59:29 (R9's note said
"`init_time`"; it is this first step). All 31 pre-window events fire
there, before the running jobs are placed at 23:59:59, so none of those
jobs lands on a node that was down at `sim_start`. The audit's suggested
fix, clipping `TimeStart` to `sim_start`, would have fired them at the
first step after 00:00:00, after the running jobs were placed, and made
the sim swap or split those jobs. Keeping `TimeStart` and using `TimeEnd`
avoids that without the reader needing to know the first step.

### Events shorter than the firing lag

53 events of the whole run (6 in the window) end before the step that
fires them; they last 0–5 s or so (5 are 0 s long). As before, the node
goes down at that step and is back at the next one, since returns are
checked before downs. This is unchanged: before, the node was back at the
firing step plus a few seconds, which is also the next step or the one
after. Skipping them would drop events the trace records; left as is.

## The Kestrel events

From the 3a9fbdd no-plug-in config, read from the down schedules right
after `Controller` initialization (one dump, so both configs have the
same events):

- 9,028 events on the 2,314 simulated nodes after merging; 900 begin in
  the window, on 540 nodes. No two events of one node overlap.
- **Pre-window:** 31 events on 31 nodes (26 DRAIN, 5 DOWN). The audit
  counted 38: the other 7 are on nodes outside the simulated partitions
  (including the one that began 16.3 days before), so they never reach
  the sim.
- Of the 31, 6 really end in the window (all on 09-03, from 07:57); in
  the sim before the fix only 2 nodes came back before `sim_end`.

Node-hours down in the window, sim (from the times each node went down
and came back, recorded by a probe wrapped around `_check_down_nodes`) vs
the trace (the events clipped to the window):

| | trace | before (3a9fbdd) | fix |
|---|---|---|---|
| the 31 pre-window nodes | 2,177.4 | 2,228.8 (+51.4) | 2,177.4 (+0.0) |
| the other 2,283 nodes | 326.9 | 328.0 (+1.1) | 327.0 (+0.1) |
| nodes down at `sim_end` | 44 | 47 | 44 |
| events put off because the node was still down | — | 15 (11 on pre-window nodes) | 0 |

The +51 node-hours is about 0.03% of the window's capacity (2,314 nodes ×
72 h). It includes 11 later events on the pre-window nodes that found the
node still wrongly down, were put off, and then ran their full length.
The other 4 put-off events were back-to-back pairs whose second event
arrived while the first was still down from its lag. The remaining 0.1
node-hours is the sim's step: a node is back at the first step at or after
`TimeEnd`.

The firing lag over the whole run (events that fired normally): median
7 s, p95 26.5 s, max 32 s; in the window median 1 s, max 22.5 s. Steps are
dense while the queue is busy and sparser after the window.

## Where the delta comes from

- **The pre-window part** first moves a start at 09-03 07:58, right after
  the first of the six pre-window nodes really came back (07:57:35). Until
  then the two runs are identical. It shortens waits a little on both
  configs.
- **The in-window part** moves node returns by seconds. The first start
  to move is at 09-01 09:56, by 2.5 s (a queued-at-start one-node job), on
  both configs. From there the difference spreads, as small timing changes
  do in this sim (R7, #27, moved 20% of starts by seconds-scale changes).
- **Most of the wait change is on day 3**, when 24,412 jobs are submitted,
  22,394 of them to `short`:

  | day-3 submissions: mean change in wait to `sim_end` | `short` (22,394) | `standard` (1,699) |
  |---|---|---|
  | no plug-in, fix | +0.29 h | −1.00 h |
  | power plug-in, fix | −0.16 h | −0.20 h |
  | no plug-in, pre-window only | −0.01 h | −0.08 h |

  Without the plug-in, the burst's order shifts in favour of `standard`
  jobs and against `short`; with it, both wait less. Mean wait over all
  jobs follows `short`, so it rises without the plug-in and falls with
  it. As in R9, this is read from the outputs; the run logs do not record
  the schedulers' decisions, so the mechanism is inferred, not traced.
- `resub_*` rows depend on which jobs run on a node when it fails, so they
  move with the placement (66 → 49, 55 → 50). Rows with node changes
  (swaps or shrinks): 598 → 596 and 564 → 554.

## Work preserved

No job is added or removed, every job runs its trace runtime, and no node
holds two jobs at once (`scripts/check_placement.py` on both fix runs).
The nodes are down exactly as long as the trace says, to within one step,
so the capacity the trace had is the capacity the sim has: the
sim runs the same work on the same machine.

## Verification

All runs: 3-day Kestrel window (2024-09-01 → 2024-09-04), local configs
`configs/kestrel_baseline_conf.yaml` (no plug-in) and
`configs/kestrel_power_baseline_conf.yaml` (power plug-in).

- **Tests** (`python -m pytest`): 290 passed, 1 expected failure (#49);
  5 new tests, 2 updated:
  - `tests/test_node_events.py` (new). These set the controller's time
    and call `_check_down_nodes` directly, because the sim's step times
    are irregular and a few seconds of lag can't be seen through job
    starts:
    - an event fired 15 s late still brings the node back at its
      `TimeEnd`;
    - back-to-back events (DRAIN then DOWN): the node is down until the
      second event's end, with nothing put off;
    - overlapping events (one ending later, one inside the first): the
      node is down until the later end.
  - `tests/test_initial_state.py`: a node drained since two days before
    sim start is down when the running job is placed (so that job runs
    on the other node) and back at its `TimeEnd`, when a two-node job
    starts. Before, it was back two days later (49 h after the first
    step).
  - `tests/test_data_reader.py` and `tests/test_speedups.py`: the event
    frame and the down schedule hold `TimeEnd` instead of a duration.

  With only `scheduler/` reverted, the five new tests fail for their
  reasons (e.g. the node is back at 00:40:30 instead of 00:40:15), and the
  `test_speedups.py` one because the format changed.
- **Node probe** (no plug-in, fix): the node-hours table above; no down
  node ever had a running job, checked before and after every
  `_check_down_nodes`.
- **Baseline reproduces.** Master (3a9fbdd) rerun in its own worktree on
  both configs: results identical to `results/baseline_3a9fbdd.pkl` and
  `results/baseline_power_3a9fbdd.pkl` (`compare_results.py`).
- **Placement:** `scripts/check_placement.py` finds no node held by two
  jobs at once in either fix run.
- **Delta** against the 3a9fbdd baselines, and the pre-window-only
  variant (a scratch worktree of the branch with in-window events'
  up time set back to the firing step + duration), as in the summary.

After merge, master's output is the new baseline (tier-2 rule):
`baseline_<merge commit>.pkl` and `baseline_power_<merge commit>.pkl`.

## Next

#28 is done. The next tier-2 issue in the audit's order is #30 (R3,
node-down shrink/terminate leaks QOS quota, power and energy).
