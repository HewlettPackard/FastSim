# Backfill tests see current node usage, as SLURM's will-run does (B10, #34)

- **Date:** 2027-01-01 16:53
- **Status:** Done (branch `fix/backfill-current-usage-34`).
- **Scope:** Issue #34, finding B10 of the audit
  (`dev/202612101234-codebase-audit.md`, Phase 3a.2). Tier 2, a fidelity
  divergence. Part of #34, after B1 (`dev/202612311619-backfill-now.md`,
  #75), B5 (`dev/202701010958-backfill-rack-trim.md`, #76), B6
  (`dev/202701011048-backfill-busy-nodes.md`, #77) and B3
  (`dev/202701011327-backfill-continue.md`, #78); B8 follows. Options
  measured and Option B agreed in chat on 2027-01-01; design comment on #34.

## Summary

The backfill map (`bf_free_blocks`) is a snapshot taken when the cycle
starts. Each busy node joins it when its running job is predicted to end.
The snapshot is right at the cycle start, and then it goes stale for the
rest of the cycle, which is up to `bf_max_time` (11 min 40 s at the site):
- a node whose job ended early stayed busy in the map until the next cycle,
  so backfill could not start or plan jobs on it;
- a node a job took during the cycle (the main scheduler during a yield, or
  a node-failure replacement) stayed free in it, so jobs could be planned on
  it. B6 caught this only when a start-now check met the node.

SLURM doesn't have this problem: running jobs are not in its backfill map,
and every job test reads current usage. Now, at each lock hold, backfill
brings its map up to date with the nodes whose free interval changed since
the last hold. Each test then sees current usage, as in SLURM.

B3 made this divergence larger: with `bf_continue`, cycles run their full
length on the stale map instead of being cut by node changes. It is large
on its own, though: on day 3 the map hid 35–43% of idle nodes before B3 and
43–52% after it.

## SLURM

SLURM 24.05.3 (tag `slurm-24-05-3-1`):

- **The backfill map holds only backfill's own plans.** `node_space` starts
  as a copy of the available nodes when the cycle starts
  (`src/plugins/sched/backfill/backfill.c:1849`, plus nodes resuming).
  Running jobs are added only with `bf_running_job_reserve` (`:1860-1870`),
  which the site's SchedulerParameters doesn't set. Jobs backfill plans are
  added with `_add_reservation` (`:3135`), and jobs it starts with
  `_bf_reserve_running` (`:2836`).
- **Each job test builds its view from the map and current state.** The
  job's usable nodes are its partition's nodes, masked by the nodes up now
  (`bit_and(avail_bitmap, up_node_bitmap)`, `:2461`) and by the map over the
  job's window from `start_res` to its end (`:2466-2509`). Then `_try_sched`
  calls the select plugin in will-run mode.
- **Will-run reads current usage.** cons_tres `_will_run_test`
  (`src/plugins/select/cons_tres/job_test.c:2305`) first tries the job on
  the nodes as they are used now (`:2329-2338`). If it can't run now, it
  copies current usage, removes running jobs in end-time order, and tries
  again after each removal. The job's start is the end of the job that made
  room (`:2400-2500`), or `_guess_job_end` for a job past its limit
  (`:738-768`: the limit plus KillWait and OverTimeLimit, at least now + 1).
  It removes the jobs in groups whose ends fall in a time window (30 s,
  doubling each time), so the predicted start is the end of the last job in
  its group.
- **What a test sees.** Jobs that ended early free their nodes at once;
  jobs started since the cycle began (by the main scheduler during a yield,
  or anything else) hold theirs. A node that comes up during the cycle is
  not in `node_space[0]` and waits for the next cycle (B3's note).

The sim merges the two parts into one snapshot when the cycle starts
(`_prep_bf_map`). A busy node's first free block starts at its job's limit,
or once that has passed, at the limit plus OverTimeLimit and KillWait: the
same prediction as will-run's. So the snapshot matches SLURM's view at the
cycle start, and drifts from it as jobs end and start.

## Size on the baselines

An observe-only probe (`probe_b10.py`, scratchpad) looks at every backfill
lock hold. It counts the nodes idle at that moment (no job, not down, not
reserved), and how many of them the general map does not show free by "now"
(hidden). It also records how many nodes changed their free interval since
the last hold, and how many map blocks there are. After each hold, it checks
every job the hold took from the queue and didn't start: could the job have
started now with current usage, on idle nodes free in the map once each
node's running part is replaced by current usage? And could it with the
map's view alone? Both probe runs were IDENTICAL to the b2403eb baselines.

Idle node-hours during backfill cycles (holds are 2.5 s apart):

| b2403eb baselines | Day 1 | Day 2 | Day 3 |
|---|---|---|---|
| No plug-in: idle / hidden | 2,480 / 320 (13%) | 2,771 / 868 (31%) | 4,282 / 2,218 (52%) |
| Power plug-in: idle / hidden | 2,912 / 309 (11%) | 2,335 / 570 (24%) | 2,597 / 1,118 (43%) |

- Of the jobs a hold tested and didn't start, 314,821 / 287,188 tests (no
  plug-in / power, days 1–3) would have found a start at that moment with
  current usage, counting each node once per hold; with the map alone, none
  would. This counts tests, not lost starts: a hidden node is counted again
  at every hold until the cycle ends. The distinct count is in the
  verification below: on the fix, 28% / 36% of backfill starts land on nodes
  the cycle-start map showed busy.
- Nodes whose free interval changed between holds: 0.2 to 0.5 per hold on
  days 1–2, about 2 per hold on day 3, against 450 to 730 map blocks per
  hold. That sized the fix: the work is per changed node, not per test.

## Options considered

- **A. SLURM's structure: running jobs out of the map, current usage read at
  every test.** The most literal. But the fit walks blocks in start order, so
  every test would regroup every node by its current free time, an O(nodes)
  regroup at each of over half a million tests. It also means rewriting
  `_prep_bf_map`, the `bf_done` bounds and B6's move. Since the sim only
  changes usage between holds, it gives each test the same view as B, so the
  same schedule apart from tie order. Not built.
- **B. Keep the map and bring it up to date at each lock hold (chosen).**
  Described below.
- **C. Rebuild the map at each hold from the live free blocks minus the
  cycle's plans.** Rejected: about 135 times as many rebuilds as cycle
  starts (95,000 holds against 707 cycles on days 1–3 without the plug-in),
  each replaying up to hundreds of plans.

## The fix

`scheduler/partition.py`:
- **`Partitions.changed_nodes` (new):** the nodes whose free interval
  changed. `add_free_block` and `remove_free_block` add to it. Every change
  of a node's free interval already goes through them: job starts and ends
  (`_submit`, `_end_job`), node-failure swaps, nodes going down and up, and
  reservation changes. So the record sits in the data model rather than
  relying on each call site to report changes.

`scheduler/controller.py`:
- **`_prep_bf_map`** records, for each node in the map, when it frees up
  from its running job (`bf_node_free`, 0 if idle, relative to the cycle
  start). Nodes whose free time is past the window are recorded too: if
  their job ends early they join the map. It clears `changed_nodes`, since
  the snapshot is fresh.
- **`_backfill`** calls `_bf_sync` at each lock hold, after setting "now"
  and before testing jobs.
- **`_bf_sync` (new).** For each changed node in the cycle's map that is not
  down, it works out the node's new free time from its current state: now
  if it is idle, otherwise its job's predicted end (`_bf_job_free_time`).
  - **Earlier than before** (its job ended, perhaps followed by a shorter
    one): the node becomes free from the new time to its old one, or to the
    end of its free interval if that is earlier (the window, or the start of
    its next reservation). If it is in a block starting at its old free time,
    which means no plan has taken that start, the block is joined on, so the
    node is free through to the block's end. Joining matters: the fit only
    uses a node for a job if a single block holds the whole job (B5). If
    that makes the node's free stretch longer, `bf_nodes_free_now_max_reqtimes`
    and `bf_max_reqtime` go up and `bf_done` is worked out again, so a cycle
    that had given up on a job size can use the node.
  - **Later than before** (a job started on it): every block of the node
    that starts before the new free time loses that part; a block that ends
    before it is dropped.
  - Within a hold only backfill's own starts change usage, and the carve
    already covers them (with `started_nodes` for the same hold), so each
    test sees current usage, as in SLURM. Backfill's own starts are picked
    up at the next hold, moving their nodes to the job's end.
- **`_bf_job_free_time` (new):** the rule for when a running job's nodes
  free up (its limit, or once that has passed, the limit plus OverTimeLimit
  and KillWait; at least now + 1). `_bf_move_busy_nodes` (B6) now uses it
  too; its results are unchanged.
- **Left alone on purpose:**
  - down nodes, which every test already leaves out (`node.down`, B3's
    `up_node_bitmap` mask); when a node comes back up within the cycle it is
    brought up to date like any other;
  - nodes that weren't in the cycle's map (down or in another reservation
    when it started): as in SLURM they wait for the next cycle;
  - nodes that moved into another reservation: a reservation change ends
    the cycle (B3).
  - `bf_nodes_free_now_max_reqtimes` and `bf_max_reqtime` stay an upper
    bound when nodes are taken, as after B6's move, so the `bf_done` early
    exit stays safe.
  - B6's move and re-test stay for a job running past its limit (the map
    can't know it will overrun). On the fix it runs 83 / 818 times (76 / 26
    on B6's fix runs, before B3).

The map is walked once per hold that has changed nodes, and only for the
reservations they are in. That costs 1.7 s of a power run's 241 s of step
time.

## Divergences that remain

- **Will-run's time windows.** SLURM predicts the start at the end of the
  last job in a group ending within 30 s (the window doubles as it goes), so
  its predicted starts are slightly later than the sim's. Not modelled.
- **Completing nodes.** A node whose job just ended is COMPLETING in SLURM
  until the epilog finishes, and a job that would start on it gets now + 1
  (`backfill.c`, `cg_node_bitmap`). The sim has no epilog.
- **DRAIN** is still modelled as DOWN (#42).
- Within a hold the sim uses the hold's start as "now" for every job (B1's
  note).

## Verification

**Tests:** new `tests/test_backfill_current_usage.py`, 3 tests. Lock holds
60 s apart, one job tested per hold; the job at the top of the queue can't
start, so the main pass stops there and the others can only start by
backfill.
- **A node freed during the cycle is used at the next hold.** R1 has a
  20-minute limit but ends at 00:00:59. J (1 node, 30 minutes) is tested at
  00:01:29. With a 40-minute window the cycle-start map had R1's node free
  only from 00:20 to 00:40, too short for J, so the cycle counted J's size as
  done. On the fix J starts at 00:01:29 on R1's node. On master it waited
  for the next cycle (00:04:59). This covers joining the block and updating
  `bf_done`.
- **A node taken during the cycle isn't planned on.** R2's node goes down at
  00:02 and R2 moves to an idle node. H (3 nodes) is tested at 00:02:29 and
  is planned at R2's end (02:00:29). L (1 node, 60 minutes) is tested at
  00:03:29 and starts on the idle node left before then. On master H was
  planned at 00:30 on R2's new node too, L couldn't fit before that, and it
  waited until 00:08:59.
- **A node that comes up during the cycle waits for the next one:** J
  starts at its test in the next cycle, 00:06:59, as on master.

The first two fail on master. Three mutations each fail one test: not
joining the block, not updating `bf_done`, and not moving taken nodes.

pytest: 328 passed + 1 xfail (#49).

**Probe on the fix** (`probe_b10_fix.py`, scratchpad; both runs IDENTICAL
to the candidate runs):

| Days 1–3 | No plug-in | Power plug-in |
|---|---|---|
| Nodes moved earlier / later | 36,190 / 40,742 | 27,514 / 38,719 |
| Backfill starts | 35,859 | 26,594 |
| ... on nodes the cycle-start map showed busy | 10,044 (28%) | 9,564 (36%) |
| Starts on a busy or down node | 0 | 0 |
| B6 re-tests | 83 | 818 |

**Delta** (`scripts/delta_report.py`, 2024-09-01 to 2024-09-04, against
the b2403eb baselines):

| | No plug-in | Power plug-in |
|---|---|---|
| Starts moved | 37,048 of 39,584 (17,696 earlier) | 36,873 of 39,584 (22,489 earlier) |
| Size of the moves: median / p95 / max | 28m31s / 6h29m / 28h25m | 8m22s / 7h48m / 34h16m |
| Mean wait, original rows (h) | 5.335 → 4.997 | 4.730 → 4.635 |
| Median wait (h) | 1.025 → 0.950 | 0.433 → 0.411 |
| p95 wait (h) | 34.484 → 34.483 | 34.487 → 34.227 |
| `resub_*` rows | 83 → 56 | 74 → 90 |
| Window: not started | 16 → 1 | 44 → 30 |
| Window: mean wait (h) | 1.545 → 1.298 | 0.945 → 0.964 |
| Window: median wait (h) | 0.832 → 0.853 | 0.328 → 0.308 |
| Window: mean bsld (started) | 1.819 → 1.584 | 1.381 → 1.425 |
| Queued at start: mean wait (h) | 28.560 → 27.520 | 27.648 → 26.797 |
| Multi-rack placements | 1 → 2 | 1 → 1 |

- **By submit day** (mean wait of original rows):
  - No plug-in: day 1 23.85 → 23.07 h, day 2 2.04 → 2.43 h, day 3 1.44 →
    1.00 h. Day 3 is now below its level before B3 (1.04 h).
  - Power: day 1 23.11 → 22.53 h, day 2 2.10 → 2.16 h, day 3 0.65 → 0.64 h.
- **Busy node-hours** rise on every day: 52,098 → 52,387, 51,725 → 52,149
  and 49,146 → 49,497 without the plug-in (+0.6%, +0.8%, +0.7%); 51,710 →
  52,005, 52,280 → 52,480 and 48,389 → 48,617 with it (+0.6%, +0.4%, +0.5%).
- **Why day 2 rises without the plug-in.** Almost all of it is 1-node jobs
  (mean 1.91 → 2.31 h; 2-4 nodes 6.47 → 6.49 h). The cluster is full, so
  backfill starting the day-1 backlog earlier on freed nodes pushes later
  arrivals back; total waiting falls. With the plug-in the rise is in 2–4
  node jobs (1.18 → 3.08 h, 192 jobs); 1-node jobs barely move (2.13 →
  2.14 h).
- **Runtime.** Wall time 260 → 286 s without the plug-in (+10%) and 235 →
  284 s with it (+21%), all four runs at once on one machine. The sync is
  1.7 s of that. The rest is backfill doing work the stale map let it skip:
  with the power plug-in, `_get_backfill_jobs` takes 56.5 → 96.1 s and
  cycle starts 31.3 → 41.4 s, because more nodes are free, fewer
  reservations count as done, and more plans are carved. That is B8's
  target.
- **`resub_*` rows** (83 → 56 / 74 → 90): node-down moments where no free
  node could take the job. As after B1, B6 and B3, this count follows small
  changes in which nodes are busy on day 3.

**Invariant harness** (`scripts/run_with_invariants.py`, both configs):
every step checked (174,066 / 169,397); only the known R2 failure (#41, a
reservation job on a node outside its partition); both harness runs
IDENTICAL to the candidate runs.

**New baselines:** `results/baseline_<merge sha>.pkl` and
`results/baseline_power_<merge sha>.pkl`, from the branch's runs.

## Next

- B8 (byte-identical speed-up), the last of #34, measured against the new
  baselines. The added backfill work above is where it can help.
