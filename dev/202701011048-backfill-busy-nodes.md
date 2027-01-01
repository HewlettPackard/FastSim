# Backfill moves a busy node to its real free time and tests the job again (B6, #34)

- **Date:** 2027-01-01 10:48
- **Status:** Done (branch `fix/backfill-busy-34`).
- **Scope:** Issue #34, finding B6 of the audit
  (`dev/202612101234-codebase-audit.md`, Phase 3a.2). Tier 2, a bug. Part
  of #34, after B1 (`dev/202612311619-backfill-now.md`, #75) and B5
  (`dev/202701010958-backfill-rack-trim.md`, #76); B3 and B8 follow in
  their own PRs. Plan agreed in chat on 2027-01-01. No design comment: the
  fix moves the start-now step to SLURM's mechanism and changes no schema
  or configuration.

## Summary

The backfill map is a snapshot of the free node blocks taken when the cycle
starts. When backfill finds a job that can start "now", it checks the
chosen nodes' real state. A chosen node can be busy for three reasons:
- the main scheduler started a job on it during a lock yield;
- its job has passed its time limit and is still running, within
  OverTimeLimit + KillWait (the map shows a running job's node free from
  its limit while that is still ahead);
- backfill chose it for another job earlier in the same hold.

If any chosen node was busy, the job was not started. The bookkeeping still
carved its window out of the map on all the chosen nodes, and the job was
not tested again in the cycle. So it was neither started nor planned.

The audit expected the harm to be free nodes blocked for the rest of the
cycle. On the baselines that never happened; the harm fell on the job
itself:
- **Case 1:** in rack mode the job picks the rack with the most nodes free
  in the snapshot. That count includes nodes taken since, so the chosen
  rack could be fully busy while another rack had a free node. The job
  could have started at once but didn't.
- **Case 2:** no node was really free. SLURM plans such a job for when the
  busy nodes free up; the sim left it unplanned.

Now, when a chosen node is busy, every busy node in the job's start-now
blocks moves in the map to when it really frees up, and the job is tested
again at once. It then starts on nodes that are really free, or is planned
for the real free time.

## SLURM

SLURM 24.05.3 (tag `slurm-24-05-3-1`):

- **Running jobs are not in the backfill map by default.** Backfill's
  node_space starts as every available node
  (`src/plugins/sched/backfill/backfill.c:1849`); running jobs are added
  only with `bf_running_job_reserve` (`:1860-1870`), which the site's
  SchedulerParameters doesn't set. Jobs backfill starts in the cycle are
  added as it starts them (`_bf_reserve_running`, `:2836`).
- **The will-run test sees current usage.** `_try_sched` calls the select
  plugin in will-run mode. cons_tres first tries the job on the nodes in use
  now (`src/plugins/select/cons_tres/job_test.c:2329-2338`, `_will_run_test`),
  which include jobs the main scheduler started during a yield. If that
  fails it removes running jobs in end-time order and predicts the start at
  the end of the one that makes room (`:2400-2500`); for a job already past
  its end, at its end plus KillWait and OverTimeLimit (`_guess_job_end`,
  `:738-768`, or now + 1 if that has passed).
- **A failed start still reserves.** If `_start_job` fails after the
  will-run test said the job fits, backfill logs "planned start … failed",
  drops through and reserves the nodes "based upon original state"
  (`backfill.c:2873-2880`), and the job isn't retried in the cycle. That is
  what the sim's carve copied, but SLURM seldom gets there, because its
  will-run test has already looked at current usage. The sim got there
  because its fit reads only the snapshot.

The sim's snapshot matches SLURM's prediction for the nodes running jobs
when the cycle starts: a node is free at its job's limit if that is still
ahead, otherwise at the limit plus OverTimeLimit and KillWait
(`_prep_bf_map`). The fix applies the same rule to nodes found busy later.

## Size on the baselines

A probe (`probe_b6.py`, scratchpad) observes the start-now check in
`_get_backfill_jobs` without changing anything. For every check that finds a
chosen node busy, it records the cause, the free nodes carved with it, the
nodes really free at that moment (in a block that starts by now and holds
the job, in its partition, not busy, and per rack), and which later tests in
the cycle could have used a carved free node. Both probe runs were IDENTICAL
to the 634b6e6 baselines.

| 634b6e6 baselines | No plug-in | Power plug-in |
|---|---|---|
| Start-now checks | 35,535 | 26,009 |
| Checks that found a chosen node busy | 309 (308 jobs) | 715 (707 jobs) |
| Free nodes carved with them | 0 | 0 |
| Busy nodes: main scheduler during the cycle | 293 | 702 |
| Busy nodes: past the limit, in OverTimeLimit + KillWait | 18 | 21 |
| Busy nodes: chosen earlier in the hold | 0 | 0 |
| Case 1, another rack could take the job now | 292 (later start: median 42 min, p90 49 min) | 308 (median 83 min, p90 85 min) |
| Case 2, no node really free | 17 (median 4 min) | 407 (median 2 min) |

- Almost all are 1-node jobs in rack mode (one 3-node and one 8-node job
  too, every chosen node busy), mostly on day 3.
- Every chosen node was busy in every case, so no free node was carved, and
  no later test in a cycle met a wrongly carved node. The second test below
  shows the free-node case on a small workload.
- The nodes past their limit were 2.5 to 30 s short of their limit plus
  padding (KillWait is 30 s at the site).

## The fix

`scheduler/controller.py`:
- **`_get_backfill_jobs`, at the start-now check.** If a chosen node is
  busy and the job hasn't just been tested again, `_bf_move_busy_nodes`
  moves the busy nodes, and the job is tested again at once. The re-test
  doesn't count as another try (SLURM tests the job once), and it skips the
  queue checks and `bf_done` update already done for the job. If the
  re-test still finds a busy node (not seen on the baselines), the old path
  runs: the nodes are reserved anyway, as SLURM does when a start fails.
- **`_bf_move_busy_nodes` (new).** For each busy node in the job's selected
  blocks (all of which start by now), it removes the node from its block in
  the reservation's map and adds it back from its real free time to the
  block's end. The real free time is, for a node chosen earlier in the
  hold, that job's end; for a running job, its limit, or once that has
  passed, the limit plus OverTimeLimit and KillWait; and never before now +
  1 s.
- **`started_nodes`** becomes a dict from node to its job's end (now +
  limit, relative to the cycle's start), so a node chosen earlier in the
  hold can be moved too. Membership tests are unchanged.
- **Unchanged:** `bf_nodes_free_now_max_reqtimes` and `bf_max_reqtime` are
  not updated when nodes move. They stay an upper bound on what fits, so the
  `bf_done` early exit is still safe; it can only come later.

The nodes move only when a start-now check fails (76 / 26 times per run on
the fix), so the cost is negligible.

## Divergences that remain

- **Plans still read the snapshot alone.** A node the main scheduler takes
  during a cycle is seen only when a start-now check meets it; a job
  planned for later in the cycle can still be planned on it. A node whose
  job ends early stays busy in the map until the next cycle. SLURM's
  will-run test sees both at every test. Recorded as B10 in the audit note.
- Within a hold the sim uses the hold's start as "now" for every job (B1's
  note).

## Verification

**Tests:** new `tests/test_backfill_busy.py`, 2 tests. Both use lock holds
60 s apart and one job tested per hold, and both fail on master.
- **Start on a free rack:** rack r0001 has two nodes, r0002 one. R1 and R2
  on r0001 pass their limit at 00:01:20 and run 20 s into a 30 s KillWait.
  H (all three nodes, longer than the window) can't be planned and stops
  the main pass. J (1 node, tested at 00:01:29) waits for one rack. On the
  fix J starts at once on r0002n1. On master r0001 was chosen, J was left
  unstarted, and it waited for H until 02:01:40.
- **No carve on a free node:** R on n1 passes its limit at 00:01:20 and
  runs 5 of its 10 minutes of OverTimeLimit. J (both nodes) is tested at
  00:01:29 and needs n1. On the fix J is planned for n1's real free time,
  and L (1 node, 5 minutes) starts on n2 at its hold, 00:02:29. On master
  J's window was carved out of n2 as well, and L waited until 02:16:20.

pytest: 322 passed + 1 xfail (#49).

**Probe on the fix** (`probe_b6_fix.py`): 76 / 26 re-tests (busy nodes: 74
running and 2 chosen earlier in the hold / 26 running). 19 / 19 jobs then
started at once, 57 / 7 were planned, and no re-test found a busy node
again. Both probe runs IDENTICAL to the candidate runs.

**Delta** (`scripts/delta_report.py`, 2024-09-01 to 2024-09-04, against
the 634b6e6 baselines):

| | No plug-in | Power plug-in |
|---|---|---|
| Starts moved | 23,422 of 39,583 (13,380 earlier) | 27,172 of 39,585 (12,631 earlier) |
| Size of the moves: median / p95 / max | 52 s / 13m25s / 9h33m | 25 s / 11m00s / 8h26m |
| Mean wait, original rows (h) | 5.135 → 5.123 | 4.630 → 4.630 |
| Median wait (h) | 0.686 → 0.686 | 0.378 → 0.388 |
| p95 wait (h) | 36.108 → 36.108 | 34.540 → 34.538 |
| `resub_*` rows | 5 → 53 | 49 → 60 |
| Window: not started | 16 → 16 | 59 → 44 |
| Window: mean wait (h) | 1.263 → 1.246 | 0.818 → 0.821 |
| Window: median wait (h) | 0.564 → 0.564 | 0.269 → 0.278 |
| Window: mean bsld (started) | 1.582 → 1.566 | 1.276 → 1.285 |
| Queued at start: mean wait (h) | 28.759 → 28.762 | 27.647 → 27.646 |
| Multi-rack placements | 1 → 1 | 1 → 1 |

- **Where the runs part.** On both configs the first moved start is the
  first B6 event (day 2, 14:52:59 without the plug-in, 07:45:19 with it);
  everything after is knock-on. Of the jobs the probe flagged on master,
  302 of 309 / 648 of 715 start earlier on the fix (median 42 min / 18 s).
- **`resub_*` rows.** A resub is spawned when a node goes down under a job
  and no free node can replace it. All of them are on day 3, when the
  cluster is nearly full. At the 30 node-down moments that spawned one in
  either run (no plug-in), the fix has more busy nodes at 21 (mean 2,142.7
  → 2,147.9), so fewer replacements are found. Busy nodes per day
  (time-weighted) are unchanged within 0.1% on both configs. This count is
  sensitive to small changes in the node map: B1 moved it 54 → 5.
- **Window jobs not started (power) 59 → 44.** These are the same 15 1-node
  `short-stdby` jobs, submitted on day 2 around 01:14, that B1 pushed past
  `sim_end`. On the fix they start at 22:54-22:56 on day 3, 63-66 minutes
  before the end (in the a0b8e53 baseline, 63-119 minutes before).

**Invariant harness** (`scripts/run_with_invariants.py`, both configs):
every step checked (173,676 / 167,888); only the known R2 failure (#41, a
reservation job on a node outside its partition); both harness runs
IDENTICAL to the candidate runs.

**New baselines:** `results/baseline_<merge sha>.pkl` and
`results/baseline_power_<merge sha>.pkl`, from the branch's runs.

## Next

- B3 (node changes during a cycle empty the backfill queue; a divergence
  with `bf_continue`), then B8 (byte-identical speed-up, last). B10 (plans
  read only the snapshot) is recorded for a decision.
