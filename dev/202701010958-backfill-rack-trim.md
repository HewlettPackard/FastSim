# Backfill counts a split node for its rack while a later block holds it (B5, #34)

- **Date:** 2027-01-01 09:58
- **Status:** Done (branch `fix/backfill-rack-trim-34`).
- **Scope:** Issue #34, finding B5 of the audit
  (`dev/202612101234-codebase-audit.md`, Phase 3a.2). Tier 2, a bug. Part
  of #34, after B1 (`dev/202612311619-backfill-now.md`, #75); B6, B3 and
  B8 follow in their own PRs. Plan agreed in chat on 2027-01-01. No design
  comment: the fix makes the sim do what it meant to do, which is what
  SLURM does, and changes no schema or configuration.

## Summary

A job that waits for nodes on one rack (`max_switch_wait`, for jobs up to
`max_switch_nodes`) is fitted in backfill by walking the map's free blocks
in start order. Each block's usable nodes go into `selected_intervals` and,
by rack, into `valid_nodes_by_rack`. When a rack has enough nodes, blocks
that end before the job would are dropped, and their nodes were
subtracted from the racks.

A plan made earlier in the cycle splits a node's free time in two: free
until the plan starts, and free again after it ends. Such a node can be in
an early block that gets dropped and in a later block that is still
selected. The subtraction removed it from its rack anyway. The job then
looked short of same-rack nodes, went unplanned for the cycle, and a
lower-priority job could start on a node it should have been planned on.

The racks are now rebuilt from the blocks that remain after the drop.

Without the rack wait the count was already right: `num_free_nodes` is
reduced per dropped block, and no node can be in two of the remaining
blocks, because each remaining block covers the job's whole time (it
starts no later than the job's start and ends no earlier than its end), and
a node's free blocks don't overlap.

B5 never happens on the two baselines (below), so their runs are
IDENTICAL; the fix matters for workloads with more multi-node plans.

## SLURM

SLURM 24.05.3 (tag `slurm-24-05-3-1`):

- **One set of nodes per job and start time.** Backfill intersects the
  node-space records overlapping the job's window `[start_res, end_time]`
  into one `avail_bitmap` (`src/plugins/sched/backfill/backfill.c:2464-2509`)
  and hands it to the select plugin (`_try_sched`). A node is in the set or
  not; how many records it came from doesn't matter.
- **The switch test runs over that set.** With `topology/tree` the select
  plugin counts the leaf switches of the nodes it picks from the set
  (`src/plugins/topology/tree/eval_nodes_tree.c:701-728`); if that is more
  than `--switches` and the wait isn't over, `best_switch` is false and the
  test fails with "waiting for switches"
  (`src/plugins/select/cons_tres/job_test.c:1298-1330`).

So the sim's per-rack sets should be the nodes free through the job's whole
block, grouped by rack. The rack itself is still the sim's rule (a node
name's first 5 characters, `partition.node_rack`), which #37 makes
configurable; the fix doesn't touch it. How the sim's same-rack wait
compares with `--switches` is MS1 (audit Phase 4.5), not this change.

## Size on the baselines

A probe (`probe_b5.py`, scratchpad; it patches `_get_backfill_jobs` by
source replacement and only observes) records, for every job tested in
backfill, whether it waits for a rack, and at every point where rack mode
drops blocks, the racks as master leaves them against the racks rebuilt
from the remaining blocks. Both probe runs were IDENTICAL to the 634b6e6
baselines.

| 634b6e6 baselines | No plug-in | Power plug-in |
|---|---|---|
| Backfill cycles | 27,179 | 27,759 |
| Job tests waiting for a rack / of them multi-node / not waiting | 498,537 / 12,316 / 47,073 | 469,550 / 4,680 / 32,312 |
| Drops where a rack came out short | 0 | 0 |
| Jobs that fitted but went unplanned; other rack or nodes chosen | 0; 0 | 0; 0 |

Rack mode is the common case here: the configs' `max_switch_wait` is two
days, so most jobs are still within it. But no rack-mode test ever had a
node in two selected blocks when it came to drop blocks (checked just
before the drop on the fix's runs, which are the same runs; see below), so
the undercount never arose.

## The fix

`_get_backfill_jobs`, after the loop that drops blocks ending before the
job would: when the job waits for a rack, `valid_nodes_by_rack` is rebuilt
from the remaining `selected_intervals`. The old per-rack subtraction is
gone. Nothing else changes: blocks are still added to the racks as the walk
reaches them, and the node choice (largest rack, then rack ID) is as
before.

## Verification

**Test:** new `tests/test_backfill_rack.py`, one scenario run with the rack
wait off and on. Five nodes on one rack; partition `q` holds two of them.
P (in `q`) is planned on n3-n4 from 00:29:59, which splits n4's free time.
X (all five nodes) walks n4's early block, n5, n3-n4 after P and n1-n2
after R, and drops n4's early block. Y (1 node, 2 hours) can start now only
on n5.
- Rack wait off: X starts when R ends (00:59:59), Y after X, on master
  and on the fix.
- Rack wait on: on master n4 was dropped from the rack, X went unplanned,
  Y started on n5 at 00:00:34 and X waited until 02:00:34. On the fix it
  matches the rack-wait-off run.

pytest: 320 passed + 1 xfail (#49).

**Full runs** (`configs/kestrel_baseline_conf.yaml` and
`configs/kestrel_power_baseline_conf.yaml`): `compare_results.py` against
`results/baseline_634b6e6.pkl` and `results/baseline_power_634b6e6.pkl`:
IDENTICAL on both.

**Delta** (`scripts/delta_report.py`, 2024-09-01 to 2024-09-04): 0 rows
added or removed, 0 starts moved, every wait figure unchanged, 1 of 953
multi-node jobs across racks before and after (power config; the same
unchanged on the other).

**Probe on the fix**, with one more count: at each drop point, before
the drop, whether any node is in two selected blocks. 498,437 / 467,981
drop points; a node in two selected blocks at none of them; 0 short racks,
0 missed fits. Both probe runs IDENTICAL to the candidate runs. So on
these workloads a split node never reaches the same rack-mode walk twice
(only multi-node jobs can walk past a block for more nodes, and they are
2.5% / 1.0% of the rack-mode tests).

**Invariant harness** (`scripts/run_with_invariants.py`, both configs):
every step checked (173,602 / 167,725); only the known R2 failure (#41,
a reservation job on a node outside its partition); both harness runs
IDENTICAL to the candidate runs.

**Baselines:** unchanged. The 634b6e6 baselines stay master's baselines
after this merges.

## Next

- B6 (a start-now job that loses a node during the yield still blocks its
  window), in its own PR with its delta. Then B3 (divergence) and B8
  (speed-up, last).
