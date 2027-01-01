# With bf_continue, a node change doesn't end the backfill cycle (B3, #34)

- **Date:** 2027-01-01 13:27
- **Status:** Done (branch `fix/backfill-continue-34`).
- **Scope:** Issue #34, finding B3 of the audit
  (`dev/202612101234-codebase-audit.md`, Phase 3a.2 and the Phase 4.3
  table). Tier 2, a fidelity divergence. Part of #34, after B1
  (`dev/202612311619-backfill-now.md`, #75), B5
  (`dev/202701010958-backfill-rack-trim.md`, #76) and B6
  (`dev/202701011048-backfill-busy-nodes.md`, #77); B8 follows. Options
  measured and the choice agreed in chat on 2027-01-01; design comment on
  #34.

## Summary

A node going down or coming up while a backfill cycle was active emptied
`bf_queue`, so the cycle ended at its next lock hold. The code comment said
this happens "even with bf_continue". It doesn't: with `bf_continue`, which
the site sets, SLURM's backfill goes on after node changes. Only
reservation, partition and config changes end it.

Now the sim reads `bf_continue` (already parsed from SchedulerParameters,
unused until now):
- with it, a node change no longer ends the cycle. A node that went down is
  left out of every later test in the cycle, as SLURM does, and a node that
  came up joins at the next cycle (the map is the cycle-start snapshot, as in
  SLURM);
- without it, a node change still ends the cycle, as before.

Reservation changes still end the cycle.

## SLURM

SLURM 24.05.3 (tag `slurm-24-05-3-1`):

- **When a cycle ends on a state change.** After each lock yield,
  `_yield_locks` (`src/plugins/sched/backfill/backfill.c:1149-1191`)
  compares the update times saved before the yield. It returns 1, and the
  cycle ends ("system state changed, breaking out", `:1974-1980`,
  `:2336-2342`), if:
  - partitions, config or reservations changed (`last_part_update`,
    `slurm_conf.last_update`, `last_resv_update`), with or without
    `bf_continue`;
  - jobs or nodes changed (`last_job_update`, `last_node_update`), only
    without `bf_continue`.
- **A node that goes DOWN during the cycle.** Every job test masks the
  nodes it may use with the current up nodes:
  `bit_and(avail_bitmap, up_node_bitmap)` (`backfill.c:2461`). DOWN clears
  the node's bit (`_make_node_down` → `_make_node_unavail`,
  `src/slurmctld/node_mgr.c:4600-4611`). So the node is left out of every
  later test, though it is still in the cycle's map. (DRAIN clears only
  `avail_node_bitmap`, so a node drained during a cycle can still be
  planned on, and a start on it fails; that matters once #42 models DRAIN
  separately. Today every node event is DOWN in the sim.)
- **A node that comes up during the cycle.** The cycle's map starts as a
  copy of `avail_node_bitmap` at the cycle's start
  (`node_space[0].avail_bitmap`, `backfill.c:1849`), so the node isn't in it
  and joins at the next cycle.
- **Reservations.** `last_resv_update` is updated when a reservation is
  created (`create_resv`), updated, deleted, or purged after its end
  (`job_resv_check`, `src/slurmctld/reservation.c:7350`, `:7377`, run every
  `PERIODIC_TIMEOUT` from `controller.c:2190-2196`). A reservation
  **starting** only sets node state flags (`set_node_maint_mode`, which
  updates `last_node_update`), so with `bf_continue` it doesn't end the
  cycle. This answers the audit's open question in the Phase 4.3 row.
- **The next cycle** starts `bf_interval` after the previous one ends
  (`backfill.c:1097-1113`, `last_backfill_time` is set after
  `_attempt_backfill`). The sim does the same.

## Size on the baselines

An observe-only probe (`probe_b3.py`, scratchpad) wraps `_check_down_nodes`
and `_check_reservations`. For every cycle it records how it ended, and for
every cycle cut short the cause, the lock holds left, the jobs left in
`bf_queue` and how many of them the remaining holds would have tested (the
smaller of the pending jobs left and holds left × tries per hold, an
estimate). Both probe runs were IDENTICAL to the ed30138 baselines.

| ed30138 baselines | No plug-in | Power plug-in |
|---|---|---|
| Cycles with a non-empty queue | 1,762 | 2,338 |
| Ended at `bf_max_time` / queue done | 220 / 1,302 | 193 / 2,014 |
| **Cut short by a node change** | **240** (14%) | **131** (6%) |
| Cause: node down / node up / both | 175 / 61 / 4 | 93 / 34 / 4 |
| Cut short by a reservation change | 0 | 0 |
| Share of the cycle used before the cut: median / p90 | 5% / 57% | 5% / 55% |
| Cut within the first 60 s | 146 | 77 |
| Jobs left in the queue at the cut: median | 1,915 | 1,218 |
| Jobs the remaining holds would have tested: median / total | 1,196 / 238,045 | 970 / 127,412 |
| Cuts by day (days 1 / 2 / 3) | 4 / 6 / 230 | 4 / 6 / 121 |

- A cycle has 280 lock holds (`bf_max_time` 11 min 40 s, holds 2.5 s
  apart) and tests 6 jobs per hold. A cycle that runs to `bf_max_time`
  tests a median of 1,680 jobs; a cut cycle had tested a median of 81.
- Nearly all cuts are on day 3, when most of the window's node events fall.
- Reservation changes cut no cycle on these baselines (reservations wait on
  R1, #40).

## The fix

`scheduler/controller.py`:
- **`_check_down_nodes`:** empties `bf_queue` on a node change only when
  `bf_continue` is off (`self.config.bf_continue`).
- **`_get_backfill_jobs`:** when it collects a block's valid nodes for a job
  (both the rack and non-rack branches), it leaves out nodes that are down
  now (`node.down`), the analogue of masking with `up_node_bitmap`. Without
  this a job could start on a node that went down during the cycle: the
  node is free in the map and has no running job, so the start-now check
  doesn't see it as busy.
- Comments at the reservation check and in `run_sim` updated.
- **Unchanged:** reservation changes end the cycle. The node-swap model
  (ND1) moves a running job to a free node when its node goes down; the
  replacement is then busy, and B6's start-now check already handles a busy
  node. Resubmitted splinter jobs created during a cycle are not in its
  queue, as new jobs aren't in SLURM's cycle job list.
  `bf_nodes_free_now_max_reqtimes` and `bf_max_reqtime` still count down
  nodes; they stay an upper bound, so the `bf_done` early exit is still
  safe.

## Divergences that remain

- **Without `bf_continue`** SLURM also ends the cycle on any job change
  (`last_job_update` is updated on nearly every submit, start and end).
  The sim ends it only on node changes. The site sets `bf_continue`; tests
  and configs without it keep the old behaviour.
- **A reservation starting** ends the cycle in the sim, but in SLURM it is
  only a node state change (above). Changing that also needs the cycle's map
  to leave out a node that moved into a reservation during the cycle. It has
  no effect on these baselines and is left for the reservation baseline
  (#40, #41).
- B10 (plans read only the cycle-start snapshot) is unchanged.

## Verification

**Tests:** new `tests/test_backfill_continue.py`, 3 tests. Lock holds 60 s
apart, one job tested per hold; R holds n1, H (all nodes, longer than the
window) stops the main pass; A starts at the second hold, B is tested at
the third, 00:02:29, when a node event fires.
- **A node going down doesn't end the cycle** (n4 down): B starts at
  00:02:29. On master the queue was emptied and B waited for the next
  cycle, 00:05:59. Fails on master.
- **A node that went down isn't used later in the cycle** (n3 down, free in
  the map and before n4 in node order): B starts on n4. Fails on master; a
  mutation that drops the down filter also fails it.
- **Without `bf_continue` a node change still ends the cycle:** B starts at
  00:05:59, as on master.

pytest: 325 passed + 1 xfail (#49).

**Probe on the fix** (`probe_b3_fix.py`, scratchpad): 95 / 46 cycles
(no plug-in / power) went on past a node change (687 / 421 steps with a
change during a cycle). After the change they tested 74,160 / 37,688 jobs
and started 8,464 / 1,812. No backfill start was on a down node. Both probe
runs IDENTICAL to the candidate runs.

**Delta** (`scripts/delta_report.py`, 2024-09-01 to 2024-09-04, against
the ed30138 baselines):

| | No plug-in | Power plug-in |
|---|---|---|
| Starts moved | 36,361 of 39,583 (12,381 earlier) | 35,024 of 39,583 (11,193 earlier) |
| Size of the moves: median / p95 / max | 12m40s / 1h14m / 23h14m | 2m22s / 46m10s / 15h15m |
| Mean wait, original rows (h) | 5.123 → 5.335 | 4.630 → 4.730 |
| Median wait (h) | 0.686 → 1.025 | 0.388 → 0.433 |
| p95 wait (h) | 36.108 → 34.484 | 34.538 → 34.487 |
| `resub_*` rows | 53 → 83 | 60 → 74 |
| Window: not started | 16 → 16 | 44 → 44 |
| Window: mean wait (h) | 1.246 → 1.545 | 0.821 → 0.945 |
| Window: median wait (h) | 0.564 → 0.832 | 0.278 → 0.328 |
| Window: mean bsld (started) | 1.566 → 1.819 | 1.285 → 1.381 |
| Queued at start: mean wait (h) | 28.762 → 28.560 | 27.646 → 27.648 |
| Multi-rack placements | 1 → 1 | 1 → 1 |

- **Where it moves.** The first moved start is on day 1 at 09:17:46 on both
  configs. Mean wait by submit day: days 1 and 2 barely move (24.04 →
  23.85 and 2.04 → 2.04 h without the plug-in), day 3 rises 1.042 → 1.440 h
  (power 0.477 → 0.647 h). Busy node-hours on day 3 fall 49,920 → 49,146
  (−1.6%) / 48,620 → 48,389 (−0.5%); days 1 and 2 change by under 0.7%.
- **Why waits rise: B10.** The sim's backfill map is the cycle-start
  snapshot, so a node freed during a cycle is invisible to backfill until
  the next cycle (B10 in the audit note). On master the day-3 node events
  ended cycles within seconds, so the map was rebuilt often; that hid much
  of B10. Now cycles run their full `bf_max_time` on a stale map. A probe
  (`probe_b3_stale.py`) counted, at every lock hold, the nodes idle right
  now (no job, not down, not reserved) that the general map doesn't show
  free by "now". Its master runs were IDENTICAL to the baselines and its fix
  runs to the candidates.

  | Day 3 | Master | Fix |
  |---|---|---|
  | No plug-in: cycles / lock holds | 770 / 25,320 | 463 / 28,996 |
  | No plug-in: idle nodes per hold / not shown free | 172 / 74 (43%) | 213 / 110 (52%) |
  | Power: cycles / lock holds | 1,337 / 18,514 | 1,127 / 21,027 |
  | Power: idle nodes per hold / not shown free | 163 / 58 (35%) | 178 / 77 (43%) |

  SLURM's will-run test sees current usage at every test, so it doesn't pay
  this cost. B3 is right on its own; the rise comes from B10, which is
  large on master too (35–43% of day-3 idle nodes hidden from backfill).
  Agreed in chat (2027-01-01): land B3, then B10 next, before B8. After both
  the end state is the same whatever the order.
- **`resub_*` rows** (53 → 83 / 60 → 74) are node-down moments where no free
  node could take the job; as after B1 and B6, this count follows small
  changes in which nodes are busy on day 3.

**Invariant harness** (`scripts/run_with_invariants.py`, both configs):
every step checked (176,889 / 170,251); only the known R2 failure (#41, a
reservation job on a node outside its partition); both harness runs
IDENTICAL to the candidate runs.

**New baselines:** `results/baseline_<merge sha>.pkl` and
`results/baseline_power_<merge sha>.pkl`, from the branch's runs.

## Next

- B10 next (agreed 2027-01-01): backfill tests see current node usage,
  as SLURM's will-run does. Then B8 (byte-identical speed-up, last in #34).
  Reservation starts not ending the cycle wait for the reservation
  baseline (#40, #41).
