# Latent crashes and input errors in reservation handling (#19)

- **Date:** 2026-12-28 13:26
- **Status:** Done (tier 1). All three fixes are in code the baseline never
  reaches. The baseline run is identical (see Verification).
- **Scope:** Issue #19: audit findings C2, B4 and DR6
  (`dev/202612101234-codebase-audit.md`). They must be fixed before #40
  (R1) makes the reservation code reachable.

## Summary

| ID | Problem | Fix |
|---|---|---|
| C2 | A node that starts a reservation while still holding one was appended to `reserved_nodes` a second time. The list was ordered by a key that `set_reserved` then changed in place, so the order broke: due reservations were released late, and the full run with R1 fixed crashed. | `reserved_nodes` is a heap of `(end, nid, seq, node)` with lazy deletion. An entry counts only if it still matches the node's `unreserved_time`. Overlaps are handled explicitly in `_handle_overlap`. |
| B4 | In `_prep_bf_q`, a reservation with no free blocks raised `KeyError`, which was caught and only logged. `bf_done` then kept the previous cycle's values, or was unset on the first cycle. | Such a reservation counts as done: no job in it can be backfilled. |
| DR6 | The supplementary-reservation merge ran on the raw `JobID` column, a mix of int and str from `read_csv`, and ignored `array_pos`. An all-numeric trace made the merge raise. | `read_supplementary_reservations` builds a `{JobID: reservation}` lookup keyed the way sacct prints JobIDs (`<job_id>` or `<job_id>_<array_pos>`). Jobs are looked up by their JobID as text. |

## C2: how overlaps reach `_handle_overlap`

`split_and_mask_events` (`aux_funcs.py`) already removes overlaps from each
node's schedule when it is built: the most recently started reservation
wins, and the older one is split around it. So how can a node start a
reservation while it still holds another?

The sim checks reservations only at its own steps. Reservation boundaries
are not step times. When two segments on one node fall due in the same
step, both are started in that step's `_process_due_reservations`. The
unreservation pass for that step has already run, so the second starts
while the node still holds the first, even though the first has already
ended. For example, on n1, `ra` runs 01:00:10 to 01:00:20 and `rb` runs
01:00:20 to 02:00:00. Both are due at the 01:00:30 step.

Old handling: `_handle_overlap` returned True whenever the new
reservation ended at or after the current one, and the caller appended
the node to `reserved_nodes` again. The list was sorted (descending) by
`(unreserved_time, nid)`, and `set_reserved` then changed the first
entry's `unreserved_time` in place. That broke the list order:

- `_process_unreservations` looks only at the end of the list and stops
  at the first entry not yet due. An entry whose key had moved later
  blocked every due entry behind it. In the first test below, n2's
  reservation (ending 01:30) was released only when n1's `rb` ended
  (02:00).
- After one copy of a node was unreserved (`unreserved_time = None`), the
  other copy stayed in the list. The "open-ended marker" branch dropped
  it only when it reached the end of the list. Before then, a new
  reservation on that node compared against `None` in `_handle_overlap`.
  That was the `TypeError` in the audit's run (a): R1 fixed, every
  overlapping reservation kept, 120,388 steps.
- `_sorted_append` bisected over keys that were no longer sorted.

In small synthetic cases the two copies of a node have equal keys and
stay next to each other, so the stale one is dropped before anything
compares against it. The tests here therefore show the late release (a
wrong result), not the crash. The crash needs the larger mix of the full
run. The fix removes the cause of both.

New handling:

- **Heap with lazy deletion.** `reserved_nodes` is a heap of
  `(unreserved_time, nid, seq, node)`, and `_push_reserved` adds an entry
  each time a node is reserved. Popping skips stale entries, those whose
  time no longer equals `node.unreserved_time` (the reservation was
  replaced, split or already ended). Keys are never changed in place.
  The pop order, earliest end and then lowest nid, is the old list's
  order. `seq` breaks ties so `Node` objects are never compared.
- **Two copies with equal times.** This happens when a replaced
  reservation and its replacement end at the same moment, or a nested
  reservation resumes. The first copy popped unreserves the node; the
  second then no longer matches (`None`) and is skipped.
- **Overlap rules** in `_handle_overlap`:
  - if the new reservation ends before the current one (nested), the
    rest of the current one is put back on the node's schedule, as
    before;
  - otherwise the current reservation is replaced.
  - The test for "still reserved" is now `node.unreserved_time is not None`
    rather than a linear `node in reserved_nodes`. The two are
    equivalent: a node is in the list exactly while it is reserved.
- `_sorted_append` and the `bisect` import are gone.

The nested branch can't be reached from the dumps, because
`split_and_mask_events` has already split nested reservations, so each
segment ends exactly when the next one starts. It is kept for schedules
added at run time (the HPE sliding reservations, which #21 removes).

Not changed here: a segment that starts and ends between two steps is
still reserved at the next step and released at the step after. Skipping
such segments would be more accurate, but it means a schedule change
once reservations are reachable, so it belongs with #40.

## B4

`bf_max_reqtime` holds one entry per reservation that has free blocks.
`bf_job_ordered_reqtimes` holds one entry per reservation queue. A
reservation queue whose reservation has no free blocks has jobs but no
`bf_max_reqtime` entry. This happens, for example, when the reservation's
nodes are outside the considered partitions, or before it starts. Building
`bf_done` then raised `KeyError`, which was caught and logged, so
`bf_done` kept the previous cycle's dict:
- the main queue's flag was stale;
- the reservation had no flag, so `_backfill` hit its own `KeyError`
  handler for each of its jobs.

On the very first cycle `bf_done` didn't exist yet, so `_backfill` would
fail with `AttributeError`. The first backfill cycle runs at the sim
start, so only a reservation job queued at the start can reach that.

Now a reservation without an entry is marked done. No job in it can be
backfilled anyway, because it has no free nodes. The check is explicit
(`resv in self.bf_max_reqtime`) rather than `.get(resv, 0)`: with
`.get`, a job with a zero time limit would compare `0 > 0`, count as not
done, and then fail on `bf_free_blocks[resv]`. The `KeyError` handler in
`_backfill` is left in place.

## DR6

At the point of the merge, `df_jobs.JobID` holds what `read_csv` read. On
the full Kestrel trace (aggregate counts):
- 3,579,941 str values;
- 622,592 int values, which `read_csv` produces chunk by chunk when a
  chunk happens to be all digits;
- 154 NaN (rows with no JobID).

The supplementary `job_id` was cast to str, so int-typed rows could never
match. In a trace whose JobID column is all numeric, the column is int64
and pandas refuses the merge ("int64 and str columns"). The file's
`array_pos` (empty for plain jobs; "0.0", "1.0", ... for array tasks, 959
rows) was ignored, so array tasks, which sacct prints as
`<job_id>_<task>`, never matched.

`read_supplementary_reservations(path)` reads the file as text and keys
each row `<job_id>` or `<job_id>_<int(float(array_pos))>`. If a JobID
repeats, the first row is kept, with a log line (none on Kestrel: 0
duplicate `(job_id, array_pos)`). The jobs are then looked up with
`df_jobs.JobID.map(...)` on `str(JobID)`, and unmatched jobs get `None`.
A `map` also keeps `df_jobs`'s index, where the merge reset it. Nothing
downstream uses the index.

On the full trace, the old merge matched 666,450 rows and the lookup
matches 667,321. The 871 extra rows are all array tasks. The int-typed
JobIDs happen not to be in the supplementary file, but they would now
match if they were. Unexpanded array rows (`123_[1-3]`, tasks that never
ran) are expanded later and still don't match. That is a #39 concern.

**Why the baseline can't change:** the fill that uses this column is
still broken under pandas 3 (R6b, #49). A missing `ReservationArg` is NaN,
which is truthy, so the supplementary value is never used. DR6 therefore
has no effect until #49 lands, and then the right jobs match. The fill
and #49's note are unchanged.

## Tests

`tests/test_reservations.py`. `write_inputs`/`run_sim` in
`tests/sim_inputs.py` take `dumps={config_key: contents}`, which this file
uses for reservation and supplementary dumps.

| Test | Finding | On master |
|---|---|---|
| `test_reservations_due_in_the_same_step_release_their_nodes_on_time` | C2 | fails: n2 is released at 02:00, not 01:30 |
| `test_nodes_come_free_after_a_chain_of_overlapping_reservations` | C2 guard | passes |
| `test_a_nested_reservation_returns_the_node_to_the_outer_one` | nested reservations (split when loaded) | passes |
| `test_bf_done_covers_a_reservation_with_no_free_blocks` (calls `_prep_bf_q` directly) | B4 | fails: `bf_done` stays `{"": True}` from the previous cycle |
| `test_supplementary_reservations_are_keyed_like_sacct_job_ids` | DR6 | n/a (new function) |
| `test_supplementary_reservations_with_numeric_job_ids` | DR6 | fails: the merge raises (int64 vs str) |

B4 was first tried end to end, but the reservation job ran on general
nodes (R2, #41) before it could wait in its queue. The direct test
checks the state that matters.

## Verification

1. **Baseline, byte-identical.** The branch was run on the baseline
   config (Kestrel, 2024-09-01 to 09-04, pandas 3) and compared with
   `results/baseline_d37ab71.pkl`. Result: `IDENTICAL`, 39,620 rows, all
   37 columns equal, and no leftover warning.
2. **Tests:** `python -m pytest` gives 124 passed and 1 expected failure
   (#49): 6 new tests.
3. **Data policy:** the branch diff and the review page were grepped for
   site names and node-name patterns. The DR6 numbers are aggregate
   counts.
