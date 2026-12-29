# Hygiene and docs drift (#23)

- **Date:** 2026-12-28 23:15
- **Status:** Done (tier 1). Every change but Q16 leaves both Kestrel
  baselines byte-identical; Q16 changes two output columns, not the
  schedule (see Verification).
- **Scope:** Issue #23: L5, RS3, I2, I3, Q11 (rest), F6, PT3, DR7, IS1,
  the main-loop `min()` fold, `_print_stats`, CF4 and Q16 (from #18's note,
  `dev/202612141250-job-queue-holds-and-dependencies.md`). Also the
  one-line fix to #22's note. Findings are in
  `dev/202612101234-codebase-audit.md`.

## Summary

| Finding | Before | Now |
|---|---|---|
| L5 | `run_sim(max_steps=N)` stopped after N + 1 steps (`step_cnt > max_steps`, with `step_cnt` counted after each step). | `>=`: exactly N steps. |
| RS3 | `_check_reservations` emptied `bf_queue` twice, once with `clear()` and once with `= []`, under the same test. | Once (`= []`). Nothing else holds the list, so the two were the same. |
| I2 | The `power_usage` and `predicted_power_usage` docstrings said they were only for terminal output. | They say what the value is (MW, from the running jobs) and that it is written to the power log every step. |
| I4 (new) | `predicted_power_usage` is 0 at every step without predictions, and NaN for the rest of the run once a job without one starts. | Not fixed here: #60 moves predictions into the power plug-in, which removes this code. |
| I3 | `_sched_reservations` looked up `resv_end_times[name]`; it holds only because `Queue._clean_reservations` clears names with no record. | The invariant is stated, and a missing name raises a `KeyError` that says what is wrong. Which nodes are used is unchanged (that is R2). |
| Q11 | The missing-reservation message was a list whose first `{}` was never filled, so it printed the set of names and the count unformatted. Duplicate Job IDs were resolved silently, with a TODO. "evaulation" in a log line. | The message gives both counts. Duplicate Job IDs are explained (below) and counted in a warning. Typo fixed. |
| F6 | `FairTree.decay_constant_this_traversal` was set and never read; `update_shares` was never called (and wouldn't have set `new_child_usage`, leaving LevelFS stale); `approx_excess_assocs` was documented as trimming associations. | The first two are removed. `approx_excess_assocs` is documented as having no effect and kept for #43 (decided in chat). |
| PT3 | `Node.bf_free_blocks_start` was never used; the `interval_times` comment described an abandoned design and carried a TODO. | The field is removed; the comment says what `[0]` and `[1]` hold. |
| DR7 | `A+B` became the number A + B with no explanation or check. | Kept, with the SLURM reason (below) and a warning if a sum equals another job's ID. |
| IS1 | The inspector's `step` command could never run. | Already removed in #16 (design for rebuilding it in #16's note); nothing to do. |
| Loop `min()` | `small_sched_waiting_time` was applied after the main `min()`, with a TODO. | It is one more term of the `min()` when it is set. |
| `_print_stats` | Printed at most once per hour *of day*, so a step 24 hours (or any whole number of days) later stayed quiet. | Compares the whole sim-time hour. Console output only. |
| CF4 | README and `default_conf.yaml` had drifted (below). | Both match the code. |
| Q16 | `_clean_dependencies` never removed a dependency whose job IDs were all outside the trace. | It does, and sets `ignore_in_eval` when the job's reason is `Dependency`. Output change: see Verification. |

New findings: DR15 (`RESIZING` records are read as separate jobs), added to
#29, and I4 (predicted power in the power log), raised in review and moved
to #60. Both below.

## Q11: duplicate Job IDs

`Queue.__init__` builds `jid_to_job`, used only to resolve dependencies;
every job is still simulated. When two jobs share an ID, the one
submitted first wins, ties broken by name and partition. The TODO asked
whether this should be an error.

In the whole Kestrel trace, 6 Job IDs are shared, by 308 top-level rows:

- 3 are heterogeneous jobs that were resized. sacct writes one record per
  resize, state `RESIZING`, with the job's ID (DR15 below).
- 3 are fragments of records split over lines (DR13, #29), whose `JobID`
  field holds a `State` value.

SLURM also reuses IDs after `MaxJobId`; a dependency then means the job
holding the ID at the time, which the sim does not model. None of these is
an error in the input, so the rule is kept, explained in a comment, and the
count is logged as a warning.

## DR7: heterogeneous job IDs

sacct shows a component as `het_job_id+het_job_offset`
(`src/common/slurmdb_defs.c:4736`, `"%u+%u"`), but each component is a job
with its own job ID (`src/slurmctld/job_mgr.c:2493` collects them).
`_slurm_rpc_submit_batch_het_job` (`src/slurmctld/proc_req.c:3829-3886`,
tag `slurm-24-05-3-1`) creates the components in one loop while holding the
job write lock, so each `job_allocate` takes the next job ID, and component
`A+k` is job A + k. The sum is therefore the component's real ID unless an
ID was skipped (already in use, or a `MaxJobId` wrap).

Across all 1,804 heterogeneous rows of the Kestrel trace, no sum equals the
ID of a non-heterogeneous job. The code keeps the sum and warns if one does.

## I4 (new): predicted power in the power log, moved to #60

Raised in review (2026-12-29): shouldn't predicted power be tracked only
when predictions are supplied? It isn't, and the partial case is broken:

- **No predictions:** the reader sets every job's `predicted_power` to
  `None`, `predicted_power * nodes` raises `TypeError`, the controller
  catches it, and the total stays 0. The power log's `predicted_power_usage`
  is 0 at every step, which reads as a predicted zero.
- **Some jobs without a prediction:** the reader left-merges the
  predictions, so such a job gets NaN. NaN doesn't raise `TypeError`, so when
  the first one starts the total becomes NaN for the rest of the run. A
  two-job run with one prediction logged 0.0, 0.001, then NaN.

Both Kestrel configs supply a prediction for every job, so the baselines
are unaffected, and nothing in the repo reads the column.

A fix was written (track the total only when predictions are given; skip
jobs without one), and then taken out again. The review asked the larger
question: everything else in the core emulates SLURM, and in SLURM a
site-factor plug-in reads whatever outside data it needs, while `slurmctld`
knows nothing of predictions. FastSim's core merges the prediction files
into the trace, carries them on `Job`, sums predicted power for the power
log and writes them to the results. Decided (2026-12-29): the prediction
files become the plug-in's parameters, the core drops them, and predicted
power over time is computed in post-processing from the results and the
prediction file. That removes the code I4 is in, so I4 is fixed there:
issue #60 (tier 1, output-schema change).

## DR15 (new): `RESIZING` records

The reader doesn't recognise `RESIZING` records, so each becomes a separate
job and the work before each resize is simulated again. Kestrel has 79,
all heterogeneous jobs, the latest submitted 2024-06-13, so the baseline
window is unaffected. Added to #29 (agreed in chat), next to DR13: both
change which trace records become jobs.

## Q16

As described in #18's note: `_clean_dependencies` drops job IDs that
aren't in the trace and was meant to then drop a dependency with none
left. Its test matched only a dependency with no conditions, which parsing
never produces. It now matches a non-singleton dependency whose conditions
are all empty. Such a job gets `dependency = None`, and `ignore_in_eval =
True` if its reason is `Dependency`, the rule already used when the submit
line has no dependency. SLURM lifts a dependency on jobs it has no record
of, so the job is released at once either way; the schedule is unchanged.

A singleton keeps its dependency (it still waits on the user's other jobs
of the same name). In an OR list with every part missing, all conditions
are empty, so it is removed too; Q15 had already marked it as met.

## CF4: docs drift

Already fixed by earlier PRs: the power section and `Pmin`/`Pmax` (#20), the
HPE options (#21), the hard-coded event dates in `slurm_dump_anon.sh`
(#22), and the "ARCHER2 defaults" comment (gone).

Fixed here:

- README "Down nodes": "Drain events are simulated in a conventional way"
  is wrong. A drain is treated as a down event (FD1, #42).
- README and `default_conf.yaml`: `approx_excess_assocs` has no effect.
- README Limitations: R8 (jobs chosen by their real start, #29), DR1 (jobs
  cancelled while pending are dropped, #39) and FD1; heterogeneous jobs are
  simulated component by component.
- Keys in `config.defaults` that neither file listed: the `PriorityWeight*`
  weights, `PriorityCalcPeriod`, `PriorityDecayHalfLife`, `PriorityMaxAge`,
  `OverTimeLimit`, `KillWait`, `defer`, `bf_continue`, `JobRequeue` and
  `bd_threshold`. They are now documented, with SLURM's defaults. Checked in
  the code: `defer`, `bf_continue` and `JobRequeue` are read but not used
  (the main loop assumes `defer` and `bf_continue`, and no job is requeued);
  `OverTimeLimit + KillWait` pads backfill plans; `bd_threshold` is used
  only in the end-of-run bounded slowdown.
- `supplementary_resv` was documented nowhere; README and
  `default_conf.yaml` now describe it, noting it has no effect under
  pandas 3 until #49 (R6b). `default_conf.yaml` also lists the power
  plug-in's `predicted_power` and `predicted_runtime` inputs and
  `dump_time` in the README's optional inputs.

Not changed: `default_conf.yaml` sets `sched_min_interval: 2000000` while
SLURM's default (and the built-in one since #15, CF2) is 2 µs. It is a value
in an example config, not a wrong statement, so it is left.

## Also in this PR

#22's note said its Kestrel anonymisation used "the 33 local config
entries" as `--impromptu`. The local config's list is `"*repair*"` and 33
names; the verification row now says so.

## Tests

`tests/test_hygiene.py` (new, 7 tests) and two in `tests/test_job_queue.py`:

| Test | Checks | On master |
|---|---|---|
| `test_max_steps_runs_exactly_that_many_steps` | L5 | fails (4 steps) |
| `test_a_queued_reservation_without_a_record_is_an_error` | I3 | fails (bare `KeyError`) |
| `test_status_prints_again_after_a_jump_of_a_whole_day` | `_print_stats` | fails |
| `test_missing_reservation_records_are_counted_in_the_log` | Q11 message | fails |
| `test_job_ids_shared_by_several_jobs_are_reported` | Q11 warning | fails |
| `test_het_job_components_take_consecutive_job_ids` | DR7, no false warning | passes (unchanged behaviour) |
| `test_a_het_component_id_that_matches_another_job_is_reported` | DR7 warning | fails |
| `test_a_dependency_with_no_job_left_in_the_trace_is_removed` (3 cases: AND, two conditions, OR) | Q16 | fails |
| `test_a_dependency_with_a_job_left_or_a_singleton_is_kept` | Q16 limits | passes |

`python -m pytest`: 203 passed, 1 expected failure (#49).

## Verification

Runs use the local, unchanged configs `configs/kestrel_baseline_conf.yaml`
and `configs/kestrel_power_baseline_conf.yaml` (Kestrel 2024-09-01 to 09-04),
compared with `scripts/compare_results.py` and, for Q16, cell by cell.

| Check | Result |
|---|---|
| No plug-in, all commits before Q16 (2d6c8f1) | byte-identical to `results/baseline_d37ab71.pkl`: 39,620 rows × 37 columns |
| Power plug-in, all commits before Q16 | byte-identical to `results/baseline_power_815b9da.pkl`: 39,724 rows × 38 columns |
| No plug-in, with Q16 (4f49768) | same rows, columns and schedule; 2 rows differ, in `dependency` (text → `None`) and `ignore_in_eval` (False → True) only. The log says "Removed 2 dependencies" (was 0) |
| Power plug-in, with Q16 | the same 2 jobs, the same two columns, nothing else |
| New log lines on Kestrel | 4 heterogeneous IDs converted, no collision warning, no shared Job IDs, 0 missing reservation records |
| End-of-run summary | `nan` before and after Q16: it keeps no job in a window of 4 days or less (M1, known) |
| `python -m pytest` | 203 passed, 1 expected failure (#49) |
| Data policy | branch diff, dev notes and page grepped for site names and paths: clean |

After merge, master's baselines are the Q16 runs, saved as
`results/baseline_<merge sha>.pkl` and `results/baseline_power_<merge sha>.pkl`.
