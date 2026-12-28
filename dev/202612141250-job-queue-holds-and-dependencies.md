# Job-queue holds, dependencies and limits (#18)

- **Date:** 2026-12-14 12:50
- **Status:** Done (tier 1). Every fix is latent in the baseline window; the
  baseline run is identical (see Verification).
- **Scope:** Issue #18: audit findings Q1, Q2, Q3, Q5 and Q9
  (`dev/202612101234-codebase-audit.md`), plus Q13 from #15
  (`dev/202612102258-input-config-fixes.md`). New findings Q14 and Q15 were
  fixed here because the Q9 and Q13 fixes need them. Q16 was moved to #23
  (agreed in review). Q17 came up in review and is recorded here, not fixed.

## Summary

| ID | Problem | Fix |
|---|---|---|
| Q1 | Jobs under a QOS submit hold were resubmitted newest-first. | Oldest first, as the comment always said. |
| Q2 | A dependency on a cancelled job, or on a job rejected at submit, was never satisfied. The run ended without noticing jobs left waiting, so they vanished from the results. | Dependencies follow SLURM (below). At the end of the run, a warning counts the jobs left waiting by queue and reason. No rows are added (that is #29). |
| Q3 | Job-count and submit limits stopped holding once a counter went below zero (`not remaining`). | `remaining <= 0`. |
| Q5 | Between submissions, `Queue.step` re-sorted the main queue only if its length changed, and never re-sorted reservation queues. A release and a cancellation in the same step left the released job unsorted at the end of the list, which is the top of the queue. | Each queue records whether a job was added during the step. A queue is sorted if a job was added or its length changed. |
| Q9 | `singleton` checked only running jobs and the main queue. | It now also checks reservation queues and jobs waiting on a dependency. A pending job blocks only singletons submitted after it, as in SLURM. |
| Q13 | Each condition of a dependency overwrote the one before, so only the last was kept. | All conditions are kept. `,` and `?` lists are parsed as SLURM parses them. |
| Q14 (new) | A dependency with no job condition (`--dependency=singleton`) crashed at load (`self.conditions[0]` on `None`). | Fixed by the Q13 restructure. |
| Q15 (new) | An OR dependency on a job missing from the trace ignored that job, so it waited for the other parts. | The missing job counts as satisfied, so the OR list is satisfied. |
| Q16 (new, not fixed) | `_clean_dependencies` never removes a dependency whose job IDs were all filtered out. | Moved to #23; fixing it changes two output columns. See "Q16" below. |
| Q17 (new, not fixed) | Jobs from the trace are dropped at submit when the association dump has a zero MaxJobs or MaxSubmit, though the trace shows they were accepted. | Recorded for a decision; see "Q17" below. |

## SLURM's dependency rules (checked against the source)

The issue asked to check the dependency rules against SLURM before
changing them. The source is SchedMD's `src/slurmctld/job_scheduler.c` at
tag `slurm-24-05-3-1`, the version the audit cites.

- **Release test:** `_test_job_dependency_common`.
  - `after` is cleared when the parent is not pending (`!is_pending`).
    Running, completed and cancelled parents all count.
  - `afterany` is cleared when the parent has completed in any way
    (`IS_JOB_COMPLETED`, which includes CANCELLED).
  - `afterok` needs a successful end and fails otherwise. `afternotok` is
    the reverse.
- **Missing parent:** `test_job_dependency` says "job is gone, dependency
  lifted". If SLURM has no record of the parent, the dependency is
  satisfied. At submit, `_parse_dependency_jobid_new` rejects
  `afterok`/`afternotok` on an unknown job but accepts `after`/`afterany`.
- **AND and OR:** `update_job_dependency` and `_test_dependency_state`
  decide how parts combine.
  - Each job ID is its own entry: `afterok:1:2` is two entries.
  - A single `?` anywhere sets the OR flag on the whole list. A list
    mixing `,` and `?` is an OR list.
  - An OR list is satisfied when any entry is fulfilled. An AND list needs
    every entry fulfilled and fails if any entry fails.
- **Singleton:** `_find_singleton_job` blocks a singleton if another job
  with the same user and name is running or suspended, or is pending with
  a **lower job ID**, which means it was submitted earlier.

What the simulator does now:

- `after` is satisfied by a RUNNING, COMPLETED or CANCELLED parent.
  `afterany` is satisfied by a COMPLETED or CANCELLED parent. A parent
  rejected at submit (new state `JobState.REJECTED`) satisfies both,
  because SLURM has no record of it.
- `afterok` and `afternotok` are still treated as `afterany` (Q10, a
  fidelity divergence, unchanged). The trace only tells us that dependent
  jobs ran. Under real `afterok` rules, the child of a cancelled parent
  would never run. Whether a never-run job runs in the sim is #39's
  question (decided: it queues until its cancel time and never starts), so
  this PR does not change it.
- Jobs missing from the trace were already dropped from AND lists, which
  satisfies them. They now also satisfy an OR list (Q15). Cancellation
  can't happen in the sim yet (#39), so the cancelled-parent rule is
  latent. It must be in place before #39 makes cancellation reachable,
  which is why the audit ordered Q2 before #39.
- Singleton (Q9): a job blocks a singleton if it has the same user and
  name and is either running, or pending and earlier in submit order.
  - "Pending" means the main queue, the reservation queues and jobs
    waiting on a dependency.
  - Jobs under a QOS submit hold are **not** pending. The sim models them
    as submissions SLURM refused, which the user retries later. SLURM has
    no record of them, so they can't block anything.
  - The earlier-submitted rule is needed as well as being faithful. Once
    jobs waiting on a dependency count, two pending singletons with the
    same name would otherwise block each other forever.
  - Submit order (`Job.submit_order`) stands in for SLURM's job ID: the
    submit time (the real one for jobs queued at sim start, from
    `submit_priority`), then the job ID.
  - A job released from a submit hold counts from its release, because
    its resubmission gets a new, higher job ID.
- OR with singleton: any satisfied part is enough, singleton included.
  Before, singleton was always ANDed. Neither form occurs in the baseline.

The code comments cite the functions above; the `Dependency` docstring
lists the rules.

## Design notes

**Representation (Q13).** `Dependency.conditions` was one
`(dep_type, {jobs})` tuple. It is now a list of such pairs, one per
condition, in the order submitted. The release test is per job:
- **AND:** satisfied jobs are removed from their sets, and the
  dependency is met when every set is empty. Removing all satisfied jobs
  each check, where the old loop stopped at the first unsatisfied one,
  gives the same release time, because a satisfied job stays satisfied.
- **OR:** any satisfied job is enough.

`conditions_met` now starts False and is computed on the first check.
Before, `_clean_dependencies` set it to False for every job anyway (see
Q16). `target_jobs()` gives the union, used to mark dependency targets.
`submitted_relevant`/`finished_relevant` were unused and are gone; that
part of Q11, along with its wrong comment about `after`, was in #23.

**Pending lists.** `can_release` used to receive the main queue. It now
receives `Queue.pending_lists()`: the main queue, the reservation queues
and `waiting_dependency`. Singleton is the only user.

**Rejected jobs (Q2).** A job dropped at submit for a zero association
quota is now given `JobState.REJECTED` and kept in `Queue.rejected`.
Whether such jobs should be dropped at all is Q17 (below). Either way, a
dependency on a job that never enters the sim can't be waited on, so
lifting it is right.
Before, it was only logged, as a line of enum names. The log line now
names the job. These jobs are still not in the results. Recording them is
#29, like other never-run jobs.

**End-of-run warning (Q2).** `run_sim` still stops when nothing is left
to submit, queued or running; changing that is out of scope (see below).
After the loop it calls `Controller._report_leftover_jobs`, which prints
and logs the following:

```
WARNING: <n> jobs never started and are not in the results:
WARNING:   <count>  <where>: <reason>
```

| Where | Reason |
|---|---|
| main queue | the job's last skip reason |
| reservation queue | the job's last skip reason |
| waiting on a dependency | `singleton: ...` or `dependency never satisfied` |
| QOS submit hold | the QOS name |
| rejected at submit | zero association quota |

The warning is not printed when the run stops at `--max-steps`, because
leftovers are expected then. In serve mode a stopped session raises out
of `run_sim`, so it doesn't print there either. The reasons can include
partition and reservation names, which only go to the local run log.

What can still be left waiting:
- jobs whose parent never starts (a cycle, or a parent stuck in a
  reservation queue);
- reservation jobs whose reservation starts after everything else has
  finished;
- singletons blocked by such jobs.

The reservation case is why #41 waits for #40 (audit, "Why #41 waits for
#40"). Running past that point would be a behaviour change and needs the
window rules from #29, so this PR only reports it.

**Sorting (Q5).** `Queue._enqueue` replaces the four copies of "append to
the reservation queue or the main queue". It records which queue received
the job, and `_sort_changed_queues` is shared by both paths of `step`.
The full path's order is unchanged: sort, then cancel. Within one step, a
queue only grows through `_enqueue` and only shrinks through
cancellation, so "added" adds nothing when there are no cancellations,
except for reservation queues on the early path, which were never sorted.

**Submit-hold release (Q1).** The list is walked from the front, and the
released indexes are popped in reverse. The old TODO about LIFO order is
replaced by the part that is still true. Held jobs are released QOS by
QOS, in name order, so one user's jobs held in two QOSes are not
resubmitted in their overall submit order.

## Q16: dependencies with no job left are never removed

`_clean_dependencies` filters out job IDs that are not in the trace. It
was meant to then remove dependencies with nothing left, marking them
`ignore_in_eval` when the job's reason is `Dependency`. Its test was
`len(job.dependency.conditions) == 0` on the old 2-tuple, which is always
False, so nothing was ever removed. The log line always says "Removed 0
dependencies". Such a dependency is kept with empty job sets and released
as soon as the job is submitted, so the schedule is the same either way.

In the baseline window, 606 jobs have a dependency. For 2 of them, every
job ID is outside the trace, and both have reason `Dependency`. Fixing the
test would set those 2 jobs' `dependency` column to `None` and their
`ignore_in_eval` to True. That changes the output columns, not the
schedule. The PR keeps the current behaviour, rewrites the test in the
new representation (`not conditions and not singleton`, still never
true), and explains this in a comment. The decision is on the review page.

## Q17: zero association limits drop jobs that ran

Raised in review (2026-12-28): are we rejecting jobs that SLURM did not
reject, and should they be resubmitted, as a user would?

The drop path in `Queue.step` predates the audit; its comment says it was
"relevant for LUMI". It drops a job when its user association has
`MaxJobs = 0` or `MaxSubmit = 0` in the association dump, and no QOS
limit of the same kind applies.

- **Yes, it drops real work.** The job is in the trace, so SLURM accepted
  it, and usually ran it. The dump is a snapshot taken later. A zero
  there means the limit was set after the job ran, for example when an
  allocation ran out. Dropping these jobs removes work the machine did,
  which breaks the same-work rule.
- **Resubmitting wouldn't help.** The sim's limits are constant, so a
  retry would be refused every time. Submit holds (MaxSubmit reached)
  already model resubmission, because there the quota frees up as jobs
  end. A zero quota never frees up.
- **SLURM only refuses the submission for one of the two.**
  `src/slurmctld/acct_policy.c` (24.05) handles them differently.
  `_acct_policy_validate` refuses the submission when
  `used_submit_jobs + 1 > max_submit_jobs` ("for validation we don't need
  to look at assoc_ptr->max_jobs"). `MaxJobs` is checked only when the job
  could start (`acct_policy_job_runnable_pre_select`), which holds it as
  pending with reason `AssocMaxJobsLimit`. So with `MaxJobs = 0`, SLURM
  would accept the job and hold it forever; it would not refuse it.
  Simply holding the job in the sim would keep the main queue non-empty
  and the run would never end, which may be why the drop path exists.
- **Not reachable on Kestrel.** Kestrel's association dump has no
  `MaxJobs` or `MaxSubmit` column, so no association limits are set and
  the drop never happens. The baseline run rejected nothing.

A likely fix, which needs its own issue and a measured run on a dump that
has these limits: treat a zero association limit from the dump as "no
limit" for jobs in the trace, since the trace shows they were accepted.
Log how many associations this applies to. Under that rule `Queue.rejected`
would stay empty for trace jobs, and the #18 handling remains as a
safeguard.

## Not changed

- Q10 (`afterok`/`afternotok` as `afterany`, `+time` ignored) is now
  listed in the README's limitations.
- Q7 (only the partition QOS's limits are enforced) is #46.
- The run's stopping rule is unchanged (see "End-of-run warning").
- OR (`?`) dependencies on a job array still raise
  `NotImplementedError`.

## Tests

The end-to-end runs are in `tests/test_holds_and_dependencies.py`, on
synthetic inputs. `run_sim` moved into `tests/sim_inputs.py`, which can
now write an assocs dump.

| Test | Finding |
|---|---|
| `test_submit_holds_are_released_oldest_first` (MaxSubmitPU=1, four jobs) | Q1 |
| `test_and_dependency_waits_for_every_condition` | Q13 |
| `test_or_dependency_needs_any_one_condition` | Q13 |
| `test_singleton_waits_for_an_earlier_same_name_job_held_on_a_dependency` | Q9, Q14 |
| `test_pending_singletons_with_the_same_name_run_in_submit_order` | Q9 deadlock guard |
| `test_a_job_rejected_at_submit_lifts_dependencies_on_it` (MaxJobs=0 association) | Q2 |
| `test_jobs_left_waiting_at_the_end_are_reported_not_recorded` (two jobs waiting on each other) | Q2 |

The unit tests are in `tests/test_job_queue.py`:

| Test | Finding |
|---|---|
| `test_dependency_keeps_every_condition` (parsing, mixed `,`/`?`) | Q13 |
| `test_or_dependency_on_a_job_missing_from_the_trace_is_satisfied` | Q15 |
| `test_dependency_release_follows_slurm` (10 cases of type × parent state) | Q2 |
| `test_a_negative_job_count_quota_still_holds` (6 QOS counters) | Q3 |
| `test_a_negative_association_quota_still_holds` (2 AssocLimit counters) | Q3 |
| `test_a_release_and_a_cancellation_in_one_step_still_sort_the_queue` | Q5 |
| `test_a_release_into_a_reservation_queue_sorts_it_between_submissions` | Q5 |

The existing array test was updated for the list representation, and its
comment about Q13 was dropped.

Against master's code, all 7 end-to-end tests fail.
- Q1: the start order is 1, 4, 3, 2.
- Q9 and Q14: the two singleton tests crash at load.
- Q2: in the rejected-at-submit test, job 2 vanishes. In the leftovers
  test, no warning is printed.

Of the unit tests, those for Q3 and Q5 fail with wrong results. The
dependency tests fail on the old representation, because they need the
list form. `JobState.REJECTED` doesn't exist on master, so to run there
those cases were swapped for COMPLETED in a scratch copy.

## Verification

1. **Baseline, byte-identical.** The branch was run on the baseline
   config (`configs/kestrel_baseline_conf.yaml`, Kestrel, 2024-09-01 to
   09-04, pandas 3) and compared with `results/baseline_d37ab71.pkl`
   using `scripts/compare_results.py`. Result: `IDENTICAL`, 39,620 rows,
   all 37 columns equal.
   - The run printed no leftover warning: nothing was left waiting and
     nothing was rejected at submit.
   - "Removed 0 dependencies" was logged as before (Q16).
   - 606 jobs in the window have a dependency. None is a singleton or an
     OR list, and none has a cancelled parent, so every fix is latent
     here, as the audit expected.
   - Q5's one reachable change, sorting a reservation queue between
     submissions, didn't change any start either.
2. **Tests:** `python -m pytest` gives 118 passed and 1 expected failure
   (#49). That is 29 new tests: 7 end-to-end and 22 unit cases.
3. **Data policy:** the branch diff and the review page were grepped for
   site names and node-name patterns. Q16's numbers are aggregate counts.
