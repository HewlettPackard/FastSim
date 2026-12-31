# Re-test dependencies only when a job they wait on changes state (#62)

- **Date:** 2026-12-30 23:39
- **Status:** Done (tier 1). Both Kestrel baselines are byte-identical,
  results and run logs (see Verification).
- **Scope:** Issue #62, found in #24's profile
  (`dev/202612291244-behaviour-preserving-speed-ups.md`). The dependency
  rules themselves are #18's (`dev/202612141250-job-queue-holds-and-dependencies.md`)
  and are unchanged. New findings: L6 and ND5 (below), not changed here.

## Summary

`Queue._check_dependencies` ran every step and called
`Dependency.can_release` on every job waiting on a dependency: 13.9M calls
in 174,869 steps on the 3-day no-plug-in baseline. Now the queue keeps,
for each waiting job, what can release it, and re-tests only the jobs that
something changed for: 1,200 re-tests on the same run. Releases, their
times and their order are the same, on both baselines and on 300 random
workloads that exercise the paths the baselines don't (singletons, OR
lists, cancels, rejects, QOS submit holds, node failures).

PROFILE_AND_TIMING_SUMMARY

## How SLURM does it

SLURM (24.05, tag `slurm-24-05-3-1`) keeps no index from a job to the jobs
that depend on it, and doesn't react to events. Each pending job's
dependency is re-tested by `test_job_dependency`
(`src/slurmctld/job_scheduler.c`), through `job_independent`
(`src/slurmctld/job_mgr.c`), on every scheduling pass:

- the main scheduler: `build_job_queue` → `_job_runnable_test1`
  (`job_scheduler.c:309`);
- each backfill pass: `_attempt_backfill` (`src/plugins/sched/backfill/backfill.c:2230`
  and `:2381`);
- at submit: `job_allocate` (`job_mgr.c:4074`);
- and `purge_old_job` (`job_mgr.c:10917`), which handles dependencies that
  can never be satisfied before old job records are purged.

So SLURM gives no mechanism to mirror here: this is a speed-up only, and the
releases it produces must not change. The sim's own timing, a re-test at
every step rather than at each scheduling pass, is unchanged (an existing
difference, not part of this issue).

## When a waiting job's answer can change

A job waits on a dependency after `can_release` said no, at submit or when
it left a QOS submit hold. From then on the answer can only become yes
when one of these happens:

| Rule (#18) | Satisfied when | Event that can satisfy it |
|---|---|---|
| `after` | the job waited on is no longer pending | it starts, is cancelled or is rejected |
| `afterany` (and `afterok`, `afternotok`, Q10) | it has ended | it ends, is cancelled or is rejected |
| `singleton` | no job with the same user and name is running, and none submitted earlier is pending | such a job ends, or leaves the pending lists by being cancelled (starting makes it a running job, which still blocks) |

Every rule moves only towards "satisfied": a job that started or ended
stays so, and satisfied jobs are only ever removed from an AND list. The
one exception is that a newly pending job can block a singleton (a job
submitted, or released from a QOS submit hold, with the same user and name
and an earlier submit order). That can only keep a job waiting, so it
needs no re-test: when the job is re-tested for another reason, the test
sees the whole current state.

So: re-test a waiting job only after a job it waits on, or a job with its
user and name, starts, ends, is cancelled or is rejected.

## Design

All in `Queue` (`scheduler/job_queue.py`):

- **`_wait_on_dependency(job)`** replaces the two places a job was
  appended to `waiting_dependency` (at submit and at QOS submit-hold
  release). It appends the job and records what can release it:
  - `_waiting_on`: job waited on → the waiting jobs that wait on it
    (from `Dependency.target_jobs()` at the time);
  - `_singletons`: (user, name) → the waiting singletons with them;
  - `_wait_order`: waiting job → (order number, the jobs it waits on).
- **`job_changed(job)`** adds the waiting jobs that `job` can release
  (by job, and by its user and name) to `_to_retest`. It is called where
  a job starts (`Controller._submit`), ends (`Controller._end_job`), is
  cancelled (`Queue.cancel_job`, and the two scheduler cancel paths in
  `Controller._sched_reservations` and `_sched_main`) or is rejected at submit.
- **`_check_dependencies`** returns at once when `_to_retest` is empty.
  Otherwise it takes the set (a new empty one collects changes from then
  on), sorts the jobs still waiting by order number, and calls the same
  `can_release` on each, enqueuing the ones released.
- **`_stop_waiting(job)`** forgets a job that was released or cancelled
  while waiting.

The indexes live in `Queue`, not on `Job`: results are written from
`job.__dict__` (`aux_funcs.job_history_to_df`), so a new `Job` attribute
would become a new results column.

**Release order.** The old loop released jobs in `waiting_dependency`
order. That list only grows by appending, and removals (releases and
cancels) keep the rest in order, so the order numbers sort the re-tested
jobs exactly as the old scan visited them. Released jobs are removed from
`waiting_dependency` in one pass that keeps the others in order. A job
released in a check moves to a queue and is still pending, so it changes
no other job's test in the same check; that is why testing a subset, in
order, gives the same releases as testing all. (The main and reservation
queues are sorted by priority with `uniq_id` breaking ties, so release
order doesn't reach the results today; it is kept anyway, and a test pins
it.)

**When changes take effect.** Changes made before the queue step (jobs
ending, node events) are re-tested in the same step; changes after it
(jobs the main scheduler or backfill starts, cancels in the schedulers or
in the queue's own cancel check) at the next step. The old code saw both at
the same steps, since it tested at the same point.

**Side effects.** `can_release` sets `conditions_met` and removes satisfied
jobs from AND lists. They end up the same, because every event that can
satisfy a condition triggers a re-test; `leftover_jobs` (which reads
`conditions_met` for the singleton reason) reports the same.

**Unchanged:** `Dependency.can_release` and `_singleton_free`, the one-off
tests at submit and at QOS submit-hold release, and `waiting_dependency`
itself (pending lists, cancel, leftover report, status line).

Rejected alternatives:

- *A callback on `Job`* (each state change reports itself). It would catch
  every change in one place, but needs an attribute on every `Job`, which
  would be written to the results (above). The five call sites are listed
  in `job_changed`'s docstring, and the cross-check below would catch a
  missed one.
- *Re-testing all waiting jobs when anything relevant changed.* Simpler,
  but most steps have some job start or end, so it would save little.

## Verification

1. **Tests first.** `tests/test_dependency_recheck.py` (13 tests) was
   written and run on master before the change: 13 passed. Each scenario
   asserts that a dependent job starts at, or within 5 minutes after (the
   next scheduling pass), the event that releases it:
   - `after` (on start), `afterany`/`afterok` (on end);
   - an AND list with two job IDs in one condition and two conditions, and
     a mixed `afterok`/`after` list;
   - an OR list (the first job to end);
   - a job cancelled while pending, and a job rejected at submit after its
     dependent was submitted;
   - singleton: a running job; an earlier pending job until it ends; an
     earlier pending job that is cancelled; a job leaving a QOS submit hold
     (held: doesn't block; resubmitted and running: blocks a later
     singleton); OR with singleton;
   - the rest of a shrunk singleton (ND5);
   - release order: three jobs released in one step are enqueued in the
     order they started waiting (4, 2, 3), not job ID order.

   After the change the whole suite gives 267 passed and 1 expected
   failure (#49). Two existing unit tests in `tests/test_job_queue.py`
   build a `Queue` by hand; their helper now holds waiting jobs through
   `_wait_on_dependency` and marks them for re-test (the tests are
   unchanged).
2. **Cross-check on both baselines.** A temporary probe (not committed)
   wrapped `_check_dependencies`: before every check, each waiting job
   *not* marked for re-test got the old test, which had to say "keep
   waiting" and leave its condition state (`conditions_met` and the AND
   sets) unchanged, and the index had to hold exactly the jobs in
   `waiting_dependency`. That is the old full scan, so a missed event
   would show as an assertion.

   | Config | Checks | Old tests of unmarked jobs (all kept waiting) | Re-tests |
   |---|---|---|---|
   | No plug-in | 174,869 | 13,913,720 | 1,200 |
   | Power plug-in | 173,245 | 14,874,991 | 1,200 |

   The probe runs' results and logs are identical to master's too.
3. **Random workloads.** 300 seeded workloads (3–6 nodes, 8–30 jobs;
   `after`/`afterany`/`afterok`/`afternotok` lists with `,` or `?`, mostly
   on earlier jobs; singletons; shared names; jobs cancelled while pending;
   a QOS with `MaxSubmitPU`; a user with a zero job quota; up to three node
   failures) were run on master and on the branch with the probe on. All
   300 match: results (every column) and the leftover report. They started
   2,233 jobs with a dependency (1,044 singletons, 625 OR lists) and 137
   `resub_*` jobs; the probe made 2.95M old tests over 642,503 checks.
4. **Both baselines, head.** `scripts/compare_results.py` against master's
   runs (which are identical to `results/baseline_6b77a21.pkl` and
   `results/baseline_power_6b77a21.pkl`): IDENTICAL. `logfile_r.log`,
   `r_power_log.csv` and `sreport_r.log` byte-identical. Printed output
   identical apart from the run time.
5. **Data policy.** The branch diff, this note and the review page grepped
   for site names, node-name patterns and personal paths: clean.

PROFILE_AND_TIMING_SECTIONS

## New findings (not changed here)

| ID | Finding | Where it goes |
|---|---|---|
| L6 | The main loop runs while jobs are left to submit, queued or running (`controller.py`, `run_sim`). A reject or a cancel happens in the queue step after the dependency check, so its waiting jobs are re-tested at the next step. If nothing is left to submit, queued or running after it, there is no next step, and those jobs are reported as "dependency never satisfied". Confirmed on master both ways: a job rejected at submit (needs a zero association quota, Q17/#52; not on Kestrel), and a job cancelled while pending as the last queued job. On Kestrel data it can only happen at the very end of a run, when everything else has finished (normally after `sim_end`, so window metrics are unaffected). Found writing the reject test, which adds a later job to keep the run going. | With #52, or the end-of-run handling in #29 (unstarted jobs). |
| ND5 | A `resub_*` job (the rest of a shrunk or ended job's work) shares its parent's `Dependency`. If that includes `singleton`, the resub job waits for its parent (same user and name, still running after a shrink) to end, though its work ran alongside on the real machine. It only delays work, it doesn't drop any. Not in either baseline (no singletons). Pinned by `test_the_rest_of_a_shrunk_singleton_waits_for_its_parent`. | #44 (node-failure model). |
