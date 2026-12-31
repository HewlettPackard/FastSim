# Dependency re-test: measured, kept as SLURM does it (#62)

- **Date:** 2026-12-30 23:39 (decided 2026-12-31)
- **Status:** Done. The every-step re-test stays; #62 closes without the
  speed-up. What lands: 17 tests that pin when dependent jobs are
  released, and two new findings (L6, ND5), not changed here.
- **Scope:** Issue #62, found in #24's profile
  (`dev/202612291244-behaviour-preserving-speed-ups.md`). The dependency
  rules are #18's (`dev/202612141250-job-queue-holds-and-dependencies.md`)
  and are unchanged.

## Summary

`Queue._check_dependencies` runs every step and calls
`Dependency.can_release` on every job waiting on a dependency: 13,915,524
calls in 174,869 steps on the 3-day no-plug-in Kestrel baseline, of which
only 1,200 could have released anything. An event-driven version (re-test
a waiting job only after a job it waits on, or a job with its user and
name, starts, ends, is cancelled or is rejected) was built and verified:
releases, their times and their order were identical on both baselines,
against the old full scan at every step, and on 300 random workloads. It
saved little wall clock: 5-round medians 210.7 → 210.3 s without the
plug-in (−0.2%) and 208.1 → 198.7 s with it (−4.5%).

It was not merged (decided 2026-12-31). Reasons:

- **SLURM works like the old loop.** It keeps no record of who waits on
  whom and re-tests every pending job on each scheduling pass (below).
  The outputs are the same either way, so fidelity doesn't decide it, but
  the old loop reads the same as SLURM's source.
- **Simplicity.** The old loop is 10 lines and plainly right if
  `can_release` is right. The new code was about 130 lines: three indexes
  kept in step, an argument about which events can release a job, and a
  rule spread over two files (every place a job starts, ends, is cancelled
  or is rejected must report it; six call sites). Planned work touches
  exactly those paths (#39 cancellation, #44 node failures, #29 end of
  run, #34 backfill), and a missed report would make a job wait too long
  without any error.
- **The gain is small on the traces we have.** A few percent of wall
  clock, close to run-to-run noise.

What stays from the work: the tests (they pass on the current code and pin
behaviour that had little coverage), the findings, and this record, so the
design can be picked up again if a trace makes the loop expensive (see
When to revisit).

## How SLURM does it

SLURM (24.05, tag `slurm-24-05-3-1`) keeps no index from a job to the jobs
that depend on it and doesn't react to events. Each pending job's
dependency is re-tested by `test_job_dependency`
(`src/slurmctld/job_scheduler.c`), through `job_independent`
(`src/slurmctld/job_mgr.c`), on every scheduling pass:

- the main scheduler: `build_job_queue` → `_job_runnable_test1`
  (`job_scheduler.c:309`);
- each backfill pass: `_attempt_backfill`
  (`src/plugins/sched/backfill/backfill.c:2230` and `:2381`);
- at submit: `job_allocate` (`job_mgr.c:4074`);
- `purge_old_job` (`job_mgr.c:10917`), which handles dependencies that
  can never be satisfied before old job records are purged.

FastSim re-tests at every sim step rather than at each scheduling pass. That
is an existing difference and is unchanged.

## Cost of the every-step re-test

cProfile, no-plug-in baseline (call counts are exact; seconds are under the
profiler, which inflates the cost of Python calls):

| | master | event-driven version |
|---|---|---|
| `can_release` calls | 13,915,524 | 1,804 (1,200 re-tests + 604 at submit) |
| `_check_dependencies` | 18.1 s (5.2%) | 0.04 s |
| Total | 351.6 s | 329.7 s |

Wall clock, `/usr/bin/time -p`, as in #24: one run at a time, master and
the event-driven version interleaved, both configs, five rounds; load
average at each run's end in brackets. Every one of these runs is
identical to the baseline (results and the three run logs).

No plug-in (`configs/kestrel_baseline_conf.yaml`), seconds:

| | Round 1 | Round 2 | Round 3 | Round 4 | Round 5 | Median |
|---|---|---|---|---|---|---|
| master | 212.6 (7.6) | 208.6 (3.6) | 216.4 (8.2) | 203.4 (3.5) | 210.7 (5.0) | **210.7** |
| event-driven | 210.3 (6.5) | 199.3 (3.4) | 216.2 (13.5) | 196.3 (3.0) | 210.6 (10.4) | **210.3** (−0.2%) |

Power plug-in (`configs/kestrel_power_baseline_conf.yaml`):

| | Round 1 | Round 2 | Round 3 | Round 4 | Round 5 | Median |
|---|---|---|---|---|---|---|
| master | 206.8 (5.9) | 208.3 (4.9) | 236.4 (9.2) | 206.4 (3.3) | 208.1 (4.0) | **208.1** |
| event-driven | 198.2 (4.9) | 201.9 (7.1) | 206.0 (4.4) | 196.2 (2.8) | 198.7 (3.0) | **198.7** (−4.5%) |

Reading them: the machine was shared, and runs that ended at a load of 8
or more are slow by up to 30 s (round 3's master power run). Without the
plug-in, two of the event-driven runs ended at load 10–13, which holds its
median up; the pairs run at low load (rounds 2 and 4) differ by 7–9 s.
So the gain is a few percent at most (about 4–5% at best, as the profile
suggests), and within the noise on one config.

Why the singleton case could matter more elsewhere: no dependent job in the
Kestrel window is a singleton, and an `afterok`-style test only looks at
one or two jobs' states. A singleton test (`_singleton_free`) scans every
running and every pending job for the same user and name, so the old
loop's cost grows as (waiting singletons) × (running + pending jobs) ×
(steps). Not measured; an estimate from the code.

## The event-driven version (not merged)

Recorded in full because the commit is not in the history.

**When a waiting job's answer can change.** A job waits after
`can_release` said no, at submit or when it left a QOS submit hold. From
then on the answer can only become yes when one of these happens:

| Rule (#18) | Satisfied when | Event that can satisfy it |
|---|---|---|
| `after` | the job waited on is no longer pending | it starts, is cancelled or is rejected |
| `afterany` (and `afterok`, `afternotok`, Q10) | it has ended | it ends, is cancelled or is rejected |
| `singleton` | no job with the same user and name is running, and none submitted earlier is pending | such a job ends, or leaves the pending lists by being cancelled (starting makes it a running job, which still blocks) |

Every rule moves only towards "satisfied". The one exception is that a
newly pending job can block a singleton, which can only keep a job
waiting, so it needs no re-test: when the job is re-tested for another
reason, the test sees the whole current state.

**Design (all in `Queue`).**

- `_wait_on_dependency(job)` replaced the two `waiting_dependency.append`
  calls and recorded what can release the job: `_waiting_on` (job waited
  on → waiting jobs), `_singletons` ((user, name) → waiting singletons)
  and `_wait_order` (waiting job → order number and the jobs it waits on).
- `job_changed(job)` put the waiting jobs `job` can release into
  `_to_retest`. It was called where a job starts (`Controller._submit`),
  ends (`Controller._end_job`), is cancelled (`Queue.cancel_job`, and the
  cancel-early paths in `Controller._sched_reservations` and
  `_sched_main`) and is rejected at submit (`Queue.step`).
- `_check_dependencies` returned at once when nothing was marked;
  otherwise it took the marked jobs still waiting, sorted by order number,
  and called the same `can_release`.
- `_stop_waiting(job)` forgot a job once released or cancelled.

Points worth knowing if it comes back:

- **Release order.** `waiting_dependency` only grows by appending and
  removals keep the rest in order, so order numbers sort the re-tested
  jobs as the old loop visited them. A job released in a check moves to a
  queue and is still pending, so it changes no other job's answer in the
  same check. (Queues are sorted by priority with `uniq_id` breaking ties,
  so release order doesn't reach the results today.)
- **Timing.** Changes before the queue step (ends, node events) are seen
  in the same step; starts and cancels later in the step at the next, as
  the old loop saw them.
- **No new `Job` attribute.** Results are written from `job.__dict__`
  (`aux_funcs.job_history_to_df`), so a callback or index on `Job` would
  become a results column. That is why the reports were explicit calls.
- **The "still waiting" filter is needed:** a job can be marked and then
  cancelled before the next check (the job it waits on and the job itself
  cancelled in the same step).
- **Side effects** of `can_release` (`conditions_met`, shrinking AND
  sets) end up the same, since every satisfying event triggers a re-test.

**How it was verified** (a method to reuse):

1. The tests below, written and run on master first.
2. A cross-check probe (not committed) that wrapped `_check_dependencies`:
   before every check, each waiting job *not* marked for re-test got the
   old test, which had to keep it waiting and leave its condition state
   unchanged, and the index had to hold exactly `waiting_dependency`. No
   plug-in: 174,869 checks, 13,913,720 such tests, none failed, 1,200
   re-tests. Power plug-in: 173,245 checks, 14,874,991, none, 1,200.
3. 300 seeded random workloads (3–6 nodes, 8–30 jobs; `after`/`afterany`/
   `afterok`/`afternotok` lists with `,` or `?`, mostly on earlier jobs;
   singletons; shared names; jobs cancelled while pending; a QOS with
   `MaxSubmitPU`; a user with a zero job quota; up to three node
   failures), master against the event-driven version with the probe on:
   all 300 identical (results and leftover report). They started 2,233
   jobs with a dependency (1,044 singletons, 625 OR lists) and 137
   `resub_*` jobs; 2.95M old tests over 642,503 checks.
4. Both baselines: results IDENTICAL, `logfile_r.log`, `r_power_log.csv`
   and `sreport_r.log` byte-identical.
5. 13 mutations, one at a time (each of the six report calls removed,
   either index not filled, release order reversed, a cancelled waiting
   job not forgotten, released jobs left waiting, the still-waiting filter
   dropped, a wrong singleton key): each failed at least one test. The
   first run missed four (both scheduler cancel-early paths, and both
   cancelled-while-waiting cases); the four cancel tests were added for
   them.

Rejected alongside: a single "something changed since the last check"
flag instead of the indexes. Simpler, but it needs the same six call
sites, and with about 79,000 starts and ends over 174,869 steps it would
skip at most about half the scans.

## Tests that land

`tests/test_dependency_releases.py` (17 tests). Each asserts that a
dependent job starts at, or within 5 minutes after (the next scheduling
pass), the event in the run that releases it. All pass on the current
code; the suite is 271 passed and 1 expected failure (#49).

- `after` (on start), `afterany`/`afterok` (on end);
- an AND list with two job IDs in one condition and two conditions, and a
  mixed `afterok`/`after` list; an OR list (the first job to end);
- a job cancelled while pending: by the queue's cancel check, and
  "cancelled early" by the main and by a reservation's scheduler (which
  cancel a cancelled-pending job as soon as they find it nodes);
- a job cancelled while it waits is never released, also when the job it
  waits on is cancelled in the same step;
- a job rejected at submit after its dependent was submitted;
- singleton: a running job; an earlier pending job until it ends; an
  earlier pending job that is cancelled; a job leaving a QOS submit hold
  (held: doesn't block; resubmitted and running: blocks a later
  singleton); OR with singleton; the rest of a shrunk singleton (ND5);
- release order: three jobs released in one step are enqueued in the
  order they started waiting (4, 2, 3), not job ID order.

## New findings (not changed here)

| ID | Finding | Where it goes |
|---|---|---|
| L6 | The main loop runs while jobs are left to submit, queued or running (`controller.py`, `run_sim`). A reject or a cancel happens in the queue step after the dependency check, so its waiting jobs are re-tested at the next step. If nothing is left to submit, queued or running after it, there is no next step, and those jobs are reported as "dependency never satisfied". Confirmed on master three ways: a job rejected at submit (needs a zero association quota, Q17/#52; not on Kestrel), a job cancelled while pending as the last queued job, and a job a scheduler cancels early with nothing else queued or running. On Kestrel data it can only happen at the very end of a run, when everything else has finished (normally after `sim_end`, so window metrics are unaffected). The reject and cancel-early tests add a later job to keep the run going. | With #52, or the end-of-run handling in #29 (unstarted jobs). |
| ND5 | A `resub_*` job (the rest of a shrunk or ended job's work) shares its parent's `Dependency`. If that includes `singleton`, the resub job waits for its parent (same user and name, still running after a shrink) to end, though its work ran alongside on the real machine. It only delays work, it doesn't drop any. Not in either baseline (no singletons). Pinned by `test_the_rest_of_a_shrunk_singleton_waits_for_its_parent`. | #44 (node-failure model). |

## When to revisit

If a trace's profile shows `_check_dependencies` as a large share (most
likely one with many jobs waiting on `singleton`, see Cost), bring back the
event-driven version above, with the same verification. The tests here
already cover its paths, including the four the first mutation run missed.

## Verification of this PR

- `python -m pytest`: 271 passed, 1 expected failure (#49). The 17 new
  tests pass on master's code unchanged (this PR changes no code).
- Data policy: the branch diff, this note and the review page grepped for
  site names, node-name patterns and personal paths: clean.
