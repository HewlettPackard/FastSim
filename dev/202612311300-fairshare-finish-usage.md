# Usage charged to a job's real end, as SLURM does (F5, #31)

- **Date:** 2026-12-31 13:00
- **Status:** Done (branch `fix/fairshare-finish-usage-31`).
- **Scope:** Issue #31, finding F5 of the audit
  (`dev/202612101234-codebase-audit.md`, Phase 3a.5). Tier 2. Closes #31,
  whose R4 and F4 were fixed in #72 (`dev/202612311119-fair-tree-ties.md`).
  Plan agreed in chat on 2026-12-31; design comment posted on #31 (a
  fidelity change).

## Summary

Fair Tree charges a running job's usage to its user in two places: the
periodic calculation (`FairTree.fairshare_calc`, every
`PriorityCalcPeriod`) and the update when the job finishes
(`FairTree.job_finish_usage_update`). The periodic one had no cap. The
finish one stopped at `min(job.endlimit, time)`. So when a job ran past its
time limit, the overrun was charged only up to the last periodic
calculation inside it, and the rest was dropped.

SLURM charges the whole run, overrun included. The finish update now stops
at `min(job.end, time)`, the job's real end.

The audit's F5 row had the cap on the other side: it called the
periodic update the uncapped one. In SLURM the periodic update is uncapped
too, so the finish cap was what differed.

The usage dropped was tiny: 0.008% of root usage. On the
no-plug-in baseline it re-ranked users from day 3 and moved 14,272
starts, mostly by seconds (median 12 s). On the power baseline the output
is identical: ranks swapped in 21 passes, but the users concerned had
pending jobs in only one of them, and that swap moved no start.

## SLURM

Source: `src/plugins/priority/multifactor/priority_multifactor.c` and
`src/slurmctld/`, tag `slurm-24-05-3-1`.

- `_apply_new_usage(job_ptr, start_period, end_period, adjust_for_end)`
  (`:1077-1160`) does both updates:
  - `start_period` is raised to the job's start if the job started later
    (`:1105`);
  - only when `adjust_for_end` is set, `end_period` is lowered to
    `job_ptr->end_time` if that is earlier (`:1112-1114`). The comment
    there: "If the job is running over the time limit the end_time will be
    in the past";
  - `run_delta = end_period − start_period`, clamped at 0 (`:1116`);
    `run_decay = run_delta * pow(decay_factor, run_delta)` (`:1177`),
    times each TRES count (`:1205`).
- The periodic update is `decay_apply_new_usage` (`:2002`), which passes
  `adjust_for_end = 0`. There is no cap, so a running job is charged up to
  the calculation even when it is past its limit.
- The job-end update is `priority_p_job_end` (`:1995-2000`):
  `_apply_new_usage(job_ptr, g_last_ran, time(NULL), 1)`. It stops at
  `end_time`.
- At that call, `end_time` is the job's real end. The call path is
  `deallocate_nodes` (`node_scheduler.c:317`), which calls
  `acct_policy_job_fini` (`:335`), which calls `priority_g_job_end`
  (`acct_policy.c:852`). Both end paths set `end_time = now` first:
  - a job that completes, including one that finishes after its limit
    but before it is killed: `_job_complete`, `job_mgr.c:6063`, then
    `deallocate_nodes` at `:6071`;
  - a job killed at its limit: `_job_timed_out`, `job_mgr.c:9301`, then
    `deallocate_nodes` at `:9308`.

  While the job runs, `end_time` is its expected end (start + limit). That
  is why the comment speaks of it being "in the past".

So SLURM charges a job from its start to its real end, split however the
periodic calculations fall. `end_time_exp = NO_VAL` (`:1157`) makes sure the
end is charged only once.

## Size on the baselines

A probe on master (`main.py` unchanged, with `job_finish_usage_update`
wrapped to record what SLURM's cap would charge) on both 6e675c5 baselines.
Both runs' results were identical to the baselines.

| | no plug-in | power plug-in |
|---|---|---|
| finishes | 39,635 | 39,634 |
| finishes past `endlimit` | 1,588 | 1,598 |
| overrun: median, max | 16 s, 46 s | 16 s, 46 s |
| nodes of those jobs: median, max | 1, 40 | 1, 40 |
| usage dropped (node-seconds, undecayed) | 37,273 | 37,166 |
| share of root usage at the end | 0.008% | 0.008% |
| dropped usage over the user's usage then: median, max | 8×10⁻⁷, 2.6% | 8×10⁻⁷, 2.6% |
| overruns with a periodic calculation inside (part charged) | 45 | 57 |
| finishes where the step time ≠ `job.end` | 0 | 0 |

The audit counted 1,081 overruns before R9 (#69) cut running-at-start
jobs' limits. No baseline job has `endlimit` before its start. Kestrel's
`slurm.conf` does not set `OverTimeLimit` (default 0), so the overruns are
the delay before the kill lands. That wasn't traced.

The finish step always lands on `job.end`, so after the fix a finishing job
is charged to exactly its end.

## The fix

`scheduler/fairshare.py`, `job_finish_usage_update`: `min(job.endlimit,
time)` becomes `min(job.end, time)`, SLURM's `min(now, end_time)`. The
comment now cites the 24.05 lines, replacing links to SLURM master with
line numbers that no longer matched. The docstring says what the update
does. The periodic update is unchanged.

## Verification

- **Unit tests** (`tests/test_fairshare_finish_usage.py`, 3), with
  usages worked out by hand as `nodes · t · decay^t` per charged
  stretch:
  - a job 30 s past its limit is charged to its real end (90 s, not 60);
  - a job within its limit is charged as before (guard);
  - a periodic calculation inside the overrun, then the finish: 0–75 s
    and 75–90 s are charged, the whole run with no gap and no double
    count.

  The first and third fail on master's `fairshare.py`; the guard passes.
- **pytest:** 303 passed + 1 xfail (#49).
- **Factor trace.** A probe ran each config twice, with master's cap and
  with the fix, and recorded every user's factor at every pass (3,696
  passes each, same pass times):
  - no plug-in: factors first differ at day 3 09:38:59, when 799 users
    re-rank; they hold 587 pending jobs. 77 passes differ in all. The
    first start to move is at day 3 10:09:18;
  - power: 21 scattered passes differ, mostly swaps the next pass undoes
    (2 to 322 users each). Across all 21, the users whose factor changed
    had one pending job between them (day 3 13:23:59), and its start
    didn't move. So the output is identical.
- **Delta** (`scripts/delta_report.py` against
  `results/baseline_6e675c5.pkl` and `results/baseline_power_6e675c5.pkl`,
  window 2024-09-01 to 2024-09-04):

  | | no plug-in | power plug-in |
  |---|---|---|
  | starts moved (of 39,602 / 39,634 matched) | 14,272 (13,243 earlier) | 0 |
  | size of the moves: median, p95, max | 12 s, 5 min 12 s, 6 h 40 min | — |
  | mean wait, original jobs (h) | 5.193 → 5.181 | 4.639 → 4.639 |
  | median wait (h) | 0.554 → 0.551 | 0.385 → 0.385 |
  | `resub_*` rows | 53 → 77 | 52 → 52 |
  | window jobs not started by `sim_end` | 16 → 15 | 44 → 44 |
  | window mean wait (h) | 1.302 → 1.287 | 0.840 → 0.840 |
  | window mean bounded slowdown (started) | 1.690 → 1.677 | 1.304 → 1.304 |
  | queued-at-start mean wait (h) | 28.956 → 28.956 | 27.605 → 27.605 |
  | multi-rack placements | 2 → 2 | 1 → 1 |

  On the no-plug-in run every move is on day 3, after the first re-rank;
  14,257 of the moved starts are before `sim_end`. The `resub_*` change (57
  added, 33 removed) follows from which jobs sit on nodes when node-down
  events fire. The power candidate is identical to its baseline in every
  row and column (`scripts/compare_results.py`).
- **Runtime harness** (`scripts/run_with_invariants.py`, both configs):
  see below.
- **New baselines:** the fix branch's runs (`main.py`, 39,659 × 38 and
  39,634 × 39). They become `results/baseline_<merge>.pkl` and
  `results/baseline_power_<merge>.pkl` when merged. The power one is
  identical to `baseline_power_6e675c5`.

## Next

- #31 is done with this PR. The tier-2 order continues with #32 (R5).
- The usage unit is unchanged: node-seconds, where SLURM charges billable
  TRES (`calc_job_billable_tres`, `:1184`). The audit's F3 found this
  matches for this site (whole 104-CPU nodes, no billing weights, so the
  constant cancels in LevelFS).
