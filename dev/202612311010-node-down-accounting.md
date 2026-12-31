# A node-down shrink gives back its node's quota and power (R3, #30)

- **Date:** 2026-12-31 10:10
- **Status:** Done (branch `fix/node-down-accounting-30`).
- **Scope:** Issue #30, finding R3 of the audit
  (`dev/202612101234-codebase-audit.md`, "Findings" and Phase 2's runtime
  harness). Tier 2 by the audit's triage. On Kestrel the schedule doesn't
  change, so the results and the baselines are unchanged; the power log
  does change. Plan agreed in chat on 2026-12-31; no design comment (no
  schema or fidelity change).

## Summary

When a node goes down under a running job and no free node can take its
place, the sim shrinks a multi-node job by that node, or ends a one-node
job. Either way the rest of the lost node's work is resubmitted as a
`resub_*` job (the node-failure model, ND1; #44 revisits it). Three
counters disagreed with what the job really held:

- **QOS node quota.** `QOS.job_started` charges `job.nodes` at the start;
  `QOS.job_ended` gives back `job.nodes` at the end, after the shrink had
  lowered it. Each shrink kept one node of the per-user and group node
  quota for the rest of the run.
- **Power.** `_submit` adds `true_node_power × nodes` to `power_usage`;
  `_end_job` takes away `true_node_power × nodes` with the lowered count.
  Each shrink left one node's power in the total for the rest of the run,
  and `power_usage` is what the power log records every step.
- **Energy.** `_end_job` added `true_node_power × nodes × runtime` to
  `total_energy`. A shrunk job counted its final node count for its whole
  run, so too little; a job ended by a node-down event counted its whole
  trace runtime although it stopped at the event, and its `resub_*` counted
  the rest again, so too much.

Now a shrink gives the lost node's quota back as SLURM's resize does, and
takes its power out of `power_usage` there and then; `_end_job` counts
energy over the job's `node_timeline`, up to its real end.

On the 3c0a7b3 baselines the leak was real but held no job, since
Kestrel's per-user node limit (`node=10000`) can't bind on a machine of
about 2,100 nodes. So the results are identical, and only the power log
and the run log's power figures change:

| | no plug-in | power plug-in |
|---|---|---|
| shrinks (nodes lost) | 28, on 12 jobs | 19, on 17 jobs |
| per-user node quota kept at the end of the run (old) | 24 nodes, 8 users | 16 nodes, 8 users |
| jobs held only because of the leak (old) | 0 | 0 |
| `power_usage` too high from | 2024-09-03 17:52:01 | 2024-09-01 13:41:44 |
| `power_usage` too high at the end of the run (old) | 15.56 kW | 12.68 kW |
| time-weighted mean error in the window (old) | 1.14 kW | 1.77 kW |
| one-node jobs ended by a node-down event | 21 | 31 |
| `total_energy` too high by (old) | 0.200 MWh (0.13%) | −0.115 MWh (−0.08%) |
| results, sreport log | identical | identical |
| starts moved (`delta_report.py`) | 0 | 0 |

## SLURM

The sim's shrink is SLURM's path for a job submitted with `--no-kill`
(`kill_on_node_fail == 0`). By default (`kill_on_node_fail = 1`,
`job_mgr.c:9365`) SLURM kills the job or requeues it, which is what #44
weighs; the shrink stays the sim's model here.

In `kill_running_job_by_node_name` (`job_mgr.c:2913`), a running `--no-kill`
job with more than one node keeps running on the rest:

```
job_pre_resize_acctg(job_ptr);
kill_step_on_node(job_ptr, node_ptr, true);
...
excise_node_from_job(job_ptr, node_ptr);
...
job_post_resize_acctg(job_ptr);
```

- `job_pre_resize_acctg` (`job_mgr.c:14584`) closes the job's accounting
  record (`job_completion_logger`, which calls
  `acct_policy_remove_job_submit`) and takes the old allocation out of the
  limits (`acct_policy_job_fini`).
- `excise_node_from_job` (`job_mgr.c:3016`) frees the node and sets the new
  `node_cnt`.
- `job_post_resize_acctg` (`job_mgr.c:14609`) adds the submit back
  (`acct_policy_add_job_submit`), sets the new allocation
  (`job_set_alloc_tres`) and charges it (`acct_policy_job_begin`), then
  opens a new accounting record (`jobacct_storage_g_job_start`; this is the
  resize record #25's note mentions).

So in SLURM the lost node leaves the QOS and association node counts at
the shrink, and the job and submit counts net to zero. The sim's
`QOS.job_ended` is `acct_policy_remove_job_submit` + `acct_policy_job_fini`,
`QOS.job_submitted` is `acct_policy_add_job_submit` and `QOS.job_started`
is `acct_policy_job_begin`, so the shrink calls them in the same order:

```python
job.partition_qos.job_ended(job)
job.nodes -= 1
job.partition_qos.job_submitted(job)
job.partition_qos.job_started(job)
self.power_usage -= job.true_node_power / 1e+6
```

This needs no new QOS code and maps line by line onto SLURM. A
`QOS.job_resized` method that only gives back the node quota would read a
little more plainly, but would no longer follow SLURM's steps.

Power and energy have no SLURM counterpart (SLURM reports
`ConsumedEnergy` per job record, measured); they are the sim's own sums,
and the fix makes them add up.

### Fair-share usage at a shrink: not changed

`acct_policy_job_fini` also charges the job's fair-share usage up to now
with the old allocation (`_adjust_limit_usage` → `priority_g_job_end` →
`_apply_new_usage(job, g_last_ran, now, 1)`, `acct_policy.c:852`,
`priority_multifactor.c:1995`). A resize doesn't reset `start_time`, so the
next decay pass charges the remaining nodes again from `g_last_ran` (when
`end_time_exp` is reset in `job_post_resize_acctg`): SLURM counts the
stretch between the last pass and the resize twice for the remaining
nodes.

The sim charges running jobs at each `PriorityCalcPeriod` and at the end,
with the node count of the moment, so it loses the lost node's usage since
the last calculation: at most one node × 5 minutes (Kestrel leaves
`PriorityCalcPeriod` at its default) per shrink, about 2.3 node-hours over
the 28 shrinks, against a 14-day half-life. Mirroring SLURM would be one
call to `job_finish_usage_update` before the shrink, but it would move the
schedule (any change to fair-share values spreads), so by the tier-2 rule
it would need its own PR. The shrink is a sim-only stand-in that #44 will
revisit, so it is left; decided in chat on 2026-12-31.

## The fix

`scheduler/controller.py`:

- `_check_down_nodes`, shrink branch: the four lines above, with a comment
  citing SLURM's two functions. `node.running_job = None` moves above them;
  nothing reads it in between.
- `_end_job`: energy is `true_node_power × Σ nodes × (until − since)` over
  the job's `node_timeline` stretches, the last one ending at `job.end`.
  For a job that never shrank, that is `nodes × (end − start)`, which is
  `nodes × runtime` unless a node-down event ended it. Every job has a
  `node_timeline` (`_submit` writes its first entry; 0 empty on the
  baselines).

Not changed:

- **`job.runtime`.** The audit suggested setting it to the time a
  terminated job ran. Post-processing reads it as the trace runtime: the
  trace side's `end` is `start + runtime` (`build_true_jobs_df`), and the
  sim side's bounded slowdown uses `runtime_orig`. `end − start` already
  says how long the job ran, and the README now says so.
- **`track_qos=False` on `resub_*` jobs.** The pieces aren't charged to
  the QOS; that is part of the node-failure model (#44).
- **Fair-share usage at a shrink** (above).

README: the node-changes paragraph of the results section says that a
shrink gives back the lost node's quota and power at once, and that a
shrunk or ended job keeps its trace `runtime`.

## Measuring R3 on the baselines

A probe (scratchpad, not committed) wrapped `_check_down_nodes`,
`QOS.hold_job` and `_step` on master 3c0a7b3, without changing anything
(its results compare IDENTICAL to both baselines). It recorded each shrink
and termination, kept a ledger of the node quota each shrink leaked per
(QOS, user) and per QOS, and for every `hold_job` call that held a job
re-ran the check with the leaked quota given back, to count holds caused
only by the leak.

- Shrinks: 28 nodes in 27 events on 12 jobs without the plug-in (one event
  took 2 nodes of the same job), 19 on 17 jobs with it; all jobs tracked
  for QOS (none was a `resub_*`).
- By partition QOS: no plug-in `p_half` 21, `p_short` 4, `p_long` 2 events;
  power `p_half` 13, `p_long` 3, `p_short` 3. `p_short` has no node limit,
  so its shrinks leaked no quota.
- Per-user quota kept at the end: no plug-in 24 nodes on 8 users (`p_half`
  7 users, deltas 1, 1, 1, 4, 4, 5, 6; `p_long` 1 user, 2); power 16 nodes
  on 8 users (`p_half` 6 users, 1, 1, 1, 1, 2, 7; `p_long` 2 users, 1 and
  2). The runtime harness (`scripts/run_with_invariants.py`) reports the
  same users and deltas. No QOS has a group node limit, so none leaked.
- Holds caused only by the leak: 0 calls, 0 jobs, on both configs. The
  only node limits in Kestrel's QOS dump are `MaxTRESPU=node=10000` on
  `p_half` and `p_long`.
- Power: the probe checked `power_usage` against the true sum every 500
  steps; the difference always equalled the ledger of shrunk nodes' power.
- Energy: integrated over `node_timeline`, the runs come to 148.649 MWh on
  both configs, the same to 1e-12, as they should (same work as the
  machine); `total_energy` was 148.849 / 148.534 MWh.

The audit said the leaking users "are held by the per-user node limit
earlier than they should be"; that was inferred from the leak, and doesn't
happen on Kestrel. The audit note is corrected under R3.

## Verification

- **Results:** `compare_results.py` IDENTICAL against both 3c0a7b3
  baselines and against master's harness runs. `delta_report.py`: 0 of
  39,631 / 39,632 starts moved, no rows added or removed, every wait and
  window metric unchanged.
- **Runtime harness** (`scripts/run_with_invariants.py`, every step
  checked; 173,743 / 168,874 steps):
  - master: `power_usage drift` on 50,414 / 146,734 steps (max 15.56 /
    12.68 kW), `p_half` and `p_long` `usr_node_quota_remaining` not restored
    at the end;
  - fix: neither failure; every quota is restored and the power never
    drifts.
  - Both: the reservation-partition check fails on the same 128,042 /
    160,382 node-steps; that is R2 (#41), unchanged.
- **Power log** (old minus new, every step): equals the running sum of the
  shrunk nodes' power to within 1e-15 MW; the two logs have the same
  173,743 / 168,874 times; they differ on 50,414 / 146,734 steps, from the
  first shrink on; the new log ends at 3e-15 / 4e-15 MW (rounding) with
  nothing running.
- **Run logs:** the same lines, differing only in decimal numbers (the
  power figures). The sreport logs are byte-identical.
- **Energy:** `total_energy` from the fixed code is 148.649 MWh on both
  configs (148.64877765898547 / …564), the probe's integral; before, it
  was 148.849 / 148.534 MWh. `power_usage` at the end is 3e-15 / 4e-15
  MW (rounding).
- **Tests:** `tests/test_node_down_accounting.py` (new, 4 tests):
  - a shrink frees one node of per-user and group quota and its power at
    the shrink, and at the end the quota is whole and the power zero;
  - a later job of the same user that needs the whole 2-node limit starts
    once the shrunk job and its `resub_*` end (before, it was held for
    good and never ran);
  - a shrunk job's energy, with its `resub_*` and the other job, is the
    trace's work;
  - a job ended by a node-down event counts only the time it ran, and its
    `resub_*` the rest (its `runtime` is the trace's 120 minutes minus the
    time run).

  With `scheduler/` reverted, all 4 fail for their reasons (quota 0 and
  1,000 W after the shrink; job 2 missing; energy 215 against 300
  node-minutes; 210 against 120). 294 passed + 1 xfail with the fix.

## New finding: L8, a job held for good keeps the run going

Writing the second test showed that with the old code the run never ended:
`run_sim` loops while `queue.all_jobs`, `queue.queue` or `running_jobs` is
non-empty (`controller.py:639`), and a job held by a limit that can never
be met stays in `queue.queue`, so the clock steps on through scheduler and
backfill intervals forever. The tests cap their runs with
`run_sim(max_steps=...)`. With R3 fixed, a job within its limit is always
released eventually, but a job over its limit for good (or held by another
leak) still never lets the run end. SLURM keeps such a job pending (with a
reason such as `QOSMaxNodePerUserLimit`). This belongs with #29 (R8: stop
at `sim_end` and write out the jobs still pending), which bounds the run.
No effect on Kestrel, where every run ends.

## Next

The next tier-2 issue in the audit's order is #31 (R4, Fair Tree ties).
