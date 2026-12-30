# Node changes and the held-job submit in the output (#25)

- **Date:** 2026-12-29 22:21
- **Status:** Done (tier 1, output schema). Two new output columns; every
  existing column of both Kestrel baselines is byte-identical, and so are
  the run logs (see Verification).
- **Scope:** Issue #25: OUT1 (node swaps are not in the output) and Q8 (a
  job released from a QOS submit hold has `submit` reset). Q8′ (metrics
  from `submit`) is #26. Findings are in
  `dev/202612101234-codebase-audit.md` (OUT1 in Phase 4.7, Q8 and Q8′ in
  the finding tables, ND1 for the node-down model).

## Summary

| Column | What it holds | Before |
|---|---|---|
| `node_changes` (new) | `(timestamp string, removed node ID, added node ID or None)` per change to a running job's nodes | swaps not recorded; shrinks only as a count in `node_timeline` |
| `resubmit` (new) | when a job held at a QOS submit limit was resubmitted; missing if never held | the release time overwrote `submit` |
| `submit` | the trace submit, for every job | the release time, for held jobs |

The schedule is unchanged: the code that read the reset `submit` (sort
tie-break, cancel time, singleton order) now reads `Job.last_submit`
(`resubmit` if set, else `submit`), which is the same value. Neither
baseline has a held job, so `submit` is unchanged there too.

`scripts/check_placement.py` (new) rebuilds every job's nodes over time
from these columns. On both baselines no node is held by two jobs at once.
Using only the final `assigned_nodes`, as was all a check could do before,
it reports about 4,800 overlapping job pairs: the swap artifact the audit
found in phase 2. Each of phase 2's 1,040 pairs involves a job with node
changes.

## Design (agreed 2026-12-29, comment on #25)

The design started from how SLURM records these events (SchedMD
`slurm-24-05-3-1`, `src/slurmctld/job_mgr.c`).

**Node failure under a running job.** In `kill_running_job_by_node_name`,
a running job on a failed node is killed or requeued. With `--no-kill`
(`kill_on_node_fail == 0`) and more than one node, SLURM removes the node
(`excise_node_from_job`) and keeps the job running on the rest; the
accounting side is a resize (`job_pre_resize_acctg`): the old record ends
with the old `NodeList` and a new record starts with the smaller list
(the `RESIZING` records DR15 found in the trace). SLURM has no path that
swaps a replacement node into a running job.

FastSim's node-down model (ND1, kept by decision; revisit under T30/#42)
does three things when a node goes down under a job, because the trace's
node events happened on the real machine's placement, not the sim's:

| Case | What the sim does | What is now recorded |
|---|---|---|
| a free node can run the job's remaining time | swap it in | `(t, down node, replacement)` |
| no free node, job has more than one node | shrink the job by one node; the rest of that node's work becomes `resub_<jid>_<node>` | `(t, down node, None)`; `node_timeline` gets the new count, as before |
| no free node, one-node job | end the job at `t`; the rest becomes `resub_<jid>` | nothing: the job ran on that node until `t`, so `assigned_nodes` and `end` are already right |

A shrink entry carries what SLURM's resize record carries (which node left,
and when) without splitting the job into two rows. The final
`assigned_nodes` plus `node_changes` gives the job's nodes at any time:
undo the changes after that time, last first.

Rejected: a full node-set history per job, `[(time, nodes)]`. It would copy
`assigned_nodes` into a second column for all ~40k jobs to cover the few
hundred that change.

Timestamps are strings, as in `node_timeline` and `wait_history`
(`job_history_to_df`); node IDs are the node names already used in
`assigned_nodes`.

**Submit over a submit limit.** At submit, `_job_create` calls
`acct_policy_validate`; over a QOS or association submit limit (e.g.
`MaxSubmitJobsPerUser`), `sbatch` gets `ESLURM_ACCOUNTING_POLICY` and no job
is created, so SLURM has no record of that attempt. FastSim holds the job
and resubmits it as soon as the limit allows (`_check_qos_holds`), modelling
a user who retries. On the real machine the trace job was accepted at its
trace `Submit`; the hold exists only because the sim's schedule differs.

So `submit` keeps the trace submit, and the resubmission goes in its own
column. Waits measured from `submit` then count the hold, as the user
experienced it, and compare directly with the trace's
`true_job_start - true_submit`.

Rejected: keep `submit` as the release time (what SLURM would show for a
resubmitted job) and only document it. Waits from `submit` would keep
understating held jobs, which is Q8.

## Q8: what reads which submit

Every use of `job.submit` was checked:

| Use | Reads | Why |
|---|---|---|
| sort tie-break, `time - submit` (`priority_sorters._sort_key`) | `last_submit` | a resubmission gets a later job ID in SLURM, so it sorts after jobs already queued; same value as before |
| cancel time, `submit + cancelled_t` (`Job.submit_job`) | `last_submit` | unchanged modelling: the trace's pending time runs from the latest submission |
| singleton order (`Job.submit_order`) | `last_submit` | already documented as counting from the release |
| `all_jobs` order and the next-submit time (`job_queue`) | `submit` | before any hold, so the trace submit, as before |
| `max_switch_wait_time` | `submit` | set at construction, as before |
| age factor | `launch_time` | set when the job enters a queue, which is after any hold release; unchanged |
| `main.py` stats, `post_process` `compare_df`, the inspector's wait | `submit` | now the trace submit: the Q8 fix; none of the baseline jobs is held |

`last_submit` is a property, so it is not an output column.

Jobs queued or running at the sim start keep their existing handling
(their real submit is in `submit_priority`); a held job of that kind gets
`resubmit` like any other.

## Not changed

- `node_timeline` (post-processing splits shrunk jobs on it).
- Post-processing: `explode_shrunk_jobs` copies a shrunk job's whole
  `node_changes` into each of its segments. Per-segment node sets can be
  built from it; that, and placement-aware metrics, are for #26.
- `resub_*` jobs link to their parent only by name, as before.

## Tests

`tests/test_output_records.py` (new, 9 tests):

- a swap: `node_changes == [(t, "n1", "n3")]`, the nodes just before and at
  `t`, `node_timeline` still one entry, no overlaps;
- a shrink: `(t, "n1", None)`, `nodes == 1`, the nodes before and after,
  the `resub_1_n1` job has no changes of its own;
- a one-node job ended at a down event: no change, `end` is the down time;
- `node_intervals` with a node swapped in and out again, and a shrink;
- `overlaps`: a swap is no overlap with the changes and is one without
  (the phase 2 artifact); a real overlap is found with the changes;
- a held job (MaxSubmitPU=1): `submit == true_submit` (the trace submit),
  `resubmit` is the first job's end, first wait-history entry is
  `QOS-SUBMIT-HOLD`;
- a held job cancelled while pending: `cancel = resubmit + cancelled_t`
  (checked on the `Job`, since cancelled jobs are not in the results);
- the new values are plain (strings; missing `resubmit`).

`tests/test_speedups.py`: the P3 reference key and its fake jobs use
`last_submit`.

Mutation checks, each reverted afterwards: resetting `submit` at release
(2 failures), computing the cancel time from `submit` (1), dropping the
swap record (2), dropping the shrink record (1), sorting on `submit` (1).

Suite: 218 passed + 1 xfail (#49).

## Verification

Both Kestrel baselines (configs local and gitignored, as before):
`configs/kestrel_baseline_conf.yaml` and
`configs/kestrel_power_baseline_conf.yaml`, against
`results/baseline_551e33d.pkl` and `results/baseline_power_551e33d.pkl`, run
from a worktree at the branch head.

| | No plug-in | Power plug-in |
|---|---|---|
| new columns | `resubmit`, `node_changes` only | same |
| old columns, old order | kept | kept |
| old columns (`compare_results.py`, new ones dropped) | IDENTICAL, 39,620 × 37 | IDENTICAL, 39,724 × 38 |
| held jobs (`resubmit` set) | 0 | 0 |
| jobs with node changes | 636 (633 with swaps, 8 with shrinks) | 623 (608, 31) |
| change entries | 999 swaps, 11 shrinks | 938 swaps, 35 shrinks |
| shrink entries = extra `node_timeline` entries | 11 = 11 | 35 = 35 |
| `check_placement.py` | no node held twice | no node held twice |
| `check_placement.py --ignore-changes` | 4,823 overlaps (4,805 job pairs) | 4,904 (4,884) |

Run logs (logfile, sreport log, power log) compared with a master run of
each config (master's results are IDENTICAL to both baselines): the
sreport log (174,870 and 173,246 lines) and the power log CSV are byte
for byte the same; the run logfile is the same once the checkout paths
and the wall-time line are removed.

Post-processing (`post_process.py`, 2024-09-01 to 2024-09-04) on the
no-plug-in pickle and on the baseline: `true_jobs_df`, `sim_jobs_df` and
`compare_df` identical; `jobs_df_processed` identical on the old columns,
plus the two new ones.

Phase 2's count: `scripts/check_invariants.py` compares neighbouring
intervals on each node among unshrunk jobs only, and found 1,040 pairs on
466 nodes. The same method gives 1,040 pairs on 466 nodes on
`baseline_5808717`, `baseline_551e33d` and this branch (the schedule is
unchanged), and every one of the 1,040 pairs involves a job with
`node_changes`. `check_placement.py --ignore-changes` counts more (4,805
pairs) because it includes shrunk jobs and compares each interval with the
longest-running earlier one, not only its neighbour. With the changes used,
the check finds none.
