# Predictions are the power plug-in's own input (#60)

- **Date:** 2026-12-30 14:10
- **Status:** Done. Output-schema change: results lose `predicted_power`
  and `predicted_runtime` and gain `trace_jid`; the power log loses
  `predicted_power_usage`. Every other column, the schedule included, is
  identical on both baselines.
- **Scope:** Issue #60, raised in #23's review
  (`dev/202612282315-hygiene-and-docs-drift.md`, I4). The design was agreed
  in chat and posted as a comment on #60. It follows #20's plug-in
  (`dev/202612281435-power-site-factor-plugin.md`) and uses #26's segments
  (`dev/202612292345-post-processing-metrics.md`).

## Background

Apart from the job predictions, everything in FastSim's core emulates SLURM
(the maintainer, #23 review). The core carried the predictions for the power
plug-in:
- `data_reader` left-merged the `predicted_power` and `predicted_runtime`
  pickles into the trace on `JobID == job_array_id`;
- `Job` carried both fields, and a job split off when a node goes down
  (`resub_*`) copied its parent's;
- the controller summed predicted power over the running jobs
  (`predicted_power_usage`), for the power log's third column and the
  status line;
- the results had both columns, and `plotting.py` used `predicted_power` as
  its last fallback power column;
- the two were top-level config keys, which the plug-in checked for.

**I4** was in that sum:
- without predictions, every job had `None`, the sum raised `TypeError`
  (caught), and the log said 0 MW at every step;
- with some jobs missing, the merge gave them NaN, which doesn't raise, so
  the total became NaN for the rest of the run once one started.

## How SLURM does it (24.05, tag `slurm-24-05-3-1`)

- `slurmctld` stores `PrioritySiteFactorParameters` as a string and never
  parses it. It is copied into the config the controller reports
  (`proc_req.c`, `site_factor_params`), so `scontrol show config` prints it.
- The interface (`src/interfaces/site_factor.c`) is `init()`,
  `site_factor_p_set(job_record_t *job_ptr)` and `site_factor_p_update()`.
  The plug-in gets the job record and nothing else. The shipped
  `site_factor/example` sets `job_ptr->site_factor` itself in both.
- So any outside data is the plug-in's to load, in `init()`, from its
  parameter string.
- A requeued job keeps its job ID, so a plug-in keyed by ID keeps finding it.

## Design (agreed)

**Plug-in parameters.** The two files are parameters of the power plug-in:

```yaml
PrioritySiteFactorParameters:
  predicted_power: power_data/predicted_power.pkl
  predicted_runtime: power_data/predicted_runtime.pkl
  max_points: 764730000
  ...
```

- `create()` loads each into `{job ID as text: value}`
  (`load_predictions`).
- `set` and `update` look a job up by `job.trace_jid`. A missing ID or a NaN
  uses the existing fallbacks (#20), which is exactly what the merge's NaN
  did.
- Relative paths are read from the repo root (`site_factor.REPO_ROOT`), as
  the plug-in path is. The configs' paths were relative to the working
  directory before, which is the repo root in normal use.
- Both files stay required.

Two checks are new:
- **IDs as text.** pandas can read a trace with both int and str JobIDs
  (DR6, #19). A merge on the raw column misses the int ones. In the baseline
  window every JobID is text, so nothing changes there.
- **A job listed twice is an error.** The old left merge would have
  duplicated that trace row, so the job would have run twice. The Kestrel
  files list each job once.

**Core.** The changes:
- Removed: the merge and its two stdout lines ("Found N jobs with no
  predicted power/runtime"), the `Job` fields and their copies for `resub_*`
  jobs, `predicted_power_usage` (totals, the power log's third column, the
  status line) and the `predicted_power` plotting fallback. The measured
  columns come first, and every run has them.
- Rejected: the top-level `predicted_power`/`predicted_runtime` keys. The
  error names `PrioritySiteFactorParameters`, as #20 and #21 did for their
  keys.
- Kept: measured power (`power_usage`, from `ConsumedEnergyRaw`), which is
  SLURM's accounting.

**Decision A: `trace_jid`.** A `resub_*` job copied its parent's
predictions. Its site factor feeds the power baseline's schedule, so it
must still get them.
- Agreed: every `Job` has `trace_jid`. It is its own ID for a trace job.
  For a `resub_*` job it is the parent's `trace_jid`, so a piece of a piece
  points at the trace job too.
- This mirrors SLURM, where a requeued job keeps its ID. The results gain
  the column.
- Rejected: the plug-in strips `resub_` from the name, as
  `post_process.root_jid` does. That adds no column, but it ties the plug-in
  to the core's naming.

**Post-processing uses it** (a call on the review page). `prepare_jobs_df`
takes `root_jid` from `trace_jid` when the results have it; `root_jid()`
stays for results written before #60. On both baselines the two agree on
every row.

**Decision B: predicted power over time.**
- Agreed: `post_process.py --predicted-power FILE` writes
  `sim_predicted_power.csv`. It has one row per time the value changes and
  `predicted_power_usage` in MW (the old log column's name and unit).
- How it's built: from `sim_segments_df`, each segment's trace job's
  predicted power per node times the segment's node count, summed over the
  running segments. Events at one time are summed first, as in the power
  figures (#26).
- Jobs without a prediction are left out and counted, never 0 or NaN.
- Without the option, no file is written.
- Rejected: reading the run's config, which post-processing doesn't take.

## Verification

Runs: master (55a1e85, worktree) with the old local configs, and the branch
(6e29899, worktree) with the keys moved (no plug-in: dropped; power: under
the plug-in's parameters). Both baseline configs, 3-day window. A probe
script compared them (scratchpad, not committed).

| Check | No plug-in | Power |
|---|---|---|
| master run vs baseline (`baseline_2092853` / `baseline_power_2092853`) | IDENTICAL | IDENTICAL |
| results columns, before → after | 39 → 38 | 40 → 39 |
| branch vs baseline without the two old columns and `trace_jid` (`compare_results.py`) | IDENTICAL | IDENTICAL |
| `trace_jid == jid`, trace jobs | 39,582 of 39,582 | 39,582 of 39,582 |
| `trace_jid ==` `root_jid()` of the name, `resub_*` jobs | 38 of 38 | 142 of 142 |
| power log `time, power_usage` vs master's first two columns | identical, 174,869 rows | identical, 173,245 rows |
| sreport | byte-identical | byte-identical |
| logfile (paths removed) | identical apart from the status line, which loses "Pred"; its measured power matches at all 309 | same |
| printed output | loses the two "Found 0 jobs with no predicted ..." lines | same |
| jobs without a prediction | 0 | 0 |

The power baseline's results include `site_factor`, so being IDENTICAL
shows that the plug-in's lookups give exactly the values the merge gave,
`resub_*` jobs included.

**Predicted power over time vs master's logged `predicted_power_usage`**,
the post-processed series taken at each logged step:
- At every step but the first, logged minus post-processed equals #30's
  leak to within 1e-9 MW. At a shrink the old total kept the lost node's
  predicted power, and kept it after the job ended, since it subtracted the
  smaller count. The leak is the sum, over shrinks so far, of the job's
  predicted power per node. It is reconstructed from `node_changes`: 11
  shrinks (7.36 kW at the end) and 35 (23.32 kW).
- Up to the first shrink the two agree exactly (99,820 and 113,760 steps).
- The first step (23:59:29, before `sim_start`) differs on both:
  - logged 0, because the jobs running at start haven't been started yet
    (the sim starts them at `sim_start` − 1 s);
  - post-processed 1.464 MW, because post-processing restores their real
    starts (#26).

So the post-processed series is the old column without R3's drift.

The old baselines have the removed columns and lack `trace_jid`, so the
branch runs become master's baselines after the merge (local, named after
the merge commit, as after #25).
`post_process.py --predicted-power` on the power run took 1.5 s and wrote
36,758 rows.

## Tests

`python -m pytest`: 254 passed, 1 expected failure (#49).
- `tests/test_predictions.py` (new, 8):
  - the old keys are rejected;
  - a run's jobs, controller and power log carry no predictions;
  - a shrink, and two ends in a row (`resub_resub_2`), all carry their trace
    job's `trace_jid`, and `root_jid` from it matches the names;
  - results without `trace_jid` still post-process;
  - end to end, the power plug-in gives `resub_1_n1` job 1's site factor;
  - the predicted series through a shrink and its piece, with a job that has
    no prediction counted;
  - the CLI writes the file only with the option.
- `tests/test_site_factor.py`: the helpers write real prediction pickles.
  Five tests are new or extended:
  - a missing prediction parameter;
  - no file, a wrong column, a job listed twice;
  - relative paths read from the repo root;
  - lookup by `trace_jid` with an int ID in the file;
  - a prediction that is NaN or not in the file at all (power and runtime).

**Mutation checks.** 13 mutations (scratch script, which checks every
pattern first and restores the files in `finally`), each caught. The breaks:
- the plug-in looks up by `jid`, by the raw ID, keeps duplicates, reads
  relative paths from the working directory, or skips the NaN check;
- a `resub_*` job gets no `trace_jid`, or its parent's `jid`;
- the old keys are accepted;
- the series maps by `jid`, ignores the node count, or doesn't count
  missing jobs;
- `--predicted-power` is ignored;
- `root_jid` is the plain `jid`.

The first run missed "lookup by the raw ID": the test's 600 W prediction
equalled the 600 W fallback (`Pdefault`), so a failed lookup gave the same
answer. The end-to-end test had the same weakness. Both now use 400 W.

## Not changed

- **#30 (R3):** a shrink's lost node stays in `power_usage` (and in QOS
  quota) for the rest of the run. Left alone so the power log compares byte
  for byte; the post-processed predicted power doesn't have the leak.
- **Figures** don't plot predicted power; the CSV is for analysis.
- **Jobs running at sim start** are never submitted, so the plug-in never
  sees them, as before (#20).
