# Input and config fixes (#15): crashes, latent parse errors, pytest

- **Date:** 2026-12-10 22:58
- **Status:** Done; baseline byte-identical (see Verification)
- **Scope:** First fix PR of the audit (#14). Findings Q4, M2, DR4, DR8,
  AX1, CF1, CF2 (built-in defaults), CF3 and DR9 from
  `dev/202612101234-codebase-audit.md`; the no-system-specific-code rule;
  a pytest suite. Issue #15.

## Background

The audit found several input and config paths that crash or misread data
on inputs the Kestrel baseline doesn't contain. All are tier 1 (the
baseline schedule must stay byte-identical, per "Phase 5: triage" in the
audit note). Because the baseline never runs these paths, a byte-identical
baseline proves little about them, so this PR also adds pytest and a test
for each fix, built from small synthetic inputs.

## Repo-level changes

- **No-system-specific-code rule** in CONTRIBUTING §5 and AGENTS.md:
  `scheduler/` holds no site quirks. When a site needs something, prefer
  generic code (standard SLURM syntax), then configuration, then a plug-in.
- **pytest.** `pytest.ini` puts `scheduler/` on the import path (the
  modules import each other as top-level modules); `requirements-dev.txt`
  adds pytest; tests live in `tests/`. CONTRIBUTING's quality gate now asks
  for tests in code paths the baseline doesn't reach. The suite has 62
  tests and runs in under a second.
  - `tests/test_simulation.py` runs the whole simulator on a 4-node,
    2-job synthetic trace (about 0.05 s). Later fixes in latent paths
    (reservations, holds, dependencies) can use the same `run_sim` helper.
- **CONTRIBUTING §2.2:** a maintainer's own issue needs no separate "go"
  comment; opening it is the go (maintainer decision, 2026-12-10).

## Fixes

### Q4: OR dependency on a job array

`raise NotImplemetedError(...)` was misspelled, so the path raised
`NameError`. It now raises `NotImplementedError` naming the job and the
array. The case stays unsupported: a dependency on an array job waits for
all of its tasks, and in an OR list that is one alternative among others,
which the flat set of job IDs in `Dependency.conditions` can't express.
README's Limitations list now says so. There are no `?` dependencies in
the Kestrel trace.

### M2: `--output` required in offline mode

`--output` defaulted to `""`, so a run without it did all its work and then
crashed at the first checkpoint or the final save. `parse_arguments` now
rejects offline mode without `--output` before the run starts. Serve mode
is unchanged (its crashes are #16). `parse_arguments` takes an optional
`argv` for testing.

### AX1: `job_history_to_df` dropped jobs silently

It caught any per-job exception, printed it and left the job out of the
results. The `try/except` is gone, so the save fails loudly, like the
existing plain-values guard below it. The per-job `\r` progress print
(39k lines per log) is gone too.

### DR8: parsers

- **Time strings.** New `slurm_time_to_seconds` in `aux_funcs.py` mirrors
  SLURM's `time_str2secs` (`src/common/parse_time.c`, slurm-24.05.3):
  "minutes", "minutes:seconds", "hours:minutes:seconds", "days-hours",
  "days-hours:minutes", "days-hours:minutes:seconds", with an optional
  fraction on seconds. It returns None for "UNLIMITED", "INFINITE", "-1"
  and sacct's "Partition_Limit", and raises `ValueError` on anything else.
  `timelimit_str_to_timedelta` uses it, so `UNLIMITED` and `MM:SS` no
  longer raise `UnboundLocalError`.
- **Unlimited job time limits.** A job with no limit gets its partition's
  `MaxTime`, or 365 days if the partition is unlimited too. This is how
  SLURM's backfill plans such jobs (`backfill.c`: `part_time_limit =
  YEAR_MINUTES` when `max_time == INFINITE`; the job's `time_limit` falls
  back to it when `NO_VAL` or `INFINITE`). `MaxTime` comes from slurm.conf
  (`SlurmDataReader.get_partition_max_times`; SLURM's default is
  UNLIMITED). The Kestrel trace has no such jobs.
- **Submit-line options (`get_sbatch_cli_arg`).** Rewritten to read options
  the way salloc, sbatch and srun do (getopt_long with `+`):
  - scanning stops at `--` or at the first word that is neither an option
    nor an option's argument (the script or command), so the script's own
    arguments are no longer read as options;
  - which options take no argument, or only an optional `=`-attached one,
    comes from `has_arg` in `common_options[]` of `src/common/slurm_opt.c`
    (slurm-24.05.3), per command (salloc, sbatch, srun). Every other
    option takes a required argument;
  - short-option clusters (`-vN2`) and attached values (`-wn1`) are read;
  - a NaN submit line returns None (it raised `AttributeError`);
  - if an option repeats, the last value wins, as in SLURM (the old code
    took the first).

  Abbreviated long options (`--res` for `--reservation`), which getopt
  accepts, are still not recognized; the trace's option counts were lower
  bounds anyway (SubmitLine records only the command line, not `#SBATCH`
  lines).
- **Job array IDs.** New `expand_array_job_id` replaces an inline lambda.
  It reads `:step` (was ignored) and `%limit`, and makes ranges
  inclusive. **New finding (DR8b):** the old code expanded `123_[1-3]` to
  tasks 1 and 2 only (`range(start, end)`), losing the last task of every
  range. These rows are pending arrays that sacct never split into tasks.
  The Kestrel dump has 280 such rows with a range, none near the baseline
  window, so no baseline effect.

### DR4: open node events

sacctmgr prints `TimeEnd = "Unknown"` for an event still open when the
dump was taken. The string passed the `TimeEnd >= sim_start` filter and
then crashed `to_datetime`. Such an event now ends at the trace's latest
job end (`max_sim_t`, already passed to `get_node_events` but unused),
which stands in for the dump time: the node stayed in that state at least
until then. The filter now compares timestamps, not strings.

The dump scripts don't record when the dump was taken, so the latest job
end is only a stand-in. Agreed in review (2026-12-11): the scripts will
write the query time to the dump folder, in local time like the dumps,
and the reader will use it for open events, keeping the latest job end as
the fallback. That is part of #22 (comment added there). The same
recorded time can serve #29, since jobs still running at dump time
(`End = Unknown`) are dropped today.

Not done here: the upper bound on loaded events. The sim currently keeps
running past `sim_end` until every job finishes, so events after
`sim_end` can affect jobs placed after it, and dropping them could move
the baseline. #29 (R8) makes the sim stop at `sim_end`; the bound belongs
there.

### CF1–CF3: config loading

- **CF1:** `get_config` no longer writes into the module-level `defaults`.
  It builds `{**defaults, **slurm.conf params}` per call, so a second
  config in the same process (serve mode, notebooks, tests) no longer
  inherits the first one's slurm.conf values.
- **CF2:** built-in defaults are now SLURM's (slurm.conf(5), 24.05):
  `max_switch_wait` 300 s (was 172,800), `defer` off, `bf_continue` off,
  and also `sched_min_interval` 2 µs (was 2,000,000; SLURM documents
  2 microseconds; added to CF2 during this work). Kestrel's slurm.conf
  sets `max_switch_wait`, `bf_continue` and `sched_min_interval`; `defer`
  and `bf_continue` are never read by the simulator (L2, B3). So the
  baseline is unaffected; sites that don't set these now get SLURM's
  behaviour. The stale "ARCHER2 defaults" comment is replaced.
- **CF3:** slurm.conf is read by a new shared module,
  `scheduler/slurm_conf.py` (`read_slurm_conf`), used by both `config.py`
  and `data_reader.py`. It handles case-insensitive keys, `#` comments
  anywhere on a line (`\#` literal), backslash continuation lines and
  quoted values. Time-valued options (`PriorityCalcPeriod`,
  `PriorityMaxAge`, `PriorityDecayHalfLife`) are read as SLURM time
  strings and rounded up to whole minutes, as SLURM's `time_str2mins`
  does (`src/common/read_config.c`). A plain number now means minutes, as
  in SLURM; before, `PriorityMaxAge=1440` was read as 1,440 days. Other
  values are integers when they parse as one and strings otherwise
  (`int()` used to crash).

**R7 is kept on purpose.** The old parser stripped the *characters* of
`SchedulerParameters=` from the first entry (`str.lstrip`), so Kestrel's
`default_queue_depth=10750` became `fault_queue_depth` and the sim used
100. The new reader would have fixed this, and the first config comparison
showed it (`default_queue_depth` 100 → 10750). But R7 changes the schedule
(20% of starts move, audit 3b), so it is its own tier-2 PR (#27). A marked
one-line shim in `read_slurm_conf_params` reproduces the old behaviour
until then; #27 removes it.

### DR9: slurm.conf nodes and partitions

`get_node_and_partition_data_from_slurm_conf` now works from the shared
reader:

- `Features=` on NodeName lines is read (the regex looked for `feature=`,
  which `Features=` doesn't contain); `Feature=` is accepted too;
- `NodeName=DEFAULT` and `PartitionName=DEFAULT` lines set defaults for
  the lines that follow, as in SLURM (before, `DEFAULT` was expanded as a
  node name);
- NodeSet is the union of its `Feature=` filter and its `Nodes=` list
  (only the feature filter was read);
- a partition's `Nodes=` may mix hostlists, NodeSet names and `ALL` (only
  a whole-value NodeSet name or a hostlist worked). A partition without
  `Nodes=` has no nodes instead of raising `IndexError`;
- option matching is by key, so `AllowQOS=` can no longer be mistaken for
  `QOS=`, which the old substring regex allowed;
- continuation lines and inline comments are handled by the reader.

**Partition without `QOS=`.** It used to get QOS `normal` as its
partition QOS. SLURM gives it none, and the job's own QOS limits apply.
The simulator enforces only one QOS per job, the partition's (Q7, now
#46), so a partition without a QOS now uses the job's QOS for
limits: `qos_name` is None, and `Queue` falls back to `job_row.QOS`. The
results column `partition_qos` then shows the job's QOS. The old
behaviour applied `normal`'s limits to every job in such a partition,
whatever its QOS. All Kestrel partitions set `QOS=`.

## New findings recorded during this work

- **Q13 (wrong-result, latent; for #18).** `Dependency.__init__` keeps
  only the last condition of a multi-condition dependency
  (`afterok:1?afterok:2`, or `afterok:1,afterany:2`): each condition
  overwrites `self.conditions`. Its docstring assumes one condition per
  job. The Kestrel trace's 54,648 dependencies all have a single condition
  (multiple job IDs in one condition, `afterok:1:2`, are fine), so no
  baseline effect. Found while writing the Q4 test, which puts the array
  condition last for this reason.
- **DR8b (wrong-result, latent).** Array ranges in unexpanded array rows
  were end-exclusive. Fixed here (above).
- **CF2 addition.** `sched_min_interval` default differed from SLURM's.
  Fixed here (above).

## Verification

1. **Parser outputs on the full Kestrel inputs, before vs after**
   (scratch probe, not committed). It ran `get_sbatch_cli_arg` for all five
   options on every submit line (4.2M rows), `timelimit_str_to_timedelta`
   on every time limit, `get_config` on the baseline config, and the
   node/partition parse:
   - dependency, begin, exclude: identical;
   - reservation: 4 rows differ, nodelist: 3 rows differ, all submitted
     months before the baseline window. In each, the new value is what
     SLURM would read. All seven are salloc lines. In the reservation
     rows, `--reservation` comes after the command word, so it belongs to
     the inner command, not salloc. The nodelist rows repeat `-w`, and the
     last value wins;
   - time limits: identical;
   - config: identical except `defer` (True → False, unread), once the R7
     shim was in;
   - nodes, partitions, weights: identical values and key order.
2. **Baseline:** `configs/kestrel_baseline_conf.yaml` (2024-09-01 →
   09-04) on this branch vs `results/baseline_5808717.pkl` (master; no
   `scheduler/` change between 5808717 and ff14517), with
   `scripts/compare_results.py`: **IDENTICAL**, 39,620 rows × 37 columns.
   Run twice: once from the working tree, once from a clean worktree of
   the branch head (2f4849d, code unchanged since).
3. **Tests:** `python -m pytest`: 62 passed. The partition-QOS test was
   checked against the old behaviour (partition QOS forced back to
   `normal`): it fails there.

## Follow-ups

- #27 (R7): remove the shim in `config.read_slurm_conf_params`.
- #29 (R8): add the upper bound on loaded node events once the sim stops
  at `sim_end`.
- #18: Q13 (multi-condition dependencies).
- #46 (Q7, opened after the #15 review on 2026-12-11): SLURM resolves
  each limit separately, taking the first definition in the order
  partition QOS, job QOS, user association, account associations, root,
  partition (`resource_limits.shtml`; `OverPartQOS` swaps the first
  two). The sim enforces one QOS per job, so a job-QOS limit the
  partition QOS doesn't set is ignored. Non-binding on Kestrel. Planned
  after #18.
- #22: record the dump time in the dump scripts and use it for open node
  events (above).
