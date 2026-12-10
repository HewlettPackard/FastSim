# Trace-Only Input: Running FastSim from a Job Trace + slurm.conf

- **Date:** 2026-12-10 10:04 (records work done 2026-07-06 → 2026-11-12)
- **Status:** Complete — merged to `master` as `1ed2509` (PR #5, closes #4)
- **Scope:** Input path — `scheduler/config.py`, `scheduler/data_reader.py`,
  `scheduler/fairshare.py`, `scheduler/controller.py`, `scripts/`,
  `configs/trace_only_conf.yaml`, README "Input Data"

## Background

Before this work, FastSim required seven SLURM inputs: the job trace
(`sacct`), `slurm.conf`, associations (`sacctmgr show association`), QOS
(`sacctmgr list qos`), node events (`sacctmgr show events`), and current and
historic reservations (`sinfo --reservation`, `sreport reservation`). Most of
these need privileged access on a live cluster. Most researchers have only a
**historical job trace** (typically from a site job-history database, not a
live `sacct -a`) and can usually obtain the site's **`slurm.conf`**.

The goal was to make those two inputs sufficient to run the simulator, while
keeping every other dump usable — and behavior byte-for-byte unchanged — when
it is provided.

The work was first framed as a broader "jobs-data input" feature (integration
branch `feature/jobs-data-input`; see
`dev/202607062252-determinism-check.md`, whose "Next steps" describe that
plan). It was narrowed to trace-only input in issue #4. The output-format
item that was deferred "into the jobs-data input design" (from #2) did not
come along with that narrowing; it is now tracked separately in #8.

## Design

### Required vs. optional inputs

Mandatory config fields shrank to `job_dump`, `slurm_conf`,
`considered_partitions`, `sim_start`, `sim_end` (`config.py`,
`mandatory_fields`). The five other dump paths default to `None`;
`impromptu_reservation_names` defaults to `[]` and `system` to `"default"`, so
the config namedtuple always carries these attributes and downstream code
never has to check for their existence.

Each optional dump is independent: provide any subset, and only the missing
ones are synthesized. The example config is `configs/trace_only_conf.yaml`.

### What is synthesized for each missing dump

| Missing input | Behavior | Where |
|---|---|---|
| `assocs_dump` | Flat fairshare tree built from the trace: root → one account per unique `Account` → one user per unique `(User, Account)` pair, all with **`Shares=1`**. `Partition` unset, so each user association covers all partitions (matches how `FairTree` expands partitionless associations). No `MaxJobs`/`MaxSubmit`, so no association limits. | `SlurmDataReader.synthesize_assocs`; `FairTree._load_tree_slurm` accepts a path or a prepared DataFrame |
| `qos_dump` | One QOS entry per name referenced by the trace, by `QOS=` on partitions in `slurm.conf`, and `normal` (the partition default). Equal priority (`prio=1`), all limits `None`: QOS affects neither priority ordering nor holds. | `SlurmDataReader.get_qos(referenced_qos_names)`; the controller computes the name set |
| `node_events_dump` | Empty events frame: no down/drain events are simulated. | `get_node_events` |
| `resv_dump_current` / `resv_dump_historic` | Each independently optional; with neither, no reservations. Jobs that requested a reservation have that request cleared by the existing `Queue._clean_reservations` path and run as normal jobs (marked `ignore_in_eval`). | `get_reservations`, `Queue._clean_reservations` |

**Why identical shares:** real allocation awards (the `Shares` values) are
generally not visible to non-admin users, so there is no defensible
non-uniform value to synthesize. With identical shares, fairshare priority
reflects only each association's accumulated usage. Where real shares *can* be
obtained without admin rights, `slurm_dump_user.sh` recovers them from
`sshare` (see below), so the synthesized tree is a fallback, not the only
option.

### Job-trace column tolerance

Traces from job-history databases often lack columns a full `sacct` dump has.
`get_cleaned_job_df` now:

- **Requires** 11 columns and raises a `ValueError` naming any that are
  missing: `JobID, Submit, Start, End, State, Partition, User, Account,
  ReqNodes, AllocNodes, Timelimit`.
- **Defaults** the optional ones: `QOS` → `"normal"` (also fills NaN values);
  `ConsumedEnergyRaw` → NaN, which triggers the existing zero-power fallback;
  `JobName`, `Reason` → `None`. `SubmitLine` was already optional and is
  handled separately.

## Findings: collecting inputs without admin access

These came out of writing `scripts/check_dump_access.sh` and
`scripts/slurm_dump_user.sh` and are the main things to know when gathering
data at a new site.

- **`sacctmgr show association` is often restricted to the caller's own rows**
  (`PrivateData=users`), but **`sshare -a` exposes the full fairshare tree**,
  including real shares. `sshare -aP --format=Account,User,RawShares`
  indents the `Account` field by one leading space per tree depth;
  `slurm_dump_user.sh` counts that indentation in `awk` to recover
  `ParentName` and writes a file in the `sacctmgr_assocs.csv` format
  (`Account|User|ParentName|Partition|Shares`). Verified: the converted file
  loads through `FairTree` with the nested hierarchy and shares intact.
- **`sacct -a` is typically restricted** (`PrivateData=jobs`): a normal user
  sees only their own jobs. A full trace has to come from a site job-history
  database, so neither script collects the job trace.
- **QOS, reservations and node events are often readable**, but visibility
  depends on site `PrivateData` settings. An empty result is ambiguous: it can
  mean "none in the window" or "not visible", which is why the probe reports
  `UNKNOWN` rather than `DENIED` for those.
- **Window-scoped vs. snapshot data:** node events and historic reservations
  are queried over a time window (`--start`/`--end`, default the last 90
  days); QOS, current reservations, associations and `slurm.conf` are
  point-in-time snapshots of the cluster *now*, which may differ from the
  configuration in effect during the trace's window.

### The two scripts

- **`check_dump_access.sh`** — cheap, read-only probes over yesterday's
  window. Prints one row per input with its config key and a status
  (`OK` / `PARTIAL` / `DENIED` / `UNKNOWN` / `MISSING`), so a user knows what
  to provide and what to let FastSim synthesize.
- **`slurm_dump_user.sh`** — collects everything a normal account can
  typically read. Options: `--start`/`--end`, `--outdir`, `--slurm-conf`,
  `--include` (subset), `--dry-run` (print the exact commands), `--help`
  (documents window vs. snapshot and the config key for each output). An
  item that fails (restricted access) is **skipped with a warning** instead of
  aborting the run, because partial data is still useful: any missing input
  is synthesized.

## Incidental bugs found by minimal configs

A trace-only config relies on built-in defaults far more than the existing
site configs did, which exposed latent bugs:

- **`hpe_restrictlong_sliding_reservations` defaulted to `"const"`**, which
  falls into the branch that treats the value as a *file path* → crash for any
  config that did not override it. Every config in the repo set it explicitly,
  so it never surfaced. Default is now `""` (disabled).
- **`initialize`, `max_switch_nodes`, `Pdefault` had no defaults** but are
  read unconditionally (e.g. `max_switch_nodes` in `_sched_main`). Defaults now
  match the values used across the example configs.
- **`df_jobs.Elapsed = df_jobs.End - df_jobs.Start`** — pandas attribute
  assignment cannot *create* a column, so this failed when a trace lacked
  `Elapsed`. Changed to bracket assignment; identical behavior for full dumps.

## Verification

All runs used a local baseline config (gitignored, per CONTRIBUTING.md §4) on
a 3-day Kestrel window, 2024-09-01 → 2024-09-04 — the same window used in the
determinism check. Results as recorded in PR #5:

| Mode | Inputs | Result |
|---|---|---|
| **Full dumps (regression)** | all seven | **Identical to the pre-feature baseline** via `scripts/compare_results.py`: 39,620 jobs × 37 columns, every value matches |
| Trace-only | real trace + `slurm.conf` only | Completes end-to-end; 39,582 jobs; mean simulated wait 5.36 hr |
| Partial | real node events + QOS; synthesized assocs; no reservations | Completes; 39,592 jobs; 4.89 hr |
| Stripped trace | trace reduced to the 11 required columns | Completes; 39,582 jobs; 5.00 hr |

- The full-dump regression is the key result: the input refactor did not
  change behavior when all data is present.
- Aggregate behavior across the reduced modes stays within ~10% of the
  full-dump run on this window.
- **Job-count differences** come from job-cleaning steps that depend on
  `SubmitLine`, which minimal traces don't carry — not from scheduling.

## Limitations

- Trace-only runs reproduce the *shape* of a site's scheduling, not its actual
  prioritization: synthesized fairshare (identical shares) and QOS (equal
  priority, no limits) remove real prioritization and hold inputs. Partition
  priorities from `slurm.conf` are still applied.
- With no reservation dumps, jobs that ran in reservations are scheduled as
  normal jobs and excluded from evaluation (`ignore_in_eval`).
- With no node events, nodes never go down or drain.
- Snapshot inputs collected today may not match the configuration in effect
  during a historical trace window (see Findings).

## Process notes

- Development ran on `feat/trace-only-input-4`, branched from the integration
  branch `feature/jobs-data-input` (which carried CONTRIBUTING.md, the
  determinism note, and the #3 cleanup). On 2026-11-12 the integration branch
  was fast-forwarded onto `master`, PR #5 was retargeted to `master` and
  squash-merged, and the integration branch was deleted. `master` is now the
  only long-lived branch.
- Because #3 merged into a non-default branch, its `Closes #2` did not fire;
  #2 was closed manually. The unticked output-format checkbox in #2 is what
  became #8.
- The same PR renamed `CLAUDE.md` → `AGENTS.md`.

## Next steps

- **Output format (#8):** results pickles still embed live `JobState` and
  `Dependency` objects, so loading them requires `scheduler/` importable. Needs
  a design agreed on the issue before coding.
- Re-verify trace-only mode against a second site or window; so far it has
  been run on one 3-day Kestrel window.

## References

- Issue #4 (design), PR #5 (implementation and verification), squash commit
  `1ed2509`
- Issue #8 (output format), issue #2 / PR #3 (pre-feature cleanup)
- `dev/202607062252-determinism-check.md` (baseline and comparison method)
- `configs/trace_only_conf.yaml`, README "Input Data"
- `scripts/check_dump_access.sh`, `scripts/slurm_dump_user.sh`,
  `scripts/compare_results.py`
