# SLURM's job size factor over the whole cluster (R5, #32)

- **Date:** 2026-12-31 14:19
- **Status:** Done (branch `fix/job-size-factor-32`).
- **Scope:** Issue #32, finding R5 of the audit
  (`dev/202612101234-codebase-audit.md`, Phase 3a.5, and the Phase 4.1
  "R5 job-size formula" row). Tier 2. Closes #32. Plan agreed in chat on
  2026-12-31; design comment posted on #32 (a fidelity change).

## Summary

The job size term was `min(nodes / 256, 1) × (PriorityWeightJobSize //
simulated nodes)`. With Kestrel's weight of 221,771,700 and 2,314
simulated nodes it never exceeded 95,839 points: 374 for a 1-node job,
against weights of 30.6M (age), 38.2M (partition), 76.5M (QOS) and 397.7M
(fairshare). The 256 was a literal that matched `max_switch_nodes` and was
not tied to SLURM.

It is now SLURM 24.05's factor. It takes the job's nodes and CPUs as
shares of every node and every effective CPU in slurm.conf, including the
nodes of partitions the sim leaves out: 2,452 nodes and 257,936 CPUs at
Kestrel. A 1-node job now gets 89.9k points, a 16-node job 1.44M and a
256-node job 23.0M. One node is worth about an hour of age.
`PriorityFavorSmall` and `PriorityFlags=SMALL_RELATIVE_TO_TIME` are read
and modelled, so a site that sets them gets SLURM's factor rather than the
default one.

It is a large change on the no-plug-in baseline: 89% of starts move
(median 14 min). The mean wait falls 5.181 → 5.131 h, but the median
rises 0.551 → 0.875 h. On the power baseline 67% of starts move, mostly
by about a minute, and the waits barely change.

## SLURM

SLURM 24.05.3 (tag `slurm-24-05-3-1`).

**The factor** (`src/plugins/priority/multifactor/priority_multifactor.c:2114-2182`).
It is computed only when `PriorityWeightJobSize`, the node count and the
cluster's CPUs are all non-zero.
`node_count = active_node_record_count` and `cluster_cpus` are file-level
globals. The job's `cpu_cnt` is `total_cpus`, else `details->max_cpus`,
else `details->min_cpus`. `min_nodes` is `details->min_nodes`. The factor
is then clipped to [0, 1]:

| Settings | Factor |
|---|---|
| default ("favor large") | `(min_nodes / node_count + cpu_cnt / cluster_cpus) / 2` (the node term alone if `cpu_cnt` is 0) |
| `PriorityFavorSmall=YES` | `((node_count − min_nodes) / node_count + (cluster_cpus − cpu_cnt) / cluster_cpus) / 2` (node term 0 if `min_nodes ≥ node_count`) |
| `PriorityFlags=SMALL_RELATIVE_TO_TIME` | `max(min_nodes · cluster_cpus / node_count, cpu_cnt) / time_limit / cluster_cpus`; with FavorSmall, `1 −` that |

`time_limit` is the job's limit in minutes, or the partition's MaxTime.
The code has a FIXME saying the factor should use TRES billing. 24.05 does
not.

**The totals.**
- `active_node_record_count` counts every node record created from
  slurm.conf (`src/common/node_conf.c:92`, incremented at `:896` and
  `:982`). That covers every NodeName line, whatever partition (if any)
  the node is in.
- `cluster_cpus` is summed over the same nodes, using each node's
  `cpus_efctv` (`src/slurmctld/controller.c:2658-2669`).
- `cpus_efctv = cpus − core_spec_cnt × tpc` (`node_conf.c:826`).
- A node's `cpus` come from its NodeName line (`src/common/read_config.c`,
  `_parse_nodename`, `:777-893`):
  - `CPUs=`, or `Procs=`.
  - When neither is given, Sockets × CoresPerSocket × ThreadsPerCore.
  - Sockets defaults to Boards × SocketsPerBoard. Failing that, it is
    inferred from CPUs / (CoresPerSocket × ThreadsPerCore) when that
    divides exactly. Failing that, it is Boards.
  - A `CPUs=` that is none of Sockets, Sockets × CoresPerSocket or the
    full product is reset to the full product.
  - A CoreSpecCount of at least Sockets × CoresPerSocket is reset to 1.
    `CoreSpecCount` together with `CpuSpecList` is reset to 0.

**The job's CPU count for a whole-node job.** Every partition the
sim covers is `OverSubscribe=EXCLUSIVE`.
- At submit, `job_allocate` (`job_mgr.c:4167-4185`) runs a test-only node
  selection for a batch job (`allocate == 0`).
- `_resolve_shared_status` (`node_scheduler.c:809-812`) marks a job in an
  exclusive partition `WHOLE_NODE_REQUIRED`.
- When the test succeeds, `_job_test` (`select/cons_tres/job_test.c:1963-1976`)
  sets `total_cpus` to the sum of `cpus_efctv` over the nodes it picked.
  It then returns before allocating (`:2014`: "We needed to get to here to
  have an accurate total_cpus").
- The submit-time priority (`set_job_prio`, `job_mgr.c:4081`) is set
  before that test. From the next recalculation (every
  `PriorityCalcPeriod`, 5 min at Kestrel), the factor uses whole-node CPUs.

I read this in the source. The data can't confirm it: the trace has no CPU
column.

**At Kestrel:**
- `PriorityFlags=MAX_TRES` is the only flag, and `PriorityFavorSmall`
  isn't set, so the default branch applies.
- The cluster has 2,452 nodes: 2,304 + 10 with 104 CPUs, 132 with 128
  and 6 with 64.
- Its 257,936 CPUs include no specialized cores.
- All 2,314 simulated nodes have 104 CPUs.

## Size on the baselines

On master (fa41bfe):

| Nodes | Size term now | SLURM |
|---|---|---|
| 1 | 374 | 89,932 |
| 2 | 749 | 179,864 |
| 16 | 5,990 | 1,438,910 |
| 64 | 23,960 | 5,755,640 |
| 256 | 95,839 | 23,022,561 |

Age is worth 30,589,200 / 14 days ≈ 91,000 points an hour. So a node of
size is worth about an hour of waiting. A 16-node job outranks an
otherwise equal 1-node job that has waited 15 h longer.

Job sizes on the baseline (original rows): 97.6% are 1 node, 99.5% are at
most 4, 3 jobs are 128 nodes or more, and the largest is 256. Every 1-node
job gets the same 89.9k, so the change reorders jobs of different sizes
only.

**Order probe.** On master's run, at every queue sort, the probe re-sorted
the queue with SLURM's size term and compared the two orders
(`r5_probe.py` in the session scratchpad: it wraps
`MFPrioritySorter.sort` and replaces only the size term). It counts
whether any job's position differs, whether the top job differs, and the
share of jobs whose position differs.

| | Sorts (≥ 2 jobs) | Order differs | Top job differs | Top-10 set differs | Mean share of jobs moved | Median queue |
|---|---|---|---|---|---|---|
| No plug-in | 5,437 | 1,986 (37%) | 347 | 294 | 1.7% | 2,023 |
| Power plug-in | 6,258 | 1,574 (25%) | 34 | 45 | 1.5% | 1,418 |

The power factor (764.7M) outweighs the size term, so the top of the
queue changes far less with the plug-in.

## The fix

- **`data_reader.py`:**
  - `node_effective_cpus(options)` follows SLURM's rules above.
  - `SlurmDataReader.get_node_cpus()` returns `{node: effective CPUs}` for
    every NodeName line, not only the nodes of the simulated partitions.
  - `CpuSpecList` is not modelled. It needs SLURM's CPU-to-core bitmap
    conversion, and Kestrel doesn't use it. It is ignored with a warning,
    and a `CoreSpecCount` beside it is dropped, as SLURM drops it.
- **`partition.py`:** each partition gets `cpus_per_node`, the mean
  effective CPUs over its nodes, set by `Partitions` from `get_node_cpus`.
- **`priority_sorters.py`:**
  - `job_size_factor(...)` is SLURM's three branches, in floating point
    as in SLURM's C. A zero time limit gives infinity, which clips to 1
    (0 when favouring small jobs).
  - The sorter takes `node_count` and `cluster_cpus` in place of
    `total_nodes`, and keeps `PriorityWeightJobSize` undivided. The
    `// total_nodes`, the 256 literal and the note about integer
    arithmetic go.
  - `_size_priority` and the inline sort key both call `_size_factor`, so
    they stay bit for bit equal (`tests/test_speedups.py`).
  - A job's CPUs are `nodes × partition.cpus_per_node`. The sim allocates
    whole nodes, so this is SLURM's whole-node count.
  - For `SMALL_RELATIVE_TO_TIME`, the time limit is the job's `reqtime`
    rounded up to whole minutes.
- **`controller.py`:** passes the totals from `get_node_cpus()`,
  `PriorityFavorSmall`, and whether `PriorityFlags` contains
  `SMALL_RELATIVE_TO_TIME`. The match ignores case, as SLURM's does.
- **`config.py`:** reads `PriorityFavorSmall` (YAML bool or SLURM's
  boolean words YES/NO/TRUE/FALSE/UP/DOWN/1/0; anything else is an error)
  and `PriorityFlags` (a string). The other flags are still not modelled
  (P2, #33).
- **`slurm_conf.py`:** `definition_options["nodename"]` gains the CPU
  options, so `scripts/anonymise_dump.py` keeps them. `PriorityFavorSmall`
  and `PriorityFlags` are kept as top-level options, since they are now
  in `defaults`.

**Divergences left, all small at Kestrel:**
- SLURM's submit-time priority uses the requested CPUs, for up to one
  `PriorityCalcPeriod`. The sim uses whole-node CPUs from submit. This is
  part of the recalculation cadence (#55): the sim recomputes every factor
  at every sort.
- A partition with mixed nodes uses its mean CPUs per node. SLURM's test
  uses the CPUs of the nodes it picked. Every Kestrel partition the sim
  covers is uniform.
- `CpuSpecList` is ignored (above).
- The factor is still on nodes and CPUs, not TRES billing, as in 24.05.

## Verification

**Tests:** new `tests/test_job_size_factor.py` (11 tests).
- **Node CPUs from SLURM's rules:** `CPUs=`, `Procs=`, the socket product,
  Boards × SocketsPerBoard, the inferred and reset cases, and
  CoreSpecCount. `CpuSpecList` warns.
- **The totals:** they count nodes in no partition and DEFAULT lines.
- **The controller passes slurm.conf's totals:** 9 nodes and 64 CPUs,
  where the sim simulates 4.
- **Each branch's value**, including the clips and the zero time limit.
- **No 256 cap:** 512 nodes give twice 256 nodes' term. The 1- and
  256-node values match the table above.
- **`PriorityFavorSmall` and `PriorityFlags` are read from slurm.conf**
  (case-insensitive flag). A non-boolean FavorSmall is an error.
- **End to end, on 4 nodes:** a 3-node job outranks a 2-node job that
  waited 29 minutes longer, and with FavorSmall the smaller job wins.

Both end-to-end tests fail on master's code: the older job starts first,
at 01:04:59, while the other starts at 02:04:59. The others fail to import
there.

**Other tests:**
- `tests/test_speedups.py`: the bit-for-bit sort-key test now uses random
  CPUs per node and time limits, and both flags.
- `tests/test_dump_scripts.py`: the anonymiser keeps `CPUs=`, and
  `get_node_cpus` is equal on the raw and anonymised slurm.conf.
- pytest: 314 passed + 1 xfail (#49).

**Nothing else changed.** With `PriorityWeightJobSize: 0` in the YAML, so
that the size factor is off, master and the branch give IDENTICAL results
(`compare_results.py`, no plug-in config).

**Delta** (`scripts/delta_report.py`, 2024-09-01 to 2024-09-04, against
the fa41bfe baselines):

| | No plug-in | Power plug-in |
|---|---|---|
| Starts moved | 35,335 of 39,583 (10,344 earlier) | 26,460 of 39,588 (7,911 earlier) |
| Size of the moves: median / p95 / max | 14m12s / 3h33m / 20h26m | 1m15s / 24m32s / 7h45m |
| Mean wait, original rows (h) | 5.181 → 5.131 | 4.639 → 4.631 |
| Median wait (h) | 0.551 → 0.875 | 0.385 → 0.388 |
| p95 wait (h) | 36.361 → 34.540 | 34.537 → 34.538 |
| `resub_*` rows | 77 → 54 | 52 → 55 |
| Window: not started | 15 → 16 | 44 → 44 |
| Window: mean wait (h) | 1.287 → 1.265 | 0.840 → 0.823 |
| Window: median wait (h) | 0.420 → 0.734 | 0.265 → 0.275 |
| Window: mean bsld (started) | 1.677 → 1.554 | 1.304 → 1.285 |
| Queued at start: mean wait (h) | 28.956 → 28.717 | 27.605 → 27.646 |
| Multi-rack placements | 2 → 2 | 1 → 1 |

Mean wait by job size (original rows that started, hours; baseline →
candidate; `nodes` is the count after any node-down shrink, which
differs between the runs for 26 jobs):

| Nodes | Jobs | No plug-in | Power plug-in |
|---|---|---|---|
| 1 | 38,630 | 5.266 → 5.214 | 4.739 → 4.731 |
| 2-4 | 745-748 | 1.934 → 1.995 | 0.507 → 0.505 |
| 5-16 | 176 | 0.429 → 0.520 | 0.416 → 0.429 |
| > 16 | 29 | 4.375 → 3.740 | 2.889 → 2.893 |

Without the plug-in, the change moves starts from the first minute (the
first moved start is at 00:00:16 on day 1). The median per-job change is 0
for every multi-node size class. Among multi-node jobs, though, 448 start
later and 200 earlier, adding 40.7 job-hours of waiting in all. Only the
jobs over 16 nodes gain on average.

**Why a factor that favours large jobs doesn't help most of them: not
pinned.** I first guessed that more main passes would now stop at a
multi-node job that can't start, withholding the rest of its partition
(`partitions_failed`, which matches SLURM; audit 4.1). A probe
(`r5_stops.py`: counts the main pass's `NOT-ENOUGH-NODES-NOW` and
`WAITING-FOR-NODES-IN-PARTITION` skips by job size) refutes that:

| No plug-in | master | branch |
|---|---|---|
| Main-pass stops at a multi-node job | 27,499 | 25,646 |
| Main-pass stops at a 1-node job | 65,222 | 68,279 |
| Jobs withheld behind a stop | 49.6M | 47.7M |
| Main-pass starts | 6,439 | 4,347 |
| Backfill starts | 33,220 | 35,289 |
| Nodes running (time-weighted mean) | 2,130.4 | 2,139.4 |
| Nodes planned for backfill reservations | 27.1 | 15.4 |
| Nodes idle | 121.7 | 124.4 |

What is measured:
- A third of the main pass's starts move to backfill.
- Fewer nodes are held for planned starts.
- About 9 more nodes run on average (+0.4%).

That fits the lower mean wait and bounded slowdown. Why the median
1-node wait rises by 20 minutes, and why most multi-node jobs start a
little later, is knock-on that I haven't traced.

**Harness** (`scripts/run_with_invariants.py`, both configs): only the
known R2 FAIL (reservation jobs on nodes outside their partition, #41).
Both harness runs are IDENTICAL to the candidate runs.

**Run time:** 254 s and 246 s, at a machine load of about 30, in line with
master's runs. Not timed interleaved; the factor is a few float
operations per job per sort.

**New baselines:** `results/baseline_<merge sha>.pkl` and
`results/baseline_power_<merge sha>.pkl`, from the branch's runs.

## Next

- #32 is done with this PR. The tier-2 order continues with #34 (B1, B5,
  B6).
- The cadence (#55) will also cover the submit-time CPU count above.
