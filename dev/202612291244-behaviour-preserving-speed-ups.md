# Behaviour-preserving speed-ups (#24)

- **Date:** 2026-12-29 12:44
- **Status:** Done (tier 1). Every change leaves both Kestrel baselines
  byte-identical, and the run logs too (see Verification).
- **Scope:** Issue #24: main-loop bookkeeping, per-step I/O, P3, B9, Q12,
  MS3, F7, PT2, DR10, PL2, RS2, and DR4's upper bound. B8 moved to #34
  (decided 2026-12-29). Findings are in
  `dev/202612101234-codebase-audit.md` (Phase 1: profile, and the finding
  tables).

## Summary

A 3-day Kestrel run takes about **16% less wall-clock time**: 248 s → 207 s
without the plug-in and 240 s → 202 s with the power plug-in (medians of
three interleaved runs; see Timings). The gains come from the main-loop
bookkeeping, the sort key and the init cost. B8 (backfill, about 30% of
the profile) is the largest item left and is in #34.

| Item | Before | Now |
|---|---|---|
| Main-loop bookkeeping | Every step built `planned_nodes` and `idle_nodes` as sets over every node, only to print two counts (status line and sreport log). | `Partitions.free_node_count` is kept up to date by `Node` when its `free` flag changes (`free` is now a property). Each step filters only the planned set, and idle is the free count minus the planned nodes still free. |
| Per-step I/O | The status line, sreport line and power-log row are written, and the logs flushed, every step. | Unchanged (below). |
| P3 | `sort()`'s key called one function per factor per job and summed the list. | The key computes the same terms inline, in the same order and types, and the fairshare term once per association per sort. |
| B9, Q12 (lists) | `_backfill` removed each started job with `list.remove`, which scans from the front and calls `Job.__eq__` on every job it passes. | `remove_job` searches from the end, by identity. |
| MS3 | — | Measured; nothing worth changing (below). |
| Q12 (init) | `Queue.__init__` built its jobs with `iterrows`. | `itertuples`. |
| F7 | `_load_tree_slurm` filtered the whole association DataFrame per account (and per parent). | One pass groups the rows by parent and, for user rows, by account. |
| PT2 | `Partition.add_node` re-sorted the partition's nodes on every add. | `Partitions.__init__` sorts each partition's nodes once. |
| DR10 | `gather_node_data_from_events_resv_and_conf` filtered the events and reservations per node. | One pass over each groups the rows by node. Also: `get_cleaned_job_df`'s row-wise `DataFrame.apply` columns, and the active-user set, now go over the columns directly. |
| PL2 | `compute_wait_event_df` built a dict per node of every job with `iterrows`. | Repeats the row positions with `np.repeat`, keeping only `submit` and `start`. |
| RS2 | `_sched_reservations` kept looping with `continue` once `sched_depth` was used up. | `break`. |
| DR4 (upper bound) | Node events after `sim_end` are loaded. | Unchanged (below). |

New finding: the dependency re-test every step (4.2% of runtime), now
issue #62.

## Profile before

cProfile of the no-plug-in baseline at 551e33d (442 s under the profiler;
read shares, not absolute times). Its results are identical to
`baseline_551e33d.pkl`.

| Area | Share | Item |
|---|---|---|
| Backfill (`_get_backfill_jobs` + `_prep_bf_map`) | 31% | B8 (#34) |
| Priority sort, 13.2M key calls over 5,450 sorts (about 2,400 jobs a sort) | 13% | P3 |
| Main-loop node sets: 96M generator calls, 644M `Node.__hash__` | ~10% | bookkeeping |
| Startup (`Controller.__init__`) | 11% | Q12, F7, PT2, DR10 |
| `list.remove`: 79.6M `Job.__eq__` calls, all from `_backfill` | 3.4% | B9 |
| Dependency re-test (`_check_dependencies`, 13.9M `can_release`) | 4.2% | new, #62 |
| Per-step I/O: sreport `logging` 1.1%, flushes 0.6%, status `print` ~0% (stdout to a file) | ~1.7% | I/O |

Startup split (profiled seconds): `get_cleaned_job_df` 28.7 (of which
`read_csv` 7.8, row-wise `DataFrame.apply` 7.8, `Series.apply` 6.6),
`Queue.__init__` 10.4 (almost all `iterrows` row attribute access),
`get_nodes_partitions` 5.3 (the per-node filters 3.1), `Partitions` 2.0
(`add_node`'s re-sort), `active_usrs` 1.5, the fairshare tree 1.0.

## Main-loop bookkeeping

`run_sim` printed, every step:

```
planned_nodes = {node in planned_nodes if node.free}
idle_nodes    = {node in all nodes if node.free and node not in planned_nodes}
```

and wrote `len()` of both to the status line and the sreport log; nothing
else reads `idle_nodes`. Since the planned set (after its filter) holds
only free nodes, `len(idle_nodes)` is the number of free nodes minus
`len(planned_nodes)`. `Node.free` is now a property whose setter adjusts
`Partitions.free_node_count` when the value changes; every write to `free`
was already inside `Node`'s methods (`set_reserved`, `set_unreserved`,
`set_down`, `set_up`, `set_free`, `set_busy` and `__init__`), so nothing
else changes. Reads of `free` are rare outside the deleted line (the
hourly status table, `scripts/run_with_invariants.py`), so the property
costs nothing measurable. The planned set is still filtered every step:
it is small (tens of nodes on Kestrel).

A node made on its own (`owner=None`) keeps no count; every node in a run
is made by `Partitions`.

## Per-step I/O: unchanged

With stdout redirected, the per-step status `print` costs almost nothing
(174,944 calls, 0.03% under the profiler); the sreport line through
`logging` is 1.1% and the two flushes (sreport handler and power log) 0.6%.
The power log is flushed every step on purpose (#20), so it survives a
crash and can be tailed during a run, and the sreport log likewise. That
is worth more than 1–2%, so it stays (decided 2026-12-29). The status line
writes about 20 MB of `\r` lines to stdout over the 3-day run; printing it
less often would only show in a terminal, and was not asked for.

## P3: the sort key

The old key:

```python
key=lambda job: (tier(job), sum([f(job) for f in self.priority_factors]), time - job.submit, job.uniq_id)
```

The fairshare, partition and QOS terms are constant within a sort, but
caching alone saves little: the cost is the Python call per factor per
job. `_sort_key()` builds, once per sort, a key that computes the enabled
terms inline. Bit-for-bit equality needs care:

- Python 3.12's `sum()` of floats is compensated (Neumaier), and it starts
  in an integer fast path, so the result depends on the terms' order and
  types (`min(x, 1)` returns the int `1` when the factor is capped). The key
  builds the same list, in the same order (size, age, fairshare, partition,
  QOS, site), with the same expressions, and sums it with `sum()`.
- A factor is enabled under the same condition as before: membership in
  `priority_factors`, which `__init__` fills from the configured weights
  (the size factor is enabled by the configured weight, even when
  `size_weight // total_nodes` is 0).
- The fairshare term is cached per association within one sort; nothing
  changes `fairshare_factor` during a sort. The partition and QOS terms are
  computed inline, not cached: `Partition` and `QOS` hash in Python, so a
  dict lookup costs more than the multiplication.

The factor methods stay as the definition of each factor; a test checks
the key against them for all 64 combinations of enabled factors, with and
without partition tiers, on random jobs (values, types and order). A
mutation check (swapping the partition and QOS terms) fails that test, so
the order really matters. Micro-benchmark (2,400 jobs, Kestrel's five
factors): 2.63 ms → 2.08 ms per sort.

## B9: removing backfilled jobs

`list.remove(job)` compares from the front with `==`; `Job.__eq__` is a
Python method, so each removal called it for every job before the match:
79.6M calls for 33,256 removals, an average of 2,400 per removal, about the
average queue length. The jobs backfill starts are the high-priority ones
at the end of the queue. `job_queue.remove_job` searches from the end and
compares by identity. A job is in its queue once and no other job has its
`uniq_id`, so it removes the same element; a job not in the list still
raises `ValueError`. A one-pass rebuild per backfill pass was considered
and measured: rebuilding a 10,000-job list costs about the same as one
`list.remove` of its last job, so it would not have helped when a pass
starts one or two jobs.

## MS3: measured, not changed

The audit listed `_sched_main`'s scan of every free node per job and its
`list.remove` of the chosen nodes. The removals are negligible (7,812
calls, 98k `Node.__eq__` calls in the whole run). The scan stops as soon
as enough nodes are found; `_sched_main` is 6.1% in all, 2.7% in its own
code. A faster scan would need per-partition free-node lists kept in step
with every node change, which is B8's territory (#34).

## Init: Q12, F7, PT2, DR10

Each change keeps the values and their Python types: `iterrows` builds a
row `Series` (object dtype for these mixed frames) and the replacements
read the columns directly. They could differ in principle (an all-numeric
frame upcasts ints to floats under `iterrows`; `Series` iteration returns
Python scalars), so the whole init state was compared, not only the
results (see Verification).

- **Q12:** `Queue.__init__` uses `itertuples(index=False)`; the column
  names it reads are all valid identifiers.
- **F7:** `_load_tree_slurm` filtered `assoc_df` by `ParentName` for every
  tree node and by `Account` (user rows) for every account. One `iterrows`
  pass over the whole frame now files the rows (built from the same
  dtypes, so the same values as the filtered frames gave) by parent and,
  for rows with a user, by account, in DataFrame order. The filters'
  equality and the dict lookups agree on the values involved (names; a
  missing parent is NaN and matches neither).
- **PT2:** `add_node` appended and re-sorted the partition's list every
  time. `Partitions.__init__` (its only caller) sorts each list once after
  adding all nodes. The key `(weight, nid)` is unique, so the order is the
  same.
- **DR10:** one pass over `df_events` (and `df_resv`) files each row's
  fields by node, in DataFrame order, replacing a boolean filter plus
  `iterrows` per node (2,314 nodes). The merge and sort steps after it are
  unchanged.
- **`get_cleaned_job_df`:** six row-wise `DataFrame.apply` calls
  (`Nodes`, `ConsumedEnergyRaw`, `Power`, `TruePowerPerNode`, the
  supplementary `ReservationArg`, `Cancelled`) are list comprehensions over
  the zipped columns, wrapped in a `Series` with the frame's index. The
  expressions are the same. Two applies in branches the baseline never
  takes (no `SubmitLine` column; more than 25% energy anomalies) are left
  as they are, so every changed line is covered by the init compare.
- **`active_usrs`:** `sorted(set(df_jobs.User))`.

## PL2

`compute_wait_event_df` duplicated each job's row once per node by
`row.to_dict()` and rebuilt a DataFrame of every column, then used only
`submit` and `start`. It now takes those two columns and repeats the row
positions (`np.repeat`, with `int(nodes)` as before; positions, so a
repeated index label can't select extra rows). On both baseline pickles,
overall and by partition and QOS, the event frames are identical (values,
dtypes and CSV text); 1.6 s → under 0.1 s each.

## RS2

Once `num_sched_test_step >= sched_depth`, `_sched_reservations`'s inner
loop `continue`d through the rest of the reservation's queue. The only
statement before the check is `i_job -= 1`, which nothing reads after the
loop, so `break` gives the same state.

## DR4's upper bound: not changed

DR4 noted that 11,089 node events after `sim_end` are loaded for nothing.
They aren't always for nothing: the run goes on after `sim_end` until the
last job ends, and node events in that tail still take nodes down under
running jobs. Dropping them is not provably byte-identical, so they stay;
with DR10 they cost almost nothing to load.

## Tests

`tests/test_speedups.py` (new):

- the free-node count equals the number of free nodes after every step of
  a run where jobs start and end, a reservation starts and ends, and a node
  goes down under a job and comes back;
- the sreport log's idle column equals the old set computation at every
  step;
- the sort key equals the factor functions bit for bit, for every set of
  enabled factors, with and without tiers, and sorts the same;
- `remove_job` removes that job, keeps the order, and raises for a job
  not in the list;
- DR10's node schedules equal the old per-node filters (rows out of order,
  adjacent and overlapping events and reservations, an impromptu
  reservation, a node with nothing).

`tests/test_plotting.py`: a job counts once per node in the wait-event
curve, with a repeated index label.

`python -m pytest`: 209 passed, 1 expected failure (#49); 6 new. These
are equivalence tests: each compares the new code with what the old code
gives (the reference implementations are in the tests) or checks a count
the old code computed another way, so they pin the behaviour rather than
fail on master.

## Verification

- **Results, every commit, both configs.** Each of the five commits was run
  on the no-plug-in config (`configs/kestrel_baseline_conf.yaml`, local) and
  the power plug-in config (`configs/kestrel_power_baseline_conf.yaml`,
  local), Kestrel 2024-09-01 to 09-04. `scripts/compare_results.py`:
  IDENTICAL to `baseline_551e33d.pkl` (39,620 rows × 37 columns) and
  `baseline_power_551e33d.pkl` (39,724 × 38) for all ten runs. The 24
  timing runs below are identical too.
- **Run logs, every commit, both configs.** Compared byte for byte with a
  master run of the same config: the sreport log (174,870 lines, one per
  step, including the planned and idle counts commit 1 changes how it
  computes), the power log CSV (one row per step) and the run logfile
  (after removing checkout paths and the wall-time line): all the same.
- **Init state (commit 4), both configs.** A probe built the `Controller`
  without running it, at master and at the branch, and wrote out: the
  cleaned job DataFrame (dtypes, index, and the type and repr of every
  element), each node's data from `get_nodes_partitions` (2,314 nodes), the
  node and partition order, every node's attributes, every job's
  attributes (39,582 in the queue's `all_jobs`; references written as
  names), and every fairshare association (56,082) and the tree from its
  root. The two dumps (1,485,680 lines each) are identical for both
  configs. The Kestrel window has no reservations, so the reservation half
  of DR10 is covered by the reservation tests and the DR10 test, not by the
  baseline.
- **PL2.** `compute_wait_event_df` on both baseline pickles, with the old
  and new code, overall and with `by="partition"` and `by="qos"`: identical
  frames (`equals`, dtypes and CSV text).
- **Data policy.** Branch diff, dev notes and review page grepped for site
  names and paths: clean.

## Timings

Wall clock, `/usr/bin/time -p`, Python 3.12.2, on a 14-core Mac shared
with other work (load average 3 to 5 for most runs; the highest at a run's
end is shown). One run at a time, stdout to a file, nothing else of ours
running. Each commit has its own worktree; the rounds are interleaved
(master, c1, …, c5, then again), so slow spells on the machine fall on all
of them. Every one of these runs is also identical to its baseline.

No plug-in (`configs/kestrel_baseline_conf.yaml`), seconds:

| Commit | Change added | Round 1 | Round 2 | Round 3 | Median | vs master |
|---|---|---|---|---|---|---|
| master (551e33d) | — | 242.9 | 256.5 | 247.9 | **247.9** | — |
| c1 | free-node count | 228.5 | 223.4 | 229.2 | **228.5** | −7.8% |
| c2 | P3 sort key | 221.1 | 218.3 | 220.0 | **220.0** | −11.3% |
| c3 | B9 removal | 221.3 | 226.4 | 235.3 (load 12.6) | **226.4** | −8.7% |
| c4 | init (Q12, F7, PT2, DR10, applies) | 207.3 | 205.1 | 210.3 | **207.3** | −16.4% |
| c5 | RS2, PL2 (head) | 207.4 | 214.2 | 204.6 | **207.4** | −16.3% |

Power plug-in (`configs/kestrel_power_baseline_conf.yaml`), master and head:

| Commit | Round 1 | Round 2 | Round 3 | Median | vs master |
|---|---|---|---|---|---|
| master | 240.5 | 258.7 (load 10.1) | 240.0 | **240.5** | — |
| head | 202.4 | 203.6 | 202.0 | **202.4** | −15.9% |

Reading the steps: run-to-run noise is several seconds (c5's runs span
10 s). The free-node count (−19 s), the sort key (−8 s) and the init
changes (about −13 to −19 s) are clear. B9 is not measurable: its median is
above c2's, and rounds 1 and 2 show no gain either. Under the profiler it
looked like 3%, but cProfile inflates the cost of Python calls such as
`Job.__eq__`; it is kept because it is simple and removes 79.6M calls. RS2
and PL2 hardly run during a simulation; PL2's gain is in post-processing
(1.6 s → under 0.1 s per curve).

cProfile, no-plug-in config, master vs head (call counts are exact;
seconds are under the profiler):

| | master | head |
|---|---|---|
| Total under the profiler | 442 s | 344 s |
| `Node.__hash__` calls | 644.1M | 440.9M (the rest is backfill, B8) |
| idle-set generator (`run_sim`) | 96.4M calls, 21.7 s | removed |
| `Job.__eq__` calls | 79.6M | 21,881 |
| `list.remove` | 99,233 calls, 14.8 s | 37,910 calls, under 0.1 s |
| pandas row `__getattr__` (init) | 1.82M calls, 15.6 s | 59,378 calls, 0.5 s |
| `Controller.__init__` | 49.0 s | 23.7 s |
| `_backfill` | 136.4 s | 119.0 s |

The profiler can't show P3: the old key's per-factor calls and the new
key's inline terms are both counted inside the key function (55.8 s vs
54.0 s), and the profiler's own cost per call distorts the comparison. The
wall clock shows it (c1 → c2, −8.5 s median). The planned-set filter
(10.8M generator steps) is slightly slower under the profiler (0.6 s →
1.6 s) because `Node.free` is now a property; it is small either way.
