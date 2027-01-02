# Backfill keeps its map in time order instead of sorting it per test (B8, #34)

- **Date:** 2027-01-01 19:17
- **Status:** Done (branch `perf/backfill-sorted-map-34`).
- **Scope:** Issue #34, finding B8 of the audit
  (`dev/202612101234-codebase-audit.md`, Phase 3a.2). A performance change,
  verified byte-identical against the bc9fd40 baselines. The last of #34,
  after B1 (`dev/202612311619-backfill-now.md`, #75), B5
  (`dev/202701010958-backfill-rack-trim.md`, #76), B6
  (`dev/202701011048-backfill-busy-nodes.md`, #77), B3
  (`dev/202701011327-backfill-continue.md`, #78) and B10
  (`dev/202701011653-backfill-current-usage.md`, #79). Options measured and
  Option B agreed in chat on 2027-01-01. No design comment: what backfill
  does is unchanged.

## Summary

Each backfill job test sorted its reservation's whole map
(`sorted(free_blocks.items())`, about 900 blocks on the Kestrel baselines)
before walking it from the earliest block. That sort was 46% of
`_get_backfill_jobs`. SLURM doesn't sort: its map, `node_space`, is a list
of time slots linked in time order, and each job test walks it from the
start. The sim's map now stays in time order in the same way
(`BackfillBlocks`): it is sorted once when the cycle starts, and each block
added or removed during the cycle is put in its place.

A second, smaller change: when a job is planned, its chosen nodes are made
a set once, so intersecting each of its blocks with them costs the smaller
of the two sizes, not the length of the node list.

Results and run logs are byte-identical on both configs. `_get_backfill_jobs`
takes 28% / 21% of the time it did (no plug-in / power), and a run takes
27% / 30% less wall time (medians of 5 rounds, below). That more than pays
back B10's added cost.

## Where the time went (master, bc9fd40)

cProfile, one run of each config (times inflated by the profiler; shares
are what matter):

| | No plug-in | Power plug-in |
|---|---|---|
| Whole run | 429 s | 421 s |
| `_get_backfill_jobs` | 170 s | 163 s |
| ... `sorted(free_blocks.items())` per job test | 78 s (46%) | 76 s (46%) |
| ... `nodes.intersection(selected_nodes)` when a job is planned | 30 s (18%) | 44 s (27%) |
| `_prep_bf_map` (map built at each cycle start) | 71 s | 73 s |
| Job tests (sorts) | 548,674 | 509,790 |
| Blocks per sort, mean | 902 | 933 |
| `Node.__hash__` calls | 501 M | 612 M |

`set.intersection` with a list argument walks the whole list and hashes
each element, once per selected block; `Node.__hash__` is a Python method
(it returns a stable hash so set order is deterministic), so each of those
is a Python call. With a set argument it walks the smaller set.

Outside backfill the largest costs are the priority sort key
(`priority_sorters.py` `key`, 66 s / 53 s profiled) and `_sched_main`
(49 s / 46 s); they are not part of B8.

## SLURM

SLURM 24.05.3 (tag `slurm-24-05-3-1`), `src/plugins/sched/backfill/backfill.c`:

- `node_space` is an array of `node_space_map_t` records (begin time, end
  time, available nodes) linked by `next` in time order
  (`node_space[0].next = 0` at the cycle start, `:1857`).
- Each job test walks it from the first record in order
  (`j = node_space[j].next`, `:2468-2507`); nothing sorts it.
- `_add_reservation` (`:3392-3475`) keeps the order when a plan is added:
  it splits the record holding the plan's start, inserts the new record
  after it (`node_space[i].next = node_space[j].next; node_space[j].next =
  i`), and does the same at the plan's end.

The sim's map has a different shape: blocks are `(start, end)` intervals
holding the nodes free through them, and blocks can overlap in time. Keeping
them sorted by `(start, end)` is what the test loop needs (it walks blocks by
start time and looks ahead to the next block's start), and it matches the
ordering SLURM keeps.

## Options considered

All prototypes ran in scratch trees; every one was IDENTICAL to both bc9fd40
baselines. Timings from `perf_counter` wrappers (`probe_timepk.py`,
scratchpad), runs side by side at load 6–9, so rough:

| | Master | A | B (with A) | C (B + per-job prep) |
|---|---|---|---|---|
| No plug-in: `_get_backfill_jobs` | 95.4 s | 77.7 s | 26.7 s | 27.1 s |
| No plug-in: `_prep_bf_map` | 37.8 s | 38.3 s | 38.9 s | 50.4 s |
| No plug-in: wall | 271 s | 254 s | 199 s | 219 s |
| Power: `_get_backfill_jobs` | 96.0 s | — | 20.2 s | 20.3 s |
| Power: `_prep_bf_map` | 38.6 s | — | 41.8 s | 52.8 s |
| Power: wall | 272 s | — | 196 s | 208 s |

- **A. The chosen nodes as a set** (2 lines). About 18 s off
  `_get_backfill_jobs` on its own. Kept, inside B.
- **B. Keep the map in time order (chosen).** A `dict` subclass of about 35
  lines; `_prep_bf_map` builds the map as before and sorts it once, and each
  test copies the ordered list (a C-level copy of pointers) instead of
  sorting. The order can't go stale without a failure: every block added or
  removed goes through the class's own `[]`, `del` and `pop`, and the dict
  methods that would bypass them (`update`, `setdefault`, `popitem`, `clear`,
  `|=`) raise. No call site has to report anything, unlike the
  event-driven dependency re-test that #62 measured and set aside
  (`dev/202612302339-dependency-recheck-measured.md`).
- **C. Group `_prep_bf_map`'s nodes by running job** (compute each job's
  free time once, add each group at once). Slower: `_prep_bf_map` 38.9 →
  50.4 s and 41.8 → 52.8 s. Most running jobs are small, so the grouping
  costs more than the repeated datetime arithmetic it saves. Rejected.
- **D. Cache node sets per partition** (the audit row's second idea): test
  partition membership with a set of the partition's nodes instead of
  `job.partition.name in node.partition_names`. A microbenchmark on a
  300-node block: 30.1 µs today, 26.7 µs with `nodes & partition_nodes`,
  48.3 µs with `node in partition_nodes` per node. Set membership calls the
  Python `Node.__hash__` for each node, so it gains little over the C-level
  list scan of two or three names. Not worth a new structure; not built.
- **E. A cheaper `Node.__hash__`.** It is a Python method so set iteration
  order is stable across runs (AGENTS.md: determinism). Replacing it would
  change set order; not pursued.

After B the backfill's largest cost is `_prep_bf_map` (about 39–42 s),
which rebuilds the map from every node each cycle, as SLURM rebuilds
`node_space` each cycle.

## The change

`scheduler/controller.py`:
- New `BackfillBlocks(dict)`: `in_order` is the list of `(interval, nodes)`
  pairs sorted by interval. `__missing__` creates an empty block, as
  `defaultdict(set)` did. `__setitem__` inserts with `bisect.insort`;
  `__delitem__` and `pop` remove with `bisect_left`. The pairs hold the same
  set objects as the dict, so adding or removing nodes in a block needs no
  bookkeeping.
- `_prep_bf_map` builds each reservation's blocks in a `defaultdict(set)` as
  before, then wraps them (`BackfillBlocks(bf_free_blocks)`), which sorts
  once.
- `_get_backfill_jobs` reads `list(free_blocks.in_order)` instead of
  `sorted(free_blocks.items(), key=...)`. It copies because a plan changes
  the map; the loop breaks right after any change today, but a copy keeps a
  later edit from walking a list that is changing under it.
- When a job is planned, `chosen = set(selected_nodes)` and each block's
  nodes are `nodes & chosen` (was `nodes.intersection(selected_nodes)`).

Nothing else changes: `_bf_sync` (B10) and `_bf_move_busy_nodes` (B6) use
`[]`, `discard`, `add` and `pop` as before.

## Verification

**Tests:** new `tests/test_backfill_blocks.py`, 6 tests:
- blocks given at the start are put in order;
- a missing block is created empty and in order, and changes to a block's
  set show in the ordered list;
- `pop` and `del` take the block out of the order, and a missing block isn't
  created by either;
- the other dict methods that change keys raise;
- under 5,000 random changes of the kinds backfill makes, it equals a
  `defaultdict(set)` and stays in order;
- through real backfill cycles (plans, starts, B10's sync), the map is in
  order before and after every lock hold, and blocks were added or removed
  in many holds (52 of 99 when written).

Mutations (`mut_b8.py`, scratchpad; each in a scratch tree): appending
instead of `insort`, not deleting in `__delitem__`, `pop` bypassing the
order, `__missing__` not storing the block, removing the guards, and reading
the dict's own order in the test loop each fail a test (the last one fails
B10's `test_a_node_taken_during_the_cycle_is_not_planned_on`). Going back to
the list intersection fails nothing, as expected: it only changes speed.

pytest: 334 passed + 1 xfail (#49).

**Cross-check probe** (`xc_probe.py`, scratchpad): a copy of the branch
asserts at every job test that the ordered list equals
`sorted(free_blocks.items(), key=...)`, the old code's list. It held at all
548,674 / 509,790 job tests (no plug-in / power), the same counts as the
sorts in master's profile; both probe runs IDENTICAL to the baselines.

**Results:** `scripts/compare_results.py` against
`results/baseline_bc9fd40.pkl` and `results/baseline_power_bc9fd40.pkl`:
IDENTICAL on both configs. Run logs (`logfile_*`, `sreport_*`,
`*_power_log.csv`) byte-identical to master's runs of the same configs.

**Invariant harness** (`scripts/run_with_invariants.py`, both configs):
every step checked (174,066 / 169,397); only the known R2 failure (#41, a
reservation job on a node outside its partition); both harness runs
IDENTICAL to the branch's runs.

**Timing:** 5 rounds, one run at a time, master and branch interleaved
(`rounds.sh` with `probe_timepk.py`, scratchpad; `perf_counter` wrappers
around the functions, wall time of the whole run; machine load 4–8 at most
starts, about 20 for round 4's no-plug-in pair). All 20 runs IDENTICAL to
the baselines.

| Median of 5 (s) | No plug-in: master | branch | Power: master | branch |
|---|---|---|---|---|
| Wall | 255.7 | 187.0 (−27%) | 249.6 | 174.9 (−30%) |
| `_step` | 231.8 | 163.7 | 226.5 | 151.3 |
| `_get_backfill_jobs` | 92.7 | 25.9 (−72%) | 92.6 | 19.1 (−79%) |
| `_prep_bf_map` | 36.8 | 37.5 | 38.1 | 38.6 |
| `_bf_sync` | 1.6 | 1.6 | 1.4 | 1.5 |

Wall times per round: master 271.5 / 253.3 / 255.7 / 291.5 / 252.2 s and
branch 183.6 / 186.5 / 187.4 / 187.0 / 187.7 s without the plug-in;
master 249.6 / 253.4 / 249.2 / 243.5 / 251.0 s and branch 175.8 / 177.0 /
174.3 / 171.4 / 174.9 s with it. The branch's spread is small; master's
round 4 ran under the load spike. B10 had added 26 s / 49 s of wall time
(`dev/202701011653-backfill-current-usage.md`, timed four at once, so not
directly comparable); this saves about 69 s / 75 s.

## Next

#34 is done with this PR. Its findings B1, B3, B5, B6, B8 and B10 are
fixed; B2 and B7 match SLURM; B4 was fixed in #19 and B9 in #24.
