# Codebase Audit: Correctness, Fidelity, System-Specific Code, Performance

- **Date:** 2026-12-10 12:34 (running record; updated as phases complete)
- **Status:** In progress — phases 1–2 done; phase 3a in progress (3a.1–3a.2 done)
- **Scope:** All of `scheduler/`, `scripts/`, `configs/`, README; tracked in #14

## Background

Most of FastSim was written before coding agents existed, and there is no
test suite. The only correctness check so far has been "same output as the
last baseline" (`scripts/compare_results.py`). That catches regressions but
cannot tell us whether the baseline itself is right. This audit builds
independent oracles and uses them to look for errors, inconsistencies,
inefficiencies, and system-specific code.

Ground rules agreed on #14:

- **Audit first, then fix.** No fixes land during the audit. Afterwards,
  behavior-preserving fixes go first (verified by a byte-identical baseline),
  then each behavior-changing fix lands on its own, with its output delta
  measured, so result changes stay attributable.
- **Bugs vs. modeling divergences.** A bug is code that doesn't do what it
  intends. A divergence is code that does what it intends but differs from
  SLURM. Divergences are research decisions for the maintainers, not
  automatic fixes.
- **No system-specific code in `scheduler/`.** Preference order: make it
  generic (e.g. parse standard SLURM syntax), then configuration, then a
  plug-in. The plug-in design waits until the full inventory is known.

### Finding categories

`crash` · `wrong-result` · `fidelity-divergence` · `system-specific`
(generic / config / plug-in / remove) · `inconsistency` · `performance` ·
`hygiene` · `data-policy` (CONTRIBUTING §5)

Each finding records where it is, the evidence (**confirmed** = observed in
a run or reproduced; **read** = established by reading the code), whether a
fix changes simulator output, and a proposed fix.

## Setup and environment

- Baseline: `configs/kestrel_baseline_conf.yaml` (local, gitignored),
  sim window 2024-09-01 → 2024-09-04, 39,620 jobs; results
  `results/baseline_5808717.pkl` (master 5808717).
- `.venv/bin/python` (3.12.2), pandas 3.0.3, numpy 2.5.1, coverage 7.18.0
  (installed into the venv for the audit only; not in requirements.txt).
- Audit tools (in `scripts/`, committed on the audit branch):
  - `scripts/check_invariants.py`: post-hoc checks on a results pickle plus the
    dumps. Self-contained (no `scheduler/` import). Includes a generic
    SLURM hostlist expander (any prefix, any number of `[]` groups) as a
    prototype for replacing the `system: kestrel` parser.
  - `scripts/run_with_invariants.py`: runs the simulator with `Controller._step`
    monkeypatched to check invariants after every step (no changes to
    `scheduler/`).

## Phase 2: invariant checks

### Post-hoc checks on the baseline results

Passed: unique `uniq_id`; every job has a start; `start >= submit`;
`end >= start`; `endlimit == start + reqtime`; node counts match for
unsplit jobs; no duplicate assigned nodes; `afterany` (593) and `afterok`
(11) dependency children all start after their parent ends.

Flagged, with investigation:

- **Node double-booking (1,040 job pairs on 466 nodes): not provable from
  the output.** When a node goes down under a running job,
  `_check_down_nodes` swaps in a replacement node
  (`controller.py:1855-1866`). `assigned_nodes` is then the final set, but
  the job's interval spans the whole run, so the replacement looks as if it
  had been held from the start. The output can't separate a real overlap
  from a swap. The runtime harness checks exclusivity per step instead.
- **Jobs run past their time limit (1,081 jobs, by 1–46 s): data, not a
  bug.** All 1,081 have trace `runtime > reqtime`. Real SLURM lets jobs
  overrun slightly (OverTimeLimit/KillWait), and the simulator replays the
  trace runtime unclamped. Side effect worth noting: the planner treats the
  node as free at `endlimit` (`interval_times[0] = job.endlimit`) while the
  job actually holds it a few seconds longer.
- **`end - start != runtime` (27 unsplit jobs).** Not yet explained; likely
  single-node jobs terminated by a node-down event (`job.end` is set to the
  down time but `job.runtime` is left unchanged). To confirm.
- **Reservation jobs placed outside their partition (10 jobs, all in one
  reservation).** Jobs with a reservation were placed on nodes not in their
  partition. SLURM requires a job's nodes to be in both its partition and
  its reservation. Phase 4 item; checking the reservation scheduler code.
- **Reservation check: every job failed (39,612/39,612).** This was a bug
  in my checker (it didn't apply the simulator's reservation filtering),
  and investigating it led to finding R1 below.

### Runtime harness on the baseline (174,869 steps, every step checked)

Passed: no node is ever held by two running jobs (so the 1,040 post-hoc
overlaps were all swap artifacts); time never goes backwards; no running
job holds a DOWN node or a node marked free; `node.running_job` always
agrees with the job holding the node; `running_jobs` stays sorted;
`sum(job.nodes)` always equals the number of distinct held nodes.

Failed: reservation jobs on nodes outside their partition (R2); power drift
and QOS quota leak (R3). **Reservations ever active on any node: 0** (R1,
confirmed from the simulator's own state).

## Phase 1: profile

cProfile of the baseline run (451 s under the profiler, about 3 min
normally; read shares, not absolute times):

| Area | Share | Notes |
|---|---|---|
| Backfill (`_backfill` → `_get_backfill_jobs`) | 31% | `_prep_bf_map` alone 13% |
| Main-loop bookkeeping (`run_sim` self time + `controller.py:766-768`) | ~12% | rebuilds `planned_nodes`/`idle_nodes` over every node, every step (96M generator calls, 644M `Node.__hash__` calls). Used **only** for the per-step status print and sreport log line. |
| Priority sort (`priority_sorters.py:147`) | 14% | 13.2M per-job priority evaluations via a sort-key lambda |
| `Queue.step` | 16% | includes the priority sort |
| Startup (`Controller.__init__`) | 11% | data cleaning 28 s, mostly pandas row-wise `apply`/`__getattr__` |
| `Job.__eq__` (79.6M calls), `list.remove` (99k calls, 16 s) | — | linear membership/removal on job lists |

## Phase 1: coverage

`coverage run --source=scheduler` on the baseline (output byte-identical to
`baseline_5808717.pkl`, as were the profiler and harness runs, so the
instrumentation doesn't perturb results). Statement coverage: 56% overall
(`controller` 80%, `job_queue` 77%, `data_reader` 56%, `priority_sorters`
40%; `plotting`/`post_process` 0%, not run by the sim).

**Code paths the baseline never executes**, so a "byte-identical baseline"
says nothing about them:

| Path | Where | Why unexercised |
|---|---|---|
| Reservation start/end processing | `controller.py:2013-2105` (`_process_unreservations`, `_process_due_reservations`, `_handle_overlap`), `partition.py:312-330` (`set_reserved`/`set_unreserved`) | R1 drops every reservation in this window |
| Power-aware priority factor | `priority_sorters.py:229-350` (`_power_priority`, `_power_priority_re`, RE availability) | baseline config has power weight 0 |
| QOS hold release | `job_queue.py:385` (`_check_qos_holds`) | no QOS submit holds in this window |
| Job cancellation | `job_queue.py:453` (`Queue.cancel_job`), `:737` (`QOS.job_cancelled`) | no cancellations reached |
| HPE sliding reservations | `controller.py:2121`, `data_reader.py:983` | disabled in config |
| Non-Kestrel node-name parsing | `aux_funcs.py:141` default branch | Kestrel names only |

Consequence for the fix phase: behavior-preserving changes touching these
paths need a second baseline that exercises them (a longer window with
reservations once R1 is fixed, and a power-weighted config), or targeted
tests.

Per step the loop also prints a status line with `\r` (about 10 MB of stdout
for the 3-day run), writes an sreport log line, and flushes the power CSV.

## Findings

### R1 — Reservations active at sim end are dropped (`wrong-result`, confirmed by data)

`data_reader.py:191-192`:

```python
# Filter reservations to remove those ending before the start date
df_resv = df_resv[df_resv["END_TIME"].between(sim_start, sim_end)]
```

The comment states the intent (drop reservations that ended before the sim
starts), but `between` also drops every reservation that ends **after**
`sim_end`, including ones active throughout the window. In the 3-day
baseline window, 35 reservations overlap the window and **all 35 are
dropped** (2,320 distinct nodes). Most are long repair/testing reservations
lasting months. So the baseline simulates with no reservations at all. In
longer windows the effect is smaller but systematic: anything still active
at the end is ignored.

- Fix: keep reservations that overlap the window
  (`END_TIME >= sim_start & START_TIME <= sim_end`).
- Changes output: yes, substantially for short windows.

### R2 — Reservation jobs fall back to general nodes while the reservation is active, ignoring partition (`wrong-result`, confirmed)

`controller.py:1001-1009` (`_sched_reservations`):

```python
# If this reservation has ended, but we still need to schedule jobs,
# allow the job to run on general population nodes.
if self.resv_end_times[reservation] >= self.time:
    free_nodes_ready_now += [... free_blocks[""] ...]
```

The condition is inverted relative to its comment: general-population nodes
are added while the reservation is still **active** (`end >= now`). Neither
list is filtered by the job's partition, so reservation jobs can land on any
general node, including other partitions' nodes (`_sched_main` and
`_find_replacement_node` do check `partition_names`).

Evidence: in the baseline, the one reservation used by jobs (19 jobs) was
active for the whole window (its record spans 2024-08-02 → 2024-10-01). R1
dropped it, so it had no nodes of its own, and the jobs ran on general nodes.
10 of them landed outside their partition, on `debug` nodes and on `shared`
nodes. Under the code's stated intent they would have run only on the
reservation's nodes.

- Fix: flip the condition (`< self.time`) and filter candidates by
  `job.partition.name in node.partition_names`. Also decide (phase 4) whether
  SLURM ever lets a job with an ended reservation run at all: SLURM normally
  rejects or holds such jobs rather than moving them to general nodes. This is
  a fidelity question.
- Changes output: yes.

### R3 — Shrinking a job on node-down leaks QOS node quota and power (`wrong-result`, confirmed)

When a node goes down under a multi-node job and there's no free node to
swap in, `_check_down_nodes` (`controller.py:1868-1880`) shrinks the job:
`job.nodes -= 1`. Start-time accounting used the original count
(`QOS.job_started` subtracts `job.nodes`; `_submit` adds
`true_node_power * job.nodes` to `power_usage`). End-time accounting uses
the decremented count (`QOS.job_ended`, `_end_job`). So each shrink
permanently leaks one node of quota and one node's power.

Evidence (runtime harness, baseline): `power_usage` drifts from the first
shrink (2024-09-03 08:52) on, reaching 7.4 kW off the true sum. QOS `p_half`
`usr_node_quota_remaining` is not restored at end of run for 4 users
(deltas −1, −1, −3, −5 nodes). Those users are held by the per-user node
limit earlier than they should be for the rest of the run, which changes
scheduling. The power error also reaches the power log CSV and the
power-aware experiments that read `power_usage`.

Related (read, not yet measured): on the single-node "terminate and
respawn" path, `job.end` is set to the down time but `job.runtime` is left
unchanged, so `_end_job` charges energy for the full runtime, and the
respawned job (`resub_*`) charges the remainder again (double-counted
energy). The fairshare usage update does **not** double-count (phase 3a:
`job_finish_usage_update` uses `min(endlimit, now) - max(last_calc, start)`,
which is time-based, not `runtime`-based). The 27 `end - start != runtime`
rows in the output are probably these jobs.

- Fix: release QOS quota and power for the removed node at shrink time
  (`partition_qos` per-node release; `power_usage -= true_node_power`), and
  set `job.runtime` (or a separate "ran for" field) on termination.
- Changes output: yes (QOS holds), plus the power logs.

### C1 — `Controller(run_logs=None)` crashes on the first step (`crash`, confirmed)

`Controller.__init__` accepts `run_logs=None`, but `_print_stats`
(`controller.py:2362`) unconditionally opens `self.run_logs.print_log_fp`,
which raises `AttributeError`. The runtime harness hit this. `--serve` mode
constructs `PublishingController(config, output, slice_buffer=...)` without
`run_logs` (`main.py`), so serve mode should hit the same crash on its first
logged step (read; to reproduce).

- Fix: guard on `self.run_logs`, or have serve mode set up run logs.
- Changes output: no.

### R4 — Fairshare ties fail for users with no usage (`wrong-result`, confirmed)

`fairshare.py:544` detects LevelFS ties with
`abs(levelfs - last_leaf_levelfs) <= self._tie_eps`. A user with no usage
has `levelfs = inf`, and `inf - inf` is `nan`, so the comparison is always
False and zero-usage users are **never** tied. Each gets its own rank, in
the order the siblings are sorted, which is by `(levelfs, name)` descending.
So the order is reverse alphabetical by user name. The tolerance replaced an exact `==`
check (`ee7c019`, pre-public history) that handled `inf == inf` correctly.
SLURM's Fair Tree gives tied LevelFS values the same rank.

Evidence (probe at sim start, baseline): all 4,314 user associations have
zero usage (initial usage is 0, see the TODO in `_load_tree_slurm`), and
they get **4,314 distinct fairshare factors spanning 0.0 to 1.0**; in 513 of
566 accounts, sibling users with identical (zero) usage get different
factors. With `PriorityWeightFairshare=397,659,600` (the largest non-power
weight in this `slurm.conf`), a job's priority at sim start can differ by up
to ~4×10⁸ purely by the alphabetical position of its user name. Users who
stay idle keep this spread for the whole run.

- Fix: treat equal infinities as ties
  (`a == b or abs(a - b) <= eps`), or compare with `math.isclose` after an
  `isinf` check.
- Changes output: yes, likely substantially (priority order).

## Phase 3a: core engine review

Evidence and output-change labels as in "Finding categories". Probes are in
the session scratchpad. Each was a baseline run with methods monkeypatched
(no `scheduler/` changes), and each produced output byte-identical to
`baseline_5808717.pkl` unless noted otherwise.

### 3a.1 Main loop (`run_sim`, `_step`) and main scheduler (`_sched_main`)

**Main-loop timing lead: resolved, no defect.** `next_bf_sleep` is always
bound before it is read, because `bf_loop_active` only becomes True in a
step that has just set it. `small_sched_waiting_time` acts as an extra
`min()` term. A stale value can at most repeat a step at the same timestamp,
never go backwards (the harness saw no time reversal in 174,869 steps). The
code is hard to follow, and the fix phase should fold it into the single
`min()` (the existing TODO).

| ID | Finding | Category | Evidence | Output change |
|---|---|---|---|---|
| L1 | Node down/up, reservation start/end and job-cancel times are not in the event-time `min()` (`controller.py:684-690`); they are processed at the next step that happens for another reason. Lateness is bounded by step spacing (≤ ~32 s: bf cycles every `bf_interval` + 2.5 s). The down duration is applied from the processing time (`up_time = self.time + duration`, `:1926`), so up times shift too. | fidelity-divergence | read | yes, small |
| L2 | Event-triggered ("small") scheduling runs only on job-finish events (`:738-743`), not on submissions. To verify in phase 4 how SLURM with `defer` triggers `schedule()` on submit. | fidelity-divergence | read | yes |
| L3 | `sched_min_interval` is measured from the last *event-triggered* pass only; periodic passes don't update `previous_small_sched`. SLURM measures from the end of any pass. | fidelity-divergence | read | yes, small |
| L4 | SLURM scheduler limits that this `slurm.conf` sets but the sim ignores: `max_sched_time`, `sched_max_job_start` (200), `partition_job_depth` (1000), `bf_max_job_user_part` (2000), `batch_sched_delay`, `max_rpc_cnt`. Already listed as "not yet implemented" in `config.py`. | fidelity-divergence | read | yes, if implemented |
| L5 | `max_steps` stops after `max_steps + 1` steps (`>` instead of `>=`). | hygiene | read | no |
| MS1 | **Same-rack wait applies to every job.** Every job of ≤ `max_switch_nodes` (256) nodes waits up to `max_switch_wait` (172,800 s = 2 days, from `slurm.conf`) for nodes on one "rack" (the first 5 characters of the node name). This applies in the main, reservation and backfill schedulers. Per the SLURM docs (slurm.conf, sbatch `--switches`, topology guide), `max_switch_wait` caps the wait for jobs that request a switch count; with no request there is no delay, and no slurm.conf/topology.conf option sets a default switch count (TopologyParam entry not yet checked verbatim). With `TopologyParam=dragonfly` (set here), the topology guide says jobs are spread across as many leaf switches as possible, the opposite of packing. Caveat on the trace evidence: only 37 of 4.2M submit lines contain `--switches`, but `SubmitLine` records only the command line, so `#SBATCH --switches` in scripts, `SBATCH_REQ_SWITCH`, and a site `job_submit` plugin that sets the field would all be invisible. Whether this site applies a switch request to all jobs is a question for the site admins; the dumps have no per-job node lists to check placement directly. Measured with `max_switch_wait: 0`: mean wait 5.14 → 5.18 h, p95 34.5 → 38.2 h, multi-node jobs spanning >1 rack 116 → 668, and `resub_*` splinter jobs 38 → 486 (once jobs no longer pack into cabinets, a node-down finds no free swap node more often). Small effect on waits in this window, larger effect on placement and node-down handling. Proposal: apply the wait only to jobs whose submit line has `--switches=count[@time]`, with leaf switches from `topology.conf` or config (see S-list). | fidelity-divergence, system-specific | confirmed (counterfactual run) | yes |
| MS2 | 113 jobs span multiple racks even though they started before their switch-wait expired. These are probably node-down swaps (`_find_replacement_node` ignores racks). | inconsistency | read | — |
| MS3 | `_sched_main` scans every free node for every job (`:1175`), and removes from a list (`:1216`). | performance | read (profile) | no |

**MS1 decision (maintainer, 2026-12-10):** make the same-rack wait configurable rather than hard-wired. Record the current behaviour now and fix it after the audit. Nothing reads a job's `--switches` request today, so honouring per-job requests is a separate piece of work with its own issue, to be opened at triage. It needs: parsing `--switches=count[@max-time]` from the submit line (knowing that script directives and env vars aren't in `SubmitLine`), and leaf-switch membership from `topology.conf` or config instead of the first 5 characters of the node name. Candidate config shape (to be settled at fix time): a mode of `all` (current behaviour), `requested` (only jobs with a parsed `--switches`), or `off`, plus the switch map source.

**Partition-failed withholding** (open lead): `_sched_main` drops every node
of a partition from the free list once a job in that partition can't start.
From my reading this matches SLURM's `fail_by_part` handling (it removes the
partition's nodes from `avail_node_bitmap`). It stays a phase-4 check
against source.

### 3a.2 Backfill (`_prep_new_bf`, `_prep_bf_map`, `_prep_bf_q`, `_backfill`, `_get_backfill_jobs`)

How it works, for reference. Kestrel baseline values:
- `bf_max_time` 700 s; `bf_yield_interval` 2 s; `bf_yield_sleep` 0.5 s.
- So 280 lock holds per cycle, and `approx_bf_try_per_sec` 3 gives 6 jobs per hold, or ≤ 1,680 jobs tested per cycle.
- `bf_resolution` 600 s; `bf_window` 11 days.

At the start of a cycle, `_prep_bf_map` snapshots `free_blocks` into a map relative to the cycle
start. Each hold tests up to 6 jobs against the snapshot, treating
`bf_secs_past` as "now", and plans the jobs that can't start yet by carving
their window out of the snapshot.

Probe on the baseline:
- 27,102 cycles; median queue length at cycle start 0.
- Only 215 cycles ended because they ran out of lock holds.
- 33,256 backfill starts (84% of all job starts).
- The `bf_done` early exit never fired (coverage: `controller.py:1494` unexecuted), and neither did the `KeyError` paths.

| ID | Finding | Category | Evidence | Output change |
|---|---|---|---|---|
| B1 | **Stale "now" in later lock holds.** The fit test (`:1563`) is `interval_end >= interval_start + reqtime`, and a job is started "now" if `usage_block_start <= bf_secs_past` (`:1651`). But the job really starts at `self.time`, which is later than both. (a) `bf_secs_past` advances by `bf_yield_interval` (2 s) per hold while the clock advances by interval + sleep (2.5 s), so it lags elapsed time by up to 139.5 s at hold 280. (b) The fit test doesn't use "now" at all. Result: 133 of 33,256 backfill starts overran their finite free interval, median 85 s, max 105 s. In the baseline those finite ends can only be earlier backfill plans (no reservations), so each overrun delays a higher-priority job's planned start. With reservations (after R1), the same gap lets a backfilled job run into a reservation's start. Fix: `rel_now = (self.time - cycle_start)` and require `interval_end >= max(interval_start, rel_now) + reqtime`. | wrong-result | confirmed | yes, small |
| B2 | `bf_resolution` floors both the start and the end of a planned block (`:1664-1670`), so a planned window can end up to 600 s before the job's time limit and later plans can overlap it. To verify against SLURM's rounding in phase 4. | fidelity-divergence | read | yes |
| B3 | Any node down/up or reservation change during a cycle empties `bf_queue` (`:1946`, `:2000`, `:2008`; the comment says "even with bf_continue"). The `slurm.conf` docs say `bf_continue` keeps processing "even if job or node state changes". Phase 4 check against source. With 466 nodes having down events in 3 days, this may truncate many cycles (not measured yet). | fidelity-divergence | read | yes |
| B4 | `_prep_bf_q`'s `KeyError` handler (`:1424`) only logs, which leaves `self.bf_done` from the **previous** cycle (or unset on the first cycle, which then fails with `AttributeError`). It's reached when a reservation queue's key isn't in `partitions.free_blocks`; it's unreached in the baseline. Fix: build `bf_done` with `bf_max_reqtime.get(resv, 0)`. | wrong-result | read | no (baseline) |
| B5 | Rack mode: trimming an early interval removes its nodes from `valid_nodes_by_rack` (`:1614-1616`) even when the same node is also valid through a later interval. This happens after a plan splits a node's free time in two. It undercounts, so a job can be left unplanned or unstarted when it fits. | wrong-result | read | yes, small |
| B6 | If a "start now" job loses a node to the main scheduler during the yield (`:1658`), it isn't started, but the bookkeeping still carves its window out of the snapshot. Its nodes stay blocked for the rest of the cycle, and the job isn't retried. | inconsistency | read | yes, small |
| B7 | Reservation jobs are tested before all normal jobs, whatever their priority (`_prep_bf_q` appends them last, then pops from the end). The same holds in the main pass (`_sched_reservations` runs before `_sched_main`). SLURM keeps one priority-ordered list. | fidelity-divergence | read | yes (only with reservation jobs) |
| B8 | Per job, `sorted(free_blocks.items())` plus a partition filter over every node of every interval (`:1519`, `:1565-1572`); `_prep_bf_map` walks every node every cycle (13% of runtime). Proposal: keep intervals sorted, and cache node sets per partition. | performance | read (profile) | no |
| B9 | `_backfill` removes started jobs with `list.remove` (`:1456`), which is linear and leans on `Job.__eq__`. | performance | read (profile) | no |

### S-list — system-specific code (inventory in progress)

| Where | What | Proposed |
|---|---|---|
| `aux_funcs.py:141` | `system == "kestrel"` node-name regex (HPE Cray xname) | generic SLURM hostlist parser; drop `system` key |
| `partition.py:213` | rack = first 5 chars of node name; used as the switch unit for the same-rack wait in all three schedulers (MS1) | leaf switches from `topology.conf`, or a config mapping; only for jobs that request `--switches` |
| `job_queue.py:491-495` | ARCHER2: every job in QOS `short` without a reservation is put in reservation `shortqos` (applies to any system with a QOS named `short`; none on Kestrel) | config (QOS → reservation map) or plug-in |
| `data_reader.py:189` | any reservation with "repair" in its name is impromptu | config only (`impromptu_reservation_names`, or a pattern) |
| `data_reader.py` (≈400–470, 983–1100), `controller.py:2121` | HPE/ARCHER2 sliding reservations | plug-in or remove (decide after inventory) |
| `configs/hpe_configs/` | 11 ARCHER2 configs | depends on the row above; also see data-policy |

### D-list — data policy (CONTRIBUTING §5)

- `configs/hpe_configs/*.yaml` contain absolute paths into a personal home
  directory, including a username.
- `configs/kestrel_conf.yaml` lists internal reservation names.

Both are already in public history; to be triaged.

## Open leads (not yet findings)

Noted while reading `_sched_main`, `_sched_reservations` and
`_check_down_nodes`; to be resolved in phases 3–4:

- **Cancelled jobs are absent from the results.** All 39,620 rows are
  `COMPLETED`. `job_history` is appended only in `_end_job`, so jobs
  cancelled in the queue never reach the output. Check whether README
  "Output Format" implies otherwise, and whether the data cleaning drops
  them earlier anyway (coverage shows `Queue.cancel_job` never ran).
- **Early cancellation** (`controller.py:1069`, `:1193`): a job with any
  recorded cancel time is cancelled as soon as it could start, even if its
  real cancel time is later. A comment by a previous maintainer questions
  this (queues would be shorter than reality). Phase 4 item.
- **Partition-failed node withholding** in `_sched_main`: when a job can't
  start, all nodes of its partition are withheld from lower-priority jobs
  in overlapping partitions. I believe this matches SLURM's
  `fail_by_part`/`avail_node_bitmap` logic; to verify in phase 4.
- **Rack as switch proxy**: `max_switch_nodes`/`max_switch_wait` group
  nodes by `node.rack` (first 5 chars of the name, an HPE Cray cabinet).
  SLURM's `--switches` uses `topology.conf` leaf switches. Fidelity and
  system-specific.
- `_sched_reservations` keeps iterating with `continue` once `sched_depth`
  is exhausted (a commented-out `break` is noted as such); performance only.
- `_find_replacement_node` checks `running_job is None`, partition, and
  interval, but not `node.free` or planned (backfill-reserved) status.
- Post-hoc event checks flagged 1 job "running on a DOWN node" and 6
  "starting on a DRAIN node" against the raw events. The runtime harness
  saw no running job on a down node, so these are probably swap artifacts,
  or come from the simulator's merging/rewriting of down schedules
  (`data_reader.py:1001-1039`). To explain.
- ~~Main-loop timing~~: resolved in 3a.1 (no defect).
- `_print_stats` rate-limits by hour-of-day (`self.time.hour`), so a time
  jump of exactly N days skips a print; cosmetic.
- Per-step I/O: `\r` status print, sreport log line, power CSV `flush()`.

## Next

- Phase 3a: line-by-line review of `controller`, `job_queue`, `partition`,
  `fairshare`, `priority_sorters`, starting with the main loop and backfill
  (31% of runtime, 300-line `_get_backfill_jobs`).
- The audit tools are in `scripts/` and ship in the audit PR together with
  this note (decided 2026-12-10, instead of a separate PR, so they don't live
  only in a session scratchpad). Usage and caveats are in their docstrings.
