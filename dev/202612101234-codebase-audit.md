# Codebase Audit: Correctness, Fidelity, System-Specific Code, Performance

- **Date:** 2026-12-10 12:34 (running record; updated as phases complete)
- **Status:** Phases 1–5 done; fix issues #15–#44 opened 2026-12-10; fix phase under way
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
- **Same work as the machine** (maintainer, phase 5). The simulator
  replays the work the real machine did. Jobs that never ran must never
  run in the sim, and modelling choices such as node failures must not add
  or remove work. This decides #39, #42 and #44.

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
  (Phase 4.7 confirmed the swap mechanism with a trace; see OUT1.)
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
  its reservation (confirmed in phase 4.4). See R2.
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
  (`END_TIME >= sim_start & START_TIME <= sim_end`). **The filter fix alone
  is not enough** (phase 3a.3). One dumped reservation spans 2,314 nodes,
  nearly the whole machine, for most of a year, and the trace's submit lines
  request it by name ~16k times. It must have been a flex/overlap-style
  reservation, but the dumps (`sinfo_resv`, `sreport_resv`) carry no flags,
  users or accounts, so the simulator treats it as exclusive. With only the
  filter fixed, the sim reserves the whole machine for the whole window
  (≈0 nodes running, 0 idle), then crashes (C2). Options for the fix phase:
  dump reservation flags/users/accounts (`scontrol show res` or `sacctmgr
  show reservation`), or a config list of reservations to ignore or treat
  as non-exclusive. **Decision (maintainer, 2026-12-10): Option A**: extend
  the dump collection to capture reservation flags, users and accounts, and
  model them; no ignore list.
- Also: the filter uses `sim_start`, but with `initialize: True` the sim
  starts earlier (earliest submit − 1 min), so reservations ending between
  the two are dropped too.
- Measured with the filter fixed and the machine-wide reservation excluded
  (scratch copy, invariant harness): 31 reservations become active; mean wait
  5.14 → 5.81 h, median 0.65 → 0.79 h, p95 34.5 → 39.4 h; no node held twice;
  no job started on a node held by another reservation.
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

- The reservation's **own** nodes aren't partition-filtered either. In the
  R1-fixed run, reservation jobs held nodes outside their partition for
  117,748 node-steps. SLURM requires nodes to be in both the partition and
  the reservation.
- Fix: flip the condition (`< self.time`) and filter candidates by
  `job.partition.name in node.partition_names`. **Phase 4.4:** SLURM either holds such
  a job (if tested before the ended reservation is purged) or clears the
  reservation from it at purge time, after which it schedules as an ordinary
  job in its partition. The code's intent matches the second path.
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

Reproduced in the R1-fixed run: `p_half` (4 users, deltas −1 to −9) and
`p_long` (1 user) per-user node quota not restored; power drift from
2024-09-03 17:52.

- Fix: release QOS quota and power for the removed node at shrink time
  (`partition_qos` per-node release; `power_usage -= true_node_power`), and
  set `job.runtime` (or a separate "ran for" field) on termination.
- Changes output: yes (QOS holds), plus the power logs.

Corrected in #30's PR (`dev/202612311010-node-down-accounting.md`): the
leak is real (24 / 16 nodes of per-user quota on 8 users each, on the
3c0a7b3 baselines without / with the power plug-in), but no job is ever
held by it on Kestrel. The only node limits are `MaxTRESPU=node=10000` on
`p_half` and `p_long`, on a machine of about 2,100 nodes, so the "held
earlier" above didn't happen and the schedule doesn't change. The power
log does. The 27 `end - start != runtime` rows were the node-down
terminations, as guessed (21 / 31 on those baselines). `job.runtime` is
kept: post-processing reads it as the trace runtime.

### C1 — `Controller(run_logs=None)` crashes on the first step (`crash`, confirmed)

`Controller.__init__` accepts `run_logs=None`, but `_print_stats`
(`controller.py:2362`) unconditionally opens `self.run_logs.print_log_fp`,
which raises `AttributeError`. The runtime harness hit this. `--serve` mode
constructs `PublishingController(config, output, slice_buffer=...)` without
`run_logs` (`main.py`), so serve mode hits the same crash. **Reproduced in
3c:** a real `--serve` run with a test client died at sim t = 60 s (the first
step) with this `AttributeError`. The server kept answering and told the
client "simulation finished; latest available t=60", so the crash looks like
a normal end (SV1).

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

Corrected in #31's PR (`dev/202612311119-fair-tree-ties.md`): the spread at sim start is real, but
only users with pending jobs matter, and a user with usage already gets
SLURM's rank under competition ranking. R4 changes the factor of users with
no usage who have pending jobs: 1.4 users at a time on average (at most 12)
on the 3c0a7b3 baselines, 0.6% / 0.2% of pending job-passes in the window
(without / with the power plug-in), by a median of about 2.8×10⁷ points
when it applies. The fix suggested above (R4 alone) would have moved the
factors further from SLURM's, because of F4: it was fixed together with
F4 by following `_calc_tree_fs`.

## Phase 3a: core engine review

Evidence and output-change labels as in "Finding categories". Wait in the
counterfactual comparisons is `start − submit` from the results pickle; the
row set is stated where it matters (`resub_*` rows included or not). Probes are in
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
| L2 | Event-triggered ("small") scheduling runs only on job-finish events (`:738-743`), not on submissions. **Phase 4.2: confirmed.** SLURM queues a limited pass on every batch submit, run at most every `batch_sched_delay` (20 s here), with or without `defer`. | fidelity-divergence | confirmed (source) | yes |
| L3 | `sched_min_interval` is measured from the last *event-triggered* pass only; periodic passes don't update `previous_small_sched`. SLURM measures from the end of any pass (**phase 4.2: confirmed**, `_sched_agent`). | fidelity-divergence | confirmed (source) | yes, small |
| L4 | SLURM scheduler limits that this `slurm.conf` sets but the sim ignores: `max_sched_time`, `sched_max_job_start` (200), `partition_job_depth` (1000), `bf_max_job_user_part` (2000), `batch_sched_delay`, `max_rpc_cnt`. Already listed as "not yet implemented" in `config.py`. | fidelity-divergence | read | yes, if implemented |
| L5 | `max_steps` stops after `max_steps + 1` steps (`>` instead of `>=`). | hygiene | read | no |
| MS1 | **Same-rack wait applies to every job.** Every job of ≤ `max_switch_nodes` (256) nodes waits up to `max_switch_wait` (172,800 s = 2 days, from `slurm.conf`) for nodes on one "rack" (the first 5 characters of the node name). This applies in the main, reservation and backfill schedulers. Per the SLURM docs (slurm.conf, sbatch `--switches`, topology guide), `max_switch_wait` caps the wait for jobs that request a switch count; with no request there is no delay, and no slurm.conf/topology.conf option sets a default switch count (**phase 4.5: confirmed in source**; only `--switches`, its environment variable, or a site `job_submit` plugin set `req_switch`; under `TopologyParam=dragonfly` counts above 1 are reset to 0). With `TopologyParam=dragonfly` (set here), the topology guide says jobs are spread across as many leaf switches as possible, the opposite of packing. Caveat on the trace evidence: only 37 of 4.2M submit lines contain `--switches`, but `SubmitLine` records only the command line, so `#SBATCH --switches` in scripts, `SBATCH_REQ_SWITCH`, and a site `job_submit` plugin that sets the field would all be invisible. Whether this site applies a switch request to all jobs is a question for the site admins; the dumps have no per-job node lists to check placement directly. Measured with `max_switch_wait: 0`: mean wait 5.14 → 5.18 h, p95 34.5 → 38.2 h (over all output rows, including `resub_*`; over the 39,582 original jobs only: 5.14 → 5.22 h, p95 34.5 → 38.6 h), multi-node jobs spanning >1 rack 116 → 668, and `resub_*` splinter jobs 38 → 486 (once jobs no longer pack into cabinets, a node-down finds no free swap node more often). Small effect on waits in this window, larger effect on placement and node-down handling. Proposal: apply the wait only to jobs whose submit line has `--switches=count[@time]`, with leaf switches from `topology.conf` or config (see S-list). | fidelity-divergence, system-specific | confirmed (counterfactual run) | yes |
| MS2 | 113 jobs span multiple racks even though they started before their switch-wait expired. These are probably node-down swaps (`_find_replacement_node` ignores racks). | inconsistency | read | — |
| MS3 | `_sched_main` scans every free node for every job (`:1175`), and removes from a list (`:1216`). | performance | read (profile) | no |

**MS1 decision (maintainer, 2026-12-10):** make the same-rack wait configurable rather than hard-wired. Record the current behaviour now and fix it after the audit. Nothing reads a job's `--switches` request today, so honouring per-job requests is a separate piece of work with its own issue, to be opened at triage. It needs: parsing `--switches=count[@max-time]` from the submit line (knowing that script directives and env vars aren't in `SubmitLine`), and leaf-switch membership from `topology.conf` or config instead of the first 5 characters of the node name. Candidate config shape (to be settled at fix time): a mode of `all` (current behaviour), `requested` (only jobs with a parsed `--switches`), or `off`, plus the switch map source.

**Partition-failed withholding** (open lead): `_sched_main` drops every node
of a partition from the free list once a job in that partition can't start.
**Phase 4.2: matches SLURM** (`fail_by_part` in `_schedule` removes the
partition's nodes from `avail_node_bitmap` on `ESLURM_NODES_BUSY`; limit
holds don't trigger it). Not a divergence.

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
| B1 | **Stale "now" in later lock holds.** The fit test (`:1563`) is `interval_end >= interval_start + reqtime`, and a job is started "now" if `usage_block_start <= bf_secs_past` (`:1651`). But the job really starts at `self.time`, which is later than both. (a) `bf_secs_past` advances by `bf_yield_interval` (2 s) per hold while the clock advances by interval + sleep (2.5 s), so it lags elapsed time by up to 139.5 s at hold 280. (b) The fit test doesn't use "now" at all. Result: 133 of 33,256 backfill starts overran their finite free interval, median 85 s, max 105 s. In the baseline those finite ends can only be earlier backfill plans (no reservations), so each overrun delays a higher-priority job's planned start. With reservations (after R1), the same gap lets a backfilled job run into a reservation's start. Fix: `rel_now = (self.time - cycle_start)` and require `interval_end >= max(interval_start, rel_now) + reqtime`. **Fixed in #34's first PR** (`dev/202612311619-backfill-now.md`) as proposed, after SLURM (`backfill.c` reads `now` again after each yield and fits from `MAX(start_res, now)`). Re-measured on the a0b8e53 baselines: 70 overruns (median 30 s) without the plug-in, 0 with it; plus a part not counted here, jobs planned though their nodes were free in real time (430 / 260 jobs). | wrong-result | confirmed | yes, small |
| B2 | `bf_resolution` floors both the start and the end of a planned block (`:1664-1670`), so a planned window can end up to 600 s before the job's time limit and later plans can overlap it. **Phase 4.3: matches SLURM**, which floors both ends the same way (`backfill.c:2966-2970`). Not a divergence. | — | confirmed (source) | — |
| B3 | **Fixed in #34's fourth PR** (`dev/202701011327-backfill-continue.md`): with `bf_continue` a node change no longer ends the cycle, and a node that went down is left out of later tests; 240 / 131 cycles were cut on the ed30138 baselines. Any node down/up or reservation change during a cycle empties `bf_queue` (`:1946`, `:2000`, `:2008`; the comment says "even with bf_continue"). The `slurm.conf` docs say `bf_continue` keeps processing "even if job or node state changes". **Phase 4.3:** with `bf_continue`, SLURM keeps going after node changes (divergence) but ends the cycle on reservation changes (the sim matches there). With 466 nodes having down events in 3 days, this may truncate many cycles (not measured yet). | fidelity-divergence (node changes only) | confirmed (source, probe) | yes |
| B4 | `_prep_bf_q`'s `KeyError` handler (`:1424`) only logs, which leaves `self.bf_done` from the **previous** cycle (or unset on the first cycle, which then fails with `AttributeError`). It's reached when a reservation queue's key isn't in `partitions.free_blocks`; it's unreached in the baseline. Fix: build `bf_done` with `bf_max_reqtime.get(resv, 0)`. | wrong-result | read | no (baseline) |
| B5 | **Fixed in #34's second PR** (`dev/202701010958-backfill-rack-trim.md`): the racks are rebuilt from the blocks left after the drop; never arises on the 634b6e6 baselines, which are unchanged. Rack mode: trimming an early interval removes its nodes from `valid_nodes_by_rack` (`:1614-1616`) even when the same node is also valid through a later interval. This happens after a plan splits a node's free time in two. It undercounts, so a job can be left unplanned or unstarted when it fits. | wrong-result | read | yes, small |
| B6 | **Fixed in #34's third PR** (`dev/202701011048-backfill-busy-nodes.md`): the busy nodes move in the map to their real free time and the job is tested again, as SLURM's will-run test sees current usage. Confirmed on the 634b6e6 baselines: 309 / 715 checks, in which every chosen node was busy, so no free node was carved; the harm was to the job, which could start on another rack (292 / 308) or went unplanned (17 / 407). If a "start now" job loses a node to the main scheduler during the yield (`:1658`), it isn't started, but the bookkeeping still carves its window out of the snapshot. Its nodes stay blocked for the rest of the cycle, and the job isn't retried. | inconsistency | confirmed | yes |
| B7 | Reservation jobs are tested before all normal jobs, whatever their priority (`_prep_bf_q` appends them last, then pops from the end). The same holds in the main pass (`_sched_reservations` runs before `_sched_main`). **Phase 4.3: matches SLURM.** `sort_job_queue2` puts every job with a reservation ahead of all others, in the main scheduler and backfill. Not a divergence. | — | confirmed (source) | — |
| B8 | **Fixed in #34's sixth PR** (`dev/202701011917-backfill-sorted-map.md`), byte-identical: the map stays in time order (`BackfillBlocks`, as SLURM keeps node_space), so each job test reads it in order instead of sorting it, and a planned job's chosen nodes are a set once. On the bc9fd40 baselines (cProfile) the per-test sort (`:1559`, about 900 blocks) was 46% of `_get_backfill_jobs` and the list intersection (`:1749`) 18% / 27%; `_get_backfill_jobs` 92.7 → 25.9 s / 92.6 → 19.1 s, wall 255.7 → 187.0 s (−27%) / 249.6 → 174.9 s (−30%). Caching node sets per partition gained little (set membership calls the Python `Node.__hash__`) and grouping `_prep_bf_map` by job was slower; neither landed. Per job, `sorted(free_blocks.items())` plus a partition filter over every node of every interval (`:1519`, `:1565-1572`); `_prep_bf_map` walks every node every cycle (13% of runtime). Proposal: keep intervals sorted, and cache node sets per partition. | performance | read (profile) | no |
| B9 | `_backfill` removes started jobs with `list.remove` (`:1456`), which is linear and leans on `Job.__eq__`. | performance | read (profile) | no |
| B10 | **Fixed in #34's fifth PR** (`dev/202701011653-backfill-current-usage.md`): at each lock hold the map takes in the nodes whose free interval changed (job ended early, job started, swap), so each test sees current usage; on the b2403eb baselines the map hid 13–52% / 11–43% of idle node-hours during cycles (days 1–3). Backfill plans read only the cycle-start snapshot. A node the main scheduler takes during the cycle is seen only when a start-now check meets it (B6's fix), so a job can be planned on it; a node whose job ends early stays busy in the map until the next cycle. SLURM keeps running jobs out of node_space by default (`bf_running_job_reserve` off, `backfill.c:1860`) and its will-run test sees current usage at every test (cons_tres `_will_run_test`). Found while fixing B6 (`dev/202701011048-backfill-busy-nodes.md`). **Measured with B3 (#34's fourth PR):** on day 3, 35–43% of idle nodes at a lock hold are not free in the map on master; with B3's longer cycles 43–52%, which raises day-3 waits. Next in #34, before B8 (agreed 2027-01-01). | fidelity-divergence | confirmed (source, probe) | yes |

### 3a.3 Rest of `controller.py`: reservations, node-down handling, `_end_job`, init

Exercised with the R1 filter fixed in a scratch copy, which runs the
reservation code the baseline never reaches. Two runs: (a) all overlapping
reservations, which crashed (C2); (b) excluding the machine-wide reservation,
which completed (181,549 steps, every step checked).

#### C2 — Overlapping reservations on a node crash the sim (`crash`, confirmed)

Run (a) died after 120,388 steps in `_handle_overlap` (`controller.py:2095`):
`schedule[1] < node.unreserved_time` raised `TypeError` (Timestamp vs None).
Mechanism (read): when a node is already reserved and a new reservation on
it ends at or after the current one, `_handle_overlap` returns True and the
node is appended to `reserved_nodes` a **second** time. The list is ordered
by `unreserved_time`, which is mutable, so the order breaks. After one copy
unreserves the node (`unreserved_time = None`), the stale copy is still in
the list, and the next overlap check compares against None. The "open-ended
marker" drop in `_process_unreservations` (`:2017`) handles a stale copy
only when it reaches the end of the list. Related: a stale copy at the end
of the list whose key has moved later makes `_process_unreservations` stop
early (`break` at `:2025`), which delays every other due unreservation.
- Fix: keep `reserved_nodes` a heap of `(end, nid)` entries with lazy
  deletion (or a set plus a heap), never mutate a key in place, and handle
  nested and overlapping reservations explicitly.
- Changes output: no for the baseline (code unreached); yes once R1 is fixed.

| ID | Finding | Category | Evidence | Output change |
|---|---|---|---|---|
| RS1 | On the first job that can't start, `_sched_reservations` adds `i_job` (the untested remainder) to the shared `num_sched_test_step` (`:1095`). This uses up the main scheduler's depth for jobs that were never tested. | inconsistency | read | yes (with reservation jobs) |
| RS2 | Once `sched_depth` is used up, `_sched_reservations` keeps looping with `continue` (`:1026`). | performance | read | no |
| RS3 | `_check_reservations` clears `bf_queue` twice (`:2000`, `:2008`). | hygiene | read | no |
| RS4 | In run (b), jobs that started before a reservation kept running on its nodes for 518 node-steps. This is expected for impromptu (IGNORE_JOBS-style) reservations, but can also come from B1 or from trace overruns past `endlimit`. Not a violation by itself; to break down by cause if needed. | — | confirmed (count) | — |
| ND1 | Node-down model: SLURM kills or requeues a job whose node fails. The sim instead swaps in a free node, shrinks the job, or terminates it and respawns the remainder as `resub_*`. This is a deliberate design (comment at `:1808-1832`: jobs don't run on their historical nodes, so historical failures shouldn't kill them). It is a research decision, but it means one real job can produce several output rows (38 `resub_*` in the baseline, 486 with the rack wait off). Phase 3c: check that post-processing merges them. | fidelity-divergence | read | — |
| ND2 | The `resub_*` job's time limit is set to the true remaining **runtime** (`reqtime=remaining_time`, `:1896`), so it has perfect knowledge of its runtime and backfills more easily than the original. | fidelity-divergence | read | yes, small |
| ND3 | A down event for a node that is already down is moved to start at `up_time` with its full duration (`:1841`), which lengthens total down time by the overlap. Whether overlaps survive data cleaning is a 3b check. | wrong-result | read | yes, small |
| ND4 | `_find_replacement_node` doesn't check backfill plans. **Lead resolved, not a defect:** plans exist only in the backfill snapshot, and the main scheduler ignores them in the same way. It also ignores racks (MS2). | — | read | — |
| I1 | `Controller.__init__` installs a SIGINT handler as a side effect, which affects library and serve-mode use (serve mode installs its own afterwards). | hygiene | read | no |
| I2 | The `power_usage` docstring says it is used only for terminal output, but it is written to the power CSV every step and is the quantity power experiments read (and R3 corrupts it). | hygiene | read | no |
| I3 | `resv_end_times` is a plain dict indexed by reservation name in `_sched_reservations` (`:1004`). This is safe only because `_clean_reservations` blanks out unknown names. Fragile. | hygiene | read | no |

**Queue accounting** (end-of-run probe on the baseline, output identical):
- 39,582 jobs are in `Queue` at init.
- All of them complete; with the 38 `resub_*` splinters that makes 39,620 rows.
- At the end, nothing is left in `queue`, reservation queues, `waiting_dependency`, `qos_submit_held` or `jobs_to_cancel`.
- No job is ever cancelled.
- No QOS or association counter ever goes negative.

### 3a.4 `job_queue.py` (Queue, QOS/AssocLimit, Job, Dependency)

None of the QOS-hold release, cancellation or dependency-failure paths run in
the baseline. They were reproduced directly with the real classes and a
minimal stand-in partition (scratchpad `jq_repro.py`).

#### R6 — `ignore_in_eval` is set on almost every job under pandas 3 (`wrong-result`, confirmed)

In the baseline, `ignore_in_eval` is True for **39,603 of 39,620** output rows
(at `Job` construction only 717 are flagged; after `Queue` init, 39,566 of
39,582). Root cause, traced:
1. The supplementary-reservation merge (`data_reader.py:868-875`) leaves
   `ReservationArg = NaN` for jobs not in the supplementary file.
2. `df_jobs['ReservationArg'].where(pd.notna(...), None)` (`:879`) is meant
   to turn NaN into None. Under pandas 3 the column is the new `str` dtype,
   and `where(..., None)` yields NaN again. Under pandas 2 (`object` dtype)
   it yields None.
3. `_clean_reservations` (`job_queue.py:490`) tests `if not job.reservation`,
   and NaN is truthy. So NaN is treated as an unknown reservation name: the
   job's reservation is blanked (harmless) and `ignore_in_eval = True` is set.
   The log line shows it: "… ignoring reservations for {nan} jobs" (that
   message's `format` call is also broken).

Effects:
- The output column is wrong.
- `print_sim_result` (`main.py:132`) drops ignored jobs, so the end-of-run
  summary is computed over almost nothing.
- The output depends on the pandas version, and `requirements.txt` pins
  nothing. Results pickles from a pandas 2 and a pandas 3 environment differ in
  this column, which undermines the portability work in #12.
- Scheduling is unaffected: the reservation is `""` either way.

Fix: normalise missing values explicitly (`astype(object)` before `where`, or
map with `pd.isna`), make `_clean_reservations` treat non-strings as "no
reservation", and pin or test the pandas major version. Changes output: yes
(`ignore_in_eval` column and the summary), not the schedule.

| ID | Finding | Category | Evidence | Output change |
|---|---|---|---|---|
| Q1 | **QOS submit-hold release is newest-first.** `qos_submit_held[qos]` is appended in submit order, but `_check_qos_holds` iterates `reversed(...)` (`:401`), so when one slot frees, the most recently held job is released. The comment says users "resubmit in order of original submission". Reproduced: holds h0, h1, h2; free one slot; h2 is released. | wrong-result | confirmed (repro) | yes, when submit holds occur |
| Q2 | **A dependency on a cancelled job is never satisfied.** `can_release` only accepts COMPLETED (or RUNNING for `after`), so an `afterany` child of a CANCELLED parent waits forever (reproduced). SLURM satisfies `afterany` on any termination. `run_sim` stops when `all_jobs`, `queue` and `running_jobs` are empty, ignoring `waiting_dependency`, reservation queues and `qos_submit_held`, so such children **vanish silently** from the output. The same happens to children of jobs dropped at submit for a zero association quota (`:275-292`), and those dropped jobs are themselves absent from the output, with only a log line. Not triggered in the baseline (no cancellations, nothing left in any queue at the end). | wrong-result | confirmed (repro) | yes, when triggered |
| Q3 | **Job-count limits stop holding if a counter goes negative.** `hold_job_grp`/`hold_job_usr`/`AssocLimit.hold_job` test `not remaining` (`:774`, `:792`, `:802`, `:937`, and the submit variants), which is False at −1. Reproduced: `GrpJobs` quota at −1 → `hold_job` returns False. Latent: the baseline probe never saw a negative counter, but R3-style accounting errors or initial-state jobs could cause one. Node limits use `>` and are fine. Fix: `<= 0`. | wrong-result | confirmed (repro), latent | no (baseline) |
| Q4 | `raise NotImplemetedError(...)` (`:542`) is misspelled, so the OR-dependency (`?`) array-expansion path raises `NameError` instead. | crash | confirmed | no |
| Q5 | `Queue.step`'s early-return path (no new submissions this step, `:254-260`) doesn't re-sort reservation queues after dependency or QOS releases. It re-sorts the main queue only if its length changed, so a release and a cancellation in the same step leave the released job unsorted at the end of the list, which means highest priority. | wrong-result | read | yes, rare |
| Q6 | The queue is re-sorted only when its length changes, so between sorts the order uses stale age and fairshare values. In a busy trace (a submit every ~6 s) this is small. | fidelity-divergence | read | yes, small |
| Q7 | Only the **partition** QOS's limits are enforced (`job.partition_qos`); the job's own QOS is used only for priority. SLURM enforces both (partition QOS taking precedence). The `QOS` docstring says the opposite. On this system the job QOSes only set `MaxSubmit`/`MaxSubmitPU` = 20,000, so this is non-binding here. | fidelity-divergence | read | no (this site) |
| Q8 | A job released from a submit hold has `submit` reset to the release time (`submit_job(time)`), while `max_switch_wait_time` keeps the original. Output `submit`, and any wait computed from it, understates waits for held jobs. `print_sim_result` compares sim `end - submit` against data `… - true_submit`. Phase 3c: check post-processing. | inconsistency | read | yes (metrics) |
| Q9 | `singleton` checks only `running_jobs + queue`. It ignores same-name jobs in reservation queues, `waiting_dependency` and `qos_submit_held`. No singletons in the baseline. | wrong-result | read | yes, when triggered |
| Q10 | `--begin`, `--nodelist` and `--exclude` are parsed but not enforced; such jobs are only flagged `ignore_in_eval`. `afterok`/`afternotok` are treated as `afterany`, and `+time` offsets are ignored. All documented in comments. | fidelity-divergence | read | — |
| Q11 | Hygiene: `ignore_in_eval` can hold `None` or a non-bool (17 rows are `None`); `Dependency.submitted_relevant`/`finished_relevant` are unused; the comment says `after` "waits until the job is submitted" (SLURM: until it starts); duplicate JobIDs are resolved silently (TODO at `:183`); the `_clean_reservations` message format is broken. | hygiene | read | no |
| Q12 | Performance: `Queue.__init__` builds jobs with `iterrows` (part of the 11% init cost); queue removals and membership tests are linear `list` operations (`Job.__eq__` called 79.6M times). | performance | read (profile) | no |

`Job.end_job` and `start_job`, and the QOS start/end/submit/cancel counters,
are otherwise symmetric. The only leak found is R3 (`job.nodes` changing
between start and end).

### 3a.5 `partition.py`, `fairshare.py`, `priority_sorters.py`

Read in full. C3, R5 and P1 are written up in detail below and the rest are
in the table. R4 (fairshare ties) is under Findings.

#### C3 — Power-aware priority cannot be enabled (`crash`, confirmed)

- Setting `power_weight` in the YAML (with `power_alpha/beta/gamma` and
  `power_time_boost_start/end`) raises at init: `ValueError: P_min and P_max
  must be provided for regression energy model.` `Controller.__init__`
  (`controller.py:271-284`) never passes `P_min`/`P_max`. The YAML has `Pmin`/
  `Pmax`, which nothing forwards.
- All six `--power_*` CLI flags (`main.py:273-278`) are parsed but never
  used.
- `slurm.conf`'s `PriorityWeightPower` (764,730,000 here) is read into the config
  (`config.py:71`) but never used. The sorter reads `config.power_weight`.
- `configs/kestrel_conf.yaml` (the README's "live power-aware example") sets
  no `power_weight`, so it runs without the power factor.
- Also (read): if `re_fp` is absent from the YAML, `getattr(..., None)` gives
  None, and `None != ""` sends it to `_initialize_re_map(None)`, which would
  fail. `_power_priority_re` is never registered as a factor (dead code;
  `_power_priority` is the one used).
- Consequence: the public code cannot run the power-aware factor at all.
- Fix: forward `Pmin`/`Pmax`; settle on one source for the weight (YAML key vs
  `PriorityWeightPower`) and wire up or remove the CLI flags.
- Changes output: no for existing runs; enables the feature.

#### R5 — Job-size factor is effectively zero (`wrong-result`, confirmed by arithmetic)

`self.size_weight = size_weight // total_nodes` (`priority_sorters.py:77`)
and `_size_priority = min(job.nodes / 256, 1) * self.size_weight` (`:206`).
The earlier form was `job.nodes * self.size_weight`, i.e. `W·nodes/total`
(git: `ee8d0e4` → `652b7dd`). The cap was added without removing the
division. With `PriorityWeightJobSize` 221,771,700 and 2,314 nodes, the
maximum size contribution is **95,839**, against weights of 30.6M (age),
38.2M (partition), 76.5M (QOS) and 397.7M (fairshare). Job size has no real
effect on priority. The hard-coded `256` is a system-specific constant (it
matches `max_switch_nodes`, but is a separate literal). SLURM's size factor (phase 4.1) is
`(nodes / cluster_nodes + cpus / cluster_cpus) / 2` over the whole cluster,
≈ `nodes / 2452` here: about 23.0M for a 256-node job against the sim's
95,839 maximum.
- Fix: `nodes / total_nodes * W` (or the configured SLURM variant), with no
  literal 256.
- Changes output: yes.
- **Fixed in #32's PR** (`dev/202612311419-job-size-factor.md`): SLURM's
  factor, with all three branches, over slurm.conf's whole-cluster totals.
  A job's CPUs are its nodes × its partition's CPUs per node: SLURM's
  test-only selection at submit sets `total_cpus` to whole-node CPUs for
  jobs in exclusive partitions (`job_test.c:1963-1976`).

#### P1 — Equal-priority jobs start in hash order, not job-ID order (`fidelity-divergence`, confirmed by data)

`sort` orders the queue by `(priority, wait, uniq_id)` ascending and
schedulers pop from the end (`priority_sorters.py:160-178`). `uniq_id` is a
blake2b hash of `jid|submit` (`job_queue.py:1016`), chosen for determinism,
so among jobs with identical priority and wait the order is effectively
random. Array elements and batches of identical jobs are exactly that case.
SLURM breaks priority ties by submit time, then job ID (lower first;
confirmed in `sort_job_queue2`, phase 4.1). Measured on the baseline, grouping jobs whose priority
inputs and request are identical (same submit, user, account, partition,
QOS, nodes, `launch_time`, time limit): 3,724 groups holding 36,555 jobs.
Over pairs within a group that started at different times:
- **real** starts (`true_job_start`): 81 of 1,393,732 pairs start out of
  job-ID order (0.006%);
- **simulated** starts: 833,244 of 1,688,697 pairs (49.3%), i.e. no
  relation to job ID; 2,376 of the 3,724 groups have at least one inversion.

Effect: which element of an array or batch runs first is random, so per-job
waits, and anything matched job-by-job to the trace, differ from reality. Fix: tie-break on numeric job ID (raw ID, then array task
index), keeping `uniq_id` last for determinism. Changes output: yes.

| ID | Finding | Category | Evidence | Output change |
|---|---|---|---|---|
| P2 | `PriorityFlags` (`MAX_TRES` here) isn't modelled, and the multifactor sum stays a float where SLURM truncates to an integer (so SLURM has more ties, which P1's tie-break then decides). Partition and QOS factors are normalised by the maximum in `data_reader` and age runs from `launch_time` (eligibility), which both match SLURM. **Phase 4.1:** truncation confirmed (negligible); `MAX_TRES` has no effect here (no billing weights on simulated partitions). | fidelity-divergence | confirmed (source) | yes, negligible |
| P3 | Each sort evaluates every factor function for every job (`sum([...])` per key; 13.2M factor calls per run). Fairshare, partition and QOS factors are constant within a sort and could be cached per association/partition/QOS. | performance | read (profile) | no |
| F1 | **Fairshare starts with zero usage for everyone** (`fairshare.py:730`, TODO). In the first days of a window every user ranks only by recent sim usage, and combined with R4 the factor at start is an arbitrary spread from 0 to 1. The trace has jobs that ran before `sim_start`, so initial usage could be seeded from them with decay, or the run could include a warm-up period that is excluded from metrics. | fidelity-divergence | read | yes |
| F2 | **The tree counts 4,314 user associations; only 187 user-account pairs run jobs in this window.** The factor is `1 - rank / tot_num_assocs`. The `excess_usr_assocs` workaround for assocs dumped with deleted ones is commented out (`:694-703`, "should be handled in data_reader"), and the config sets `approx_excess_assocs: 0`. SLURM also counts inactive but existing associations, so a large count is not wrong in itself; deleted ones are. 3b: check whether the dump script uses `withdeleted` and whether `data_reader` filters. | fidelity-divergence | confirmed (counts) | yes, if deleted assocs are included |
| F3 | Usage is node-seconds (`job.nodes * Δt`). SLURM charges TRES billing (`TRESBillingWeights`, `MAX_TRES`), which differs from node-seconds for GPU and big-memory nodes. The simulator models whole nodes only. No `shared` partition jobs appear in the baseline output (3b: where they are dropped, and how much load that removes). **Phase 4.1: matches for this site** (exclusive 104-CPU nodes, no billing weights, so billing = 104 × nodes and the constant cancels). | fidelity-divergence (other sites) | confirmed (source + slurm.conf) | no (this site) |
| F4 | Tie detection compares each user's LevelFS with the **last leaf visited anywhere** in the traversal (`:544`), so a user can tie with a user in a different account. Siblings with equal LevelFS are ordered by name, descending (`:592`). Account ties aren't merged (documented NOTE). **Phase 4.1: confirmed** against `fair_tree.c` (ties only between consecutive siblings or under a tied parent; users before accounts at equal LevelFS). **Fixed in #31's PR** with R4 (`dev/202612311119-fair-tree-ties.md`); SLURM 24.05 doesn't merge tied accounts either (see 4.1). | fidelity-divergence | confirmed (source) | yes, small |
| F5 | The periodic usage update for running jobs doesn't cap at `endlimit`, but the update at job finish does (`:441` vs `:478`). 1,081 baseline jobs run past their `endlimit` (trace overruns, ≤ 46 s), so the overrun is counted only if a periodic calc falls inside it. **Corrected and fixed in #31's F5 PR** (`dev/202612311300-fairshare-finish-usage.md`): SLURM's periodic update has no cap either, and its job-end update (`priority_p_job_end`) charges to the real end, so the finish-time cap at `endlimit` was the divergence. Now 1,588 / 1,598 overruns on the 6e675c5 baselines (after R9), 0.008% of root usage. | inconsistency | confirmed (count) | negligible |
| F6 | Hygiene: `excess_usr_assocs` is accepted but unused; `decay_constant_this_traversal` is unused; `update_shares` is never called and, if used, wouldn't set `new_child_usage`, which leaves LevelFS stale. The decay `(1 - ln2/T)^Δt` and usage `nodes·Δt·decay^Δt` match `priority_multifactor.c`, with no double counting at job finish (checked). | hygiene | read | no |
| F7 | `_load_tree_slurm` filters the whole assoc DataFrame per account with `iterrows` (accounts × rows; part of init cost). | performance | read (profile) | no |
| PT1 | Rack = `nid[:5]` (`partition.py:213`), used as the switch unit. See MS1 and the S-list. | system-specific | read | — |
| PT2 | `Partition.add_node` re-sorts the partition's node list on every add (`:203`; O(n² log n) at init; the comment already asks whether a sort is needed). | performance | read | no |
| PT3 | `Node.bf_free_blocks_start` is unused, and the `interval_times` comment describes an abandoned design. | hygiene | read | no |
| PT4 | **`node.free` lead resolved, not a defect.** `free` means "up, unreserved and idle", and the setters keep that consistent. A node going down never has a running job, because `_check_down_nodes` swaps or ends the job before `set_down` (`controller.py:1929`), so `set_up` setting `free = True` is safe. `free` drives only the idle/planned counts in the status line, the sreport log and the hourly table, never scheduling; idle reserved nodes are reported in their own column. | — | read | — |

## Phase 3b: input pipeline review (`data_reader.py`, `config.py`, configs, README)

Read in full. Aggregate checks ran on the raw dumps with a scratch probe that
reads them exactly as `data_reader` does (`dr_probe.py`, counts only). There
were also two small repros (HPE modes, `get_config` reuse) and one
counterfactual run. "Window" means the baseline window 2024-09-01 →
2024-09-04 in the considered partitions.

#### R7 — `default_queue_depth` is never read from slurm.conf (`wrong-result`, confirmed)

`config.py` strips the `SchedulerParameters=` prefix with
`line.lstrip(param + "=")`. `lstrip` removes a **set of characters**, not a
prefix, so it also eats the leading letters of the first sub-parameter when
they are in that set. Kestrel's line begins `default_queue_depth=10750`;
`d` and `e` are stripped, the value is stored as `fault_queue_depth`, and the
sim keeps the built-in 100. Confirmed by loading the baseline config:
`default_queue_depth` 100, `fault_queue_depth` 10750. Any slurm.conf whose
first entry starts with one of `S c h e d u l r P a m t s` loses that entry
the same way. The depth is used for event-triggered passes
(`controller.py:750`). Counterfactual with `default_queue_depth: 10750`:
7,960 of 39,593 common jobs (20%) change start time, almost all by seconds
(p95 0.1 h); mean wait is 5.140 → 5.142 h; `resub_*` rows go from 38 to 52.
Small here, because periodic passes and backfill do most of the starting.
- Fix: `line.split("=", 1)[1]`, or `removeprefix`.
- Changes output: yes, small in this window.

#### R8 — Jobs still pending at `sim_end` are dropped, including 29% of the initial queue (`wrong-result`, confirmed by data)

After building the initial state, `data_reader.py:729` keeps only
`Start <= sim_end`. Non-initialize mode selects `Start.between(sim_start,
sim_end)` (`:731`). Both select jobs on their **outcome**: a job that really
waited past the end of the window is not simulated at all. In the window:
- 8,606 jobs were really queued at `sim_start`; **2,477 (29%)** of them
  started after `sim_end` and are dropped.
- 141 jobs submitted inside the window are dropped for the same reason.

These are exactly the longest-waiting jobs. The simulated queue is shorter
than the real one from the first step, so waits are biased low, and the jobs
that waited longest in reality are never compared. Fix: keep every job
submitted by `sim_end` and run until they finish, or stop at `sim_end` and
treat unfinished jobs as right-censored in the metrics. The validation
figures can't reveal this: post-processing builds the "ground truth" from
the same results pickle, so it misses the same jobs (3c). Changes output:
yes, likely large (not yet measured).

#### R9 — Jobs running at sim start keep their full time limit (`wrong-result`, confirmed)

Initialization shortens these jobs' `Elapsed` to the time remaining
(`:724`), but leaves `Timelimit` unchanged. All 1,607 such jobs in the
baseline output have `endlimit = sim start + full reqtime`. Their real limit
expired earlier by the time they had already run: median 9.5 h, mean
14.7 h, max 38.3 h. Backfill plans around `endlimit`, so it sees these nodes
as busy for longer than they can be, which suppresses backfill early in the
window. Fix: `reqtime = Timelimit − (sim_start − Start)`. Changes output: yes.

#### R10 — Node events that began before sim start are replayed in full from sim start (`wrong-result`, confirmed by data + read)

`get_node_events` keeps events with `TimeEnd >= sim_start` and sets
`Duration = TimeEnd − TimeStart` (`:124`). The controller brings a node down
at the first step at or after `TimeStart`, with `up_time = self.time +
duration` (`controller.py:1926`). So an event that began before the window
keeps the node down for an extra `sim_start − TimeStart`. In the window:
- 38 events on 38 nodes; extra down time median 38.4 h, max 16.3 days;
- 9 of those nodes were really back up before `sim_end`;
- 35 stay down past `sim_end` in the sim (≈ 1.5% of the 2,314 nodes for the
  whole window).

Fix: clip to the window: start at `max(TimeStart, sim_start)` and end at
the real `TimeEnd`. Changes output: yes.

Corrected in #28's second PR (`dev/202612310321-node-events-real-end.md`):
7 of the 38 events are on nodes outside the simulated partitions
(including the 16.3-day one), so 31 events on 31 simulated nodes matter,
with extra down time median 38.4 h, max 54.8 h. Clipping `TimeStart` to
`sim_start` would fire them after the running jobs are placed; the fix
instead keeps each event's real `TimeEnd` and brings the node back then.

#### C4 — Most ARCHER2/LUMI modes crash (`crash`, confirmed)

Repro calls `handle_hpe_specific_features` with string node IDs, as every
node ID now is:

| Setting | Result |
|---|---|
| `nodes_down_in_blades: True` | `TypeError` (integer arithmetic on node names, `:995-998`) |
| `hpe_restrictlong_sliding_reservations: "dynamic+%extra"` | `TypeError` (same, `:1138`) |
| a file path, or comma-separated paths | `TypeError: set expected at most 1 argument` (misplaced parenthesis, `set(convert_nodelist_to_node_nums(...), self.system)`, `:1175`, `:1219`, `:1251`) |
| any path containing `-` | the value is split as `<mode>-<hours>` (`:1049`), so `ValueError` or a wrong path |
| `"dynamic"` | runs, but `nid in hpe_restrictlong_nids` (`:1072`) tests a node name against a dict keyed by time, so the intended skip never happens |

Shipped configs that use the crashing modes: 9 path-valued, 1
`dynamic+%extra`, 2 `nodes_down_in_blades: True` (all in the ARCHER2/LUMI
config folders, whose paths point to personal directories anyway; see
D-list). These modes have not run since node IDs became strings. That
weighs towards "remove" in the S-list decision. Changes output: no.

#### FD1 — DRAIN is modelled as a hard failure (`fidelity-divergence`, confirmed by data)

`get_node_events` maps every state containing `DRAIN` to `DRAIN` and
everything else to `DOWN`. The controller then handles both identically: a
running job on the node is swapped, shrunk or split into `resub_*` (ND1). In
SLURM a draining node finishes its running jobs and only stops accepting new
ones. In the window, **955 of 978 events are DRAIN types** (`DRAIN`, `DRAIN$`,
`DRAIN*`); 22 are DOWN, and 1 is INVAL, which is also mapped to DOWN. So
nearly all of the ND1 eviction machinery, and the `resub_*` rows, exist
because drains are modelled as failures. States without the substring `DRAIN`, such as `DRNG`
(draining), are mapped to DOWN as well (FD1′, phase 4.7). The README says "Drain events are
simulated in a conventional way". Fix: for DRAIN, block new starts on the
node and let the running job finish; keep the swap/split path for real DOWN
events, if at all. `DRAIN*` (not responding) may need to count as DOWN.
Changes output: yes.

| ID | Finding | Category | Evidence | Output change |
|---|---|---|---|---|
| DR1 | **Jobs cancelled while pending are all dropped.** 17,574 of the 49,566 window submissions (35%) were cancelled before starting. sacct writes their `Start` as `None`, which pandas reads as NaN, and `Start.notna()` (`:675`) drops them. The branch meant to keep them (`CANCELLED & Start == End`) matches none (it fits other sacct versions). Effect: their queue time is missing (priority competition, `MaxSubmitPU` counts, backfill plans held for top-priority pending jobs); `Cancelled`/`jobs_to_cancel` never run. Resolves the "cancelled jobs" lead; the early-cancellation lead is moot for this data but still applies when the data has `Start == End`. | wrong-result | confirmed (counts) | yes |
| DR2 | **`shared` partitions are excluded by `considered_partitions` (config), not by cleaning.** Their 64 nodes are disjoint from standard/short/long and overlap only `csc` (no `csc` jobs in the window), so leaving them out removes no load from the simulated nodes here. Resolves the F3 sub-question. GPU partitions are likewise out of scope. | — | read | — |
| DR3 | **Deleted associations reach the fairshare tree** (F2): `slurm_dump.sh:8` and `slurm_dump_anon.sh:35` dump `withDeleted`, without a deleted flag, and nothing filters. Fix: dump without `withDeleted`, or keep only assocs active in or before the window. | fidelity-divergence | read | yes |
| DR4 | Event filter: `TimeEnd >= sim_start` compares strings (fine for ISO times). An open event's `TimeEnd = "Unknown"` passes the filter and then crashes `to_datetime` (none in this dump). There's no upper bound, so 11,089 events after `sim_end` are loaded for nothing. | hygiene (latent crash), performance | confirmed (counts) | no |
| DR5 | **ND3 is latent:** no same-node overlapping events in this dump. `merge_adjacent_down_events` merges only exactly adjacent events with the same state, so overlaps would survive if present. | — | confirmed (counts) | no (this data) |
| DR6 | R6 root cause confirmed at `:880`. Also: the supplementary-reservation merge runs on `JobID` **before** JobIDs are cast to `str` (`:868` vs `:889`), and `read_csv` gives mixed types (3.58M `str`, 623k `int`, 154 `float`), so int-typed IDs can't match. The supplementary file's `array_pos` (959 rows) is ignored, so array elements never match. In this window: 81 matches whichever way it's keyed, so latent here. | wrong-result | confirmed (counts), latent | no (this window) |
| DR7 | Heterogeneous JobID `A+B` becomes `str(A+B)` (`:894`), which can collide with a real job ID. 4 het rows in the window, 0 collisions. README says het jobs are unsupported. | hygiene | confirmed (counts) | no |
| DR8 | Parsers with latent gaps: `timelimit_str_to_timedelta` has no `UNLIMITED` or `MM:SS` case (raises `UnboundLocalError`; every value in this dump is `HH:MM:SS` or NaN). Array expansion ignores `:step` ranges. `get_sbatch_cli_arg` treats a NaN `SubmitLine` as truthy and raises `AttributeError`, and after a boolean flag it keeps scanning into the script's own arguments. | hygiene | read + counts | no (this data) |
| DR9 | slurm.conf node/partition parsing: `feature=` doesn't match the NodeName keyword `Features=`. NodeSet `Nodes=` and partition `Nodes=ALL` aren't supported, and continuation lines aren't handled. A partition with no `QOS=` gets QOS `normal` as its partition QOS (SLURM: none). Kestrel uses none of these, so it's unexercised. | fidelity-divergence (latent) | read | no (this site) |
| DR10 | Per-node `iterrows` over all events and reservations (`:422`, `:437`, O(nodes × rows)), plus row-wise `apply` throughout cleaning (part of the 11% init cost). | performance | read (profile) | no |
| CF1 | **`get_config` mutates the module-level `defaults` dict**, so a second config loaded in the same process inherits the first slurm.conf's values for keys it doesn't set. Reproduced: `bf_interval` 30 s fresh, 99 s after first loading a config whose slurm.conf sets 99. Matters for serve mode, notebooks and tests. Fix: copy `defaults` per call. | wrong-result | confirmed (repro) | no (single-run CLI) |
| CF2 | Built-in defaults that differ from SLURM's: `max_switch_wait` 172,800 s (SLURM documents 300 s; Kestrel sets 172,800, so no effect here, but a site that doesn't set it gets two-day waits; phase 4: confirm the SLURM default). `defer`, `bf_continue` and `JobRequeue` are parsed and never read; the behaviour is hard-coded (always "defer", L2; `bf_queue` always cleared, B3). Their built-in defaults (`defer` and `bf_continue` True) differ from SLURM's (both off), and Kestrel sets `bf_continue` but not `defer`. **Phase 4.2:** SLURM's default is 300 s (confirmed in `slurm.conf.5`). Not deferring affects only interactive allocations at submit, and job-finish passes (where the sim already behaves as non-deferred); batch submit passes happen either way (L2). | fidelity-divergence | confirmed (source) | yes, if honoured |
| DR11 | Jobs in the initial queue are resubmitted at `sim_start + 5 s` (`:719`). Age priority uses the original submit (`SubmitPriority`), but the same-rack wait clock (`max_switch_wait_time`) and QOS submit accounting start at the resubmit, so a job that had already waited two days still waits up to two more for a single rack (MS1). | inconsistency | read | yes, small |
| CF3 | slurm.conf time values are parsed as `days-hours` only. `HH:MM:SS` forms raise, keys are case-sensitive (slurm.conf isn't), and an inline `#` comment would break `int()`. | hygiene (latent) | read | no |
| CF4 | Docs drift. Not in `default_conf.yaml`: the power keys, `supplementary_resv`, `predicted_power`/`predicted_runtime`, `Pmin`/`Pmax` (unused, C3). README errors: "Drain events are simulated in a conventional way" (FD1); `approx_excess_assocs` "trims unused associations" (ignored, F6); `nodes_down_in_blades` and the sliding-reservation option (crash, C4); power-aware section (C3). README Limitations should add DR1 and R8. The comment "Priority weight defaults are set to ARCHER2 defaults" is stale (all defaults are 0). `slurm_dump_anon.sh:85` hard-codes event dates. | hygiene | read | no |

## Phase 3c: periphery (`main.py`, `post_process.py`, `plotting.py`, `interactive_shell.py`, `aux_funcs.py`, `logging_setup.py`, `scripts/`)

Read in full (`plotting.py` skimmed apart from the wait-curve code). Checks:
- a real `--serve` run with a small ZMQ client;
- `post_process.run` on the baseline pickle (output in the scratchpad);
- the wait-curve helpers on its output;
- `to_pickle("")`.

#### PL1 — Wait-over-time figures are empty under pandas 3 (`wrong-result`, confirmed)

Results pickles written under pandas 3 hold `datetime64[us]`.
`compute_wait_event_df` converts to hours with `astype('int64') // 10**9`,
which assumes nanoseconds (`plotting.py:56`), and
`plot_wait_time_over_time` converts back the same way. Every point lands in
January 1970, nothing falls inside the sim window (`_ymax_in_range` returns
None), and `avg_wait` is 1000× too small. With the columns cast to ns, the
same data gives a window maximum of 1216.2 h. Figures 1–3 of `run_all_plots`
(overall, by partition, by QOS) are affected, and so would anything else
that builds datetimes from int64. Same root cause as R6: the code relies on
pandas 2 defaults, and `requirements.txt` is unpinned. Fix: use
`.dt.as_unit("s")`, or plain Timestamp arithmetic. Changes output: figures
only.

#### PP2 — Shrunk jobs produce fake waits in post-processing (`wrong-result`, confirmed, small)

`explode_shrunk_jobs` splits a job whose `node_timeline` has more than one
entry into `resub_shrunk_<jid>_<k>` segments. Each segment copies the
original `submit`, so segment k > 0 shows a "wait" equal to the time until
the shrink (5–19 h in the baseline), and each segment counts as an extra job
in `sim_jobs_df`. For the 8 shrunk baseline jobs, `compare_df` compares a
piece rather than the original job. `root_jid("resub_shrunk_123_0")` returns
`123_0`, which looks like an array element. Fix: give segments `submit =
segment start` (or exclude them from wait metrics) and strip the segment
suffix in `root_jid`. Changes output: post-processed metrics, small here,
larger with more node-down evictions (FD1, MS1 off).

| ID | Finding | Category | Evidence | Output change |
|---|---|---|---|---|
| SV1 | Serve mode: an exception in the simulator thread is printed on the server's stderr only. `_run`'s `finally` closes the slice buffer, and clients get "simulation finished", the same as a normal end (C1 reproduced this way). The run is never saved except at periodic checkpoints, and END kills the daemon sim thread. Fix: record the exception and return it to clients; save results on close. | hygiene (masked crash) | confirmed (C1 run) | no |
| M1 | **The end-of-run summary is always empty for short windows.** `print_sim_result` keeps jobs with `init_time + 2 d < true_submit < max_submit − 2 d`, which keeps 0 rows for any window ≤ 4 days (baseline: 0), and R6 removes almost everything else. It prints `nan` with numpy `RuntimeWarning`s, and `max()` raises on an empty history. | wrong-result | confirmed (baseline log) | summary only |
| M2 | `--output` defaults to `""`, which crashes with `FileNotFoundError` from `to_pickle("")` at the first checkpoint (step 50,000) or the final save, after the run's work is done; logs go to `./logs/logfile_.log`. Fix: make `--output` required (offline mode). | crash | confirmed (`to_pickle("")`) | no |
| PP1 | **ND1 lead resolved for post-processing.** `true_jobs_df` excludes `resub_*` rows, and `compare_df` takes the first simulated attempt per original job (39,582 rows; every original present). `sim_jobs_df` counts every piece as a job (39,631 rows), so the wait-curve and per-group figures include splinters and shrunk segments (PP2). | inconsistency | confirmed | figures, small |
| PP3 | **Initial-state rewrite dilutes comparisons.** `run` restores the original submit for jobs running or queued at sim start, and the true start for running jobs. So the 1,607 jobs running at start have sim wait equal to true wait by construction, and queued jobs carry their pre-window wait in both. Mean sim wait in `sim_jobs_df` is 32.3 h, against 5.14 h measured from sim submit. These jobs are detected by `true_submit == sim_start − 1 s / + 5 s`, so a `--sim-start` that doesn't match the run silently skips the rewrite. Proposal: report window-submitted jobs separately from initial-state jobs. | inconsistency | confirmed | metrics |
| PP4 | `post_process.run` accepts `sim_end` but never uses it (no window filter). Output goes to `../processed_results` relative to the working directory, and figures to `../figures`. | hygiene | read | no |
| Q8′ | **Q8 is latent in this baseline:** no job has `submit ≠ true_submit` outside the initial-state rewrite, i.e. no submit holds occurred. `compare_df.sim_wait_time` uses `submit`, which is reset at hold release, so it will understate waits once holds occur. | inconsistency | confirmed (count), latent | no (baseline) |
| PL2 | `compute_wait_event_df` duplicates each job's row once per node with `iterrows`. | performance | read | no |
| IS1 | The inspector's `step` command can never run: nothing defines `_step_lock` (the README says it is conditional). If it ran, it would call `_step` without advancing time. | hygiene | read | no |
| AX1 | `job_history_to_df` catches any per-job exception, prints it and **drops the job** from the results. It also prints a `\r` progress line for every job (39k lines in each log). | hygiene (latent wrong-result) | read | no |
| SC1 | **`slurm_dump.sh` produces a historic-reservation file `data_reader` can't read.** `sreport ... -n` omits the header, and `get_reservations` reads with `header=0` and named `usecols`. The dump in use has a header with `Id` and `TotalTime` columns, so it came from a different command; `slurm_dump_user.sh` adds the header correctly. Also hard-coded dates, a site-specific `slurm.conf` path (S-list), and `GrpSubmit` listed twice. | crash | read | no |
| SC2 | **`slurm_dump_anon.sh` anonymises only the User and Account columns.** These go out in clear: `SubmitLine` (`--account=`, paths under home directories), `JobName`, reservation names (sinfo), and the events `Reason`/`User` columns (admin usernames). Its assoc dump has no `Shares` column, so real shares are lost (FastSim defaults to 1). There's no sreport dump, event dates are hard-coded (CF4), unquoted `echo $line` collapses whitespace and glob-expands `*`, and it runs one subprocess per line (slow). Also under D-list. | data-policy, hygiene | read | no |

`compare_results.py` compares rows by position after canonicalising values,
which suits the deterministic-baseline workflow. No finding.

## Phase 4: SLURM fidelity

Each "phase 4" item was checked against the SLURM source and man pages, and
the original finding was updated with the result. **Source version:** SchedMD
tag `slurm-24-05-3-1` (shallow clone in the session scratchpad; the man pages
are read from the same tree, `doc/man/man5/slurm.conf.5`). The dumps don't
record which SLURM version Kestrel ran in September 2024. 24.05 was current
then, and the code paths cited here are long-standing, but line numbers are
for this tag only. Verdicts:
- **divergence**: confirmed against source;
- **matches**: the sim does what SLURM does;
- **out of scope**: not decidable from source, or not a SLURM question.

Unless stated otherwise, source paths are under `src/slurmctld/`.

**Summary.**
- **Divergences confirmed:**
  - priority: P1, P4, R5, and P2 integer truncation (negligible);
  - Fair Tree: R4, F4;
  - main scheduler: L2, L3, CF2 (default `max_switch_wait`; `defer` for interactive jobs);
  - backfill: B3, for node changes only;
  - reservations: R2's missing partition filter;
  - topology: MS1 (who waits; dragonfly allows a count of 1 only; wait clock);
  - node states: FD1′.
- **Match SLURM, so not divergences:**
  - B2 and B7;
  - partition-failed withholding;
  - `PriorityTier` ordering and the age factor;
  - F3 and `MAX_TRES`, for this site's exclusive 104-CPU nodes;
  - B3 for reservation changes;
  - the intent of R2's ended-reservation fallback.
- **Out of scope:** `PriorityWeightPower`, `max_switch_nodes` (neither is a SLURM parameter), and the early-cancellation policy (a research decision).
- **New findings:** P4, DR12, OUT1, FD1′.

### 4.1 Priority and Fair Tree

| Item | Verdict | SLURM source | Detail |
|---|---|---|---|
| P1 tie order | **divergence** | `job_scheduler.c:2090-2245` (`sort_job_queue2`) | SLURM's queue order is: jobs with a reservation first, then partition `PriorityTier` (higher first), then priority (higher first), then **submit time** (earlier first), then **job ID** (lower first; array elements use the array's job ID), then array task ID. The sim's `(tier, priority, time − submit, uniq_id)` matches up to the job-ID step and then uses a hash. P1 stands as written. |
| P4 (new) tie order of the initial queue | **divergence** | as above | Initial-queue jobs are resubmitted at `sim_start + 5 s` (DR11), so all 8,606 share one `submit`. The sim's second key (`time − submit`) is then equal for all of them, and ties fall straight to the hash. SLURM would order them by their real submit time. Fix with P1: sort on the original submit time, then job ID. |
| PriorityTier | **matches** | as above | The sim sorts by `partition.priority_tier` before priority whenever tiers differ (the baseline has tiers 1 and 2, the `-stdby` partitions). The docstring in `_partition_priority_tier` quotes only the preemption meaning of PriorityTier, but the sort use is the right one. |
| P2 integer priority | **divergence, negligible** | `plugins/priority/multifactor/priority_multifactor.c:680-791` | The weighted sum is a `double`, capped at `0xffffffff` and returned as `uint32_t`, so jobs within 1 of each other tie and fall to submit time. The sim keeps the float. |
| P2 `PriorityFlags=MAX_TRES` | **matches (no effect here)** | `slurm.conf.5` (`MAX_TRES`, `TRESBillingWeights`) | MAX_TRES only changes how billable TRES is computed from `TRESBillingWeights`. With no billing weights, a job is billed for its allocated CPUs. Of the simulated partitions, only `csc` sets billing weights (no `csc` jobs in the window). No other flag is set. |
| P2 age factor | **matches** | `priority_multifactor.c:2090-2104` | Age is `(now − accrue_time) / PriorityMaxAge`, capped at 1. The sim uses `launch_time` (eligible time). Accrue limits (`MaxJobAccrue*`) aren't in the QOS dump, so they can't be checked. |
| R5 job-size formula | **divergence** | `priority_multifactor.c:2112-2182` | With neither `PriorityFavorSmall` nor `SMALL_RELATIVE_TO_TIME` set (Kestrel sets neither), SLURM uses `(min_nodes / node_count + cpus / cluster_cpus) / 2`, where `node_count` and `cluster_cpus` cover the **whole cluster** (2,452 nodes and 257,936 CPUs in this slurm.conf, including the GPU and other nodes the sim leaves out). For whole-node jobs on 104-CPU nodes this is ≈ `nodes / 2452` (`cpus` is `total_cpus`, which SLURM's test-only node selection at submit sets to the whole nodes' CPUs for jobs in exclusive partitions; found in #32). SLURM's contribution with weight 221,771,700: 1 node ≈ 89.9k, 16 nodes ≈ 1.44M, 256 nodes ≈ 23.0M. The sim's maximum is 95,839. The code has a FIXME saying it should use TRES billing. |
| F3 usage units | **matches (this site)** | `priority_multifactor.c:1184` (`calc_job_billable_tres`), `slurm.conf.5:7470` | SLURM charges billable TRES × time. Every simulated partition is `OverSubscribe=EXCLUSIVE`, every simulated node has 104 CPUs, and there are no billing weights (except `csc`), so billable TRES = 104 × nodes. LevelFS uses usage ratios, so the constant 104 cancels and node-seconds give the same factors. This becomes a divergence for shared partitions, mixed CPU counts or billing weights. QOS `UsageFactor` also scales usage in SLURM, but the QOS dump has no such column, so it can't be checked. |
| R4 tie with infinite LevelFS | **divergence (bug confirmed)** | `plugins/priority/multifactor/fair_tree.c:192-205`, `:358` | LevelFS is `S / U`, infinity when U = 0 ("NOT A BUG"), and the tie test is exact `prev_level_fs == level_fs`, so zero-usage siblings tie. R4 stands as written. |
| F4 ties across accounts | **divergence** | `fair_tree.c:327-395` (`_calc_tree_fs`) | `prev_level_fs` is local to one sibling list. A user ties only with the previous **sibling**, or, as the first child, only if its parent account was tied with the previous entry (`account_tied`). The sim compares with the last leaf visited anywhere, so two users in different, untied accounts with equal LevelFS tie in the sim and not in SLURM. |
| F4 sibling sort | **divergence, small** | `fair_tree.c:136-160` (`_cmp_level_fs`) | Order is LevelFS descending, then **users before accounts** at equal LevelFS (needed for the tie rule above). Tied accounts are merged (`_merge_accounts`) and their children ranked together. The sim orders ties by name, descending, and doesn't merge tied accounts (documented NOTE). **Corrected in #31's PR:** `_merge_accounts` never merges in 24.05. `_count_tied_accounts` (`:251-268`) stops at `if (!next_assoc->user) break;`, and since users sort before accounts the next tied sibling is always an account, so the count is always 0 (same line on upstream master). Not merging matches. Ranking otherwise matches: `fs_factor = rank / user_assoc_count` with competition ranking (tied users share a rank, and the next untied user skips ahead), which is equivalent to the sim's `1 − rank / tot_num_assocs`. |
| C3 `PriorityWeightPower` | **out of scope** | no match in the 24.05 source | Not a SLURM parameter. Relevant to the C3 decision on where the power weight should come from: a YAML key is the natural home, since stock SLURM rejects unknown slurm.conf keys. |

### 4.2 Main scheduler

| Item | Verdict | SLURM source | Detail |
|---|---|---|---|
| L2 scheduling on submit | **divergence** | `proc_req.c:3612-3676` (`_slurm_rpc_submit_batch_job`), `controller.c:2294-2318`, `job_mgr.c:4101-4172` (`job_allocate`) | Every batch submission calls `queue_job_scheduler()`, **whether or not `defer` is set**. The background loop then runs a limited pass (`default_queue_depth`) once `batch_sched_delay` has passed since its last pass (Kestrel sets 20 s; default 3 s). `job_allocate` is called with `allocate = 0` for batch jobs, so a batch job is never started inside the submit RPC. The sim triggers limited passes only on job finish, so a job submitted to an idle partition waits for the next periodic pass (`sched_interval`, 60 s) or a backfill cycle (30 s) instead of ≤ 20 s. Fix: queue a limited pass on submit, rate-limited by `batch_sched_delay` (L4 already lists it as unread). |
| CF2 `defer` | **divergence (interactive jobs only)** | `job_mgr.c:4101-4110`, `proc_req.c:1873-1881` | `defer` changes two things. (1) For salloc/srun allocations, without `defer` SLURM tries to allocate at submit if the job is top priority in its partition. (2) On job completion, without `defer`, `schedule()` is called directly. With `defer` it goes through `batch_sched_delay`. The sim always behaves as if `defer` were set for (1), and as if it were unset for (2) (it runs a pass on finish, subject to `sched_min_interval`). For this site (no `defer`), (2) matches and (1) diverges for interactive jobs only. Batch jobs are unaffected. The sim doesn't know which trace jobs were interactive (the submit line's command would tell). |
| L3 `sched_min_interval` | **divergence, small** | `job_scheduler.c:799-858` (`_sched_agent`) | Every pass, periodic (full queue) or event-triggered, goes through `_sched_agent`. Each waits until `sched_min_interval` after the **end of the previous pass of any kind** (`sched_last` is set after every `_schedule`). The man page says the same ("the minimum time between the end of one scheduling cycle and the beginning of the next"). Kestrel sets 2 s. |
| Partition-failed withholding | **matches** | `job_scheduler.c:1806-2040` (`_schedule`) | On `ESLURM_NODES_BUSY` (and a few rarer errors) SLURM sets `fail_by_part`. It skips later jobs in that partition and removes the partition's nodes from `avail_node_bitmap`. Jobs held by QOS/association limits don't set it (unless `assoc_limit_stop`), and neither does a job in a reservation (only that reservation is blocked). The sim does the same: QOS-held jobs are skipped without failing the partition (`controller.py:1157-1159`). Not checked: SLURM exceptions that Kestrel doesn't use (`bf_min_age_reserve`, `bf_min_prio_reserve`, jobs with a required node list). Resolves the open lead. |

### 4.3 Backfill

| Item | Verdict | SLURM source | Detail |
|---|---|---|---|
| B2 `bf_resolution` rounding | **matches** | `plugins/sched/backfill/backfill.c:2966-2970`, `:3418-3419` | SLURM floors both the planned start and the planned end (`end_reserve`) to `bf_resolution`, and enforces a minimum of one slot. So a plan can end up to `bf_resolution` before the job's limit in SLURM too. B2 is not a divergence. |
| B3 `bf_continue` on state change | **divergence (node changes); matches (reservations)** | `backfill.c:1149-1191` (`_yield_locks`) | After each lock yield, SLURM ends the cycle if partitions, config or **reservations** changed, with or without `bf_continue`. Without `bf_continue` it also ends the cycle on any job or node change. Kestrel sets `bf_continue`, so a node going down or coming up does **not** end the cycle. The sim empties `bf_queue` on node changes (`controller.py:1946-1947`), which diverges. It also empties it on reservation changes (`:2000`, `:2008`), which matches. Its comment "even with bf_continue" is right for reservations only. Reservation ends, deletions and updates bump `last_resv_update` (`reservation.c`, e.g. `job_resv_check` `:7350`, `:7377`). I didn't confirm whether a reservation merely **starting** does. **Answered in #34's fourth PR:** it doesn't; a start only sets node state flags (`set_node_maint_mode`, `last_node_update`), so with `bf_continue` it does not end the cycle (the sim still ends it; left for #40/#41). |
| B7 reservation jobs first | **matches** | `job_scheduler.c:2138-2141`; backfill sorts with the same function (`backfill.c:1883` → `sort_job_queue` → `sort_job_queue2`) | SLURM puts every job that has a reservation ahead of all others, before PriorityTier and priority, in both the main scheduler and backfill. The sim's reservation-first order (`_sched_reservations` before `_sched_main`; reservation jobs popped first in `_prep_bf_q`) is what SLURM does. B7 is not a divergence. |

### 4.4 Reservations

| Item | Verdict | SLURM source | Detail |
|---|---|---|---|
| R2 nodes in partition and reservation | **divergence (bug confirmed)** | `node_scheduler.c:3715-3870` (`_build_node_list`) | A job with a reservation gets `usable_node_mask` from `job_test_resv` (the reservation's nodes). Each candidate node set is then `config nodes ∧ partition nodes ∧ usable_node_mask`. A node must be in both, as the phase 2 check assumed. The sim filters neither the reservation's nodes nor the fallback general nodes by partition. |
| R2 job whose reservation has ended | **matches the sim's intent, with a held-job case not modelled** | `reservation.c:6700-6760` (`job_test_resv`), `:7281-7380` (`job_resv_check`), `:761-800` (`_foreach_clear_job_resv`) | Two paths, depending on timing. (a) While the ended reservation's record still exists, a scheduling pass that tests the job **holds** it (`priority = 0`, an admin hold: "Holding job, expired reservation") and returns `ESLURM_RESERVATION_INVALID`. (b) `job_resv_check` runs every `PERIODIC_TIMEOUT` and purges an ended reservation once it has no running jobs (or is FLEX). The purge **clears the reservation from every pending job** ("linked to defunct reservation, clearing that reservation"), and those jobs then schedule as ordinary jobs in their partition. The sim's comment describes (b), which is right once the R2 condition is flipped and the nodes are partition-filtered. Path (a) is a race in SLURM: a job held that way stays pending until an admin releases it. Whether to model it is a research decision. The trace shows what actually happened to each job. |

### 4.5 Topology (`--switches`, MS1)

| Item | Verdict | SLURM source | Detail |
|---|---|---|---|
| CF2 default `max_switch_wait` | **divergence (default only)** | `job_mgr.c:733` (`max_wait = 300`), `slurm.conf.5:4215-4217` | SLURM's default is 300 s. The sim's built-in default is 172,800 s. Kestrel sets 172,800, so no effect here. |
| MS1 who waits | **divergence (confirmed)** | `job_mgr.c:7362-7369`, `plugins/topology/tree/eval_nodes_tree.c:176-188`, `:701-726` | `wait4switch` is set only when the job has `req_switch`. That comes from `--switches` (`common/slurm_opt.c`), its environment variable, or a site `job_submit` plugin (the Lua API can set `req_switch`, `plugins/job_submit/lua/job_submit_lua.c:973`). No partition, QOS or slurm.conf option sets a default. A job without a request is placed with no wait. So whether Kestrel's jobs carried a switch request remains a site question (submit-line counts are a lower bound). |
| MS1 under `TopologyParam=dragonfly` | **divergence (new detail)** | `eval_nodes_tree.c:1413-1436` (`eval_nodes_tree`), `:176-181` (`_eval_nodes_dfly`) | With dragonfly, a `req_switch` greater than 1 is **reset to 0** ("Maximum leaf switch count >1 probably makes no sense"). Only `--switches=1` waits. A job that can't fit in one leaf switch is spread over as many leaf switches as possible (`doc/html/topology.shtml:150-154`), which is the opposite of the sim's packing. `TopologyParam` entry verbatim (`slurm.conf.5:5875-5882`): "Dragonfly: Optimize allocation for Dragonfly network. Valid when TopologyPlugin=topology/tree." |
| MS1 `max_switch_nodes` | **out of scope (sim-only)** | no match in source | The 256-node threshold above which the sim skips the wait is not a SLURM parameter. |
| MS1 wait clock | **divergence, small** | `eval_nodes_tree.c:182-187` | SLURM starts the wait (`wait4switch_start`) the first time the topology plugin evaluates the job for placement. The sim starts it at submit (`job_queue.py:1029`) and, for initial-queue jobs, at the resubmit time (DR11). |

### 4.6 Cancellation

| Item | Verdict | SLURM source | Detail |
|---|---|---|---|
| Early cancellation (open lead) | **out of scope (research decision)** | — | SLURM cancels when `scancel` arrives. The question is how to replay a cancel time that the trace recorded for a job the sim may start earlier than reality did. Cancelling as soon as the job could start (current code) shortens the queue relative to reality, as the previous maintainer's comment notes. Cancelling only at the recorded time lets the job start first. That is the maintainer's choice; I'd suggest cancelling at the recorded time while pending, and running the job if the sim starts it first. Unreachable today (DR1, DR12). |
| DR12 (new) `Cancelled` is never set | **bug, latent** | — | `data_reader.py:884-886` sets `Cancelled` only when `row.AllocNodes != 0` is False. `AllocNodes` is read as **str** (4,202,533 `str` and 154 `float` values in the dump), and `"0" != 0` is True, so `Cancelled` is `None` for every job. The cleaning filter compares against both `"0"` and `0`. Even the rows the CANCELLED branch keeps (4,940 CANCELLED rows with `Start == End` in the whole dump, none in the window) would become ordinary jobs with zero runtime. This is a second reason, besides DR1, why no job is ever cancelled. Fix with DR1: compare numerically (`pd.to_numeric`). Changes output: yes once DR1 is fixed; no in this window. |

### 4.7 Node events: the 7 post-hoc job/event mismatches

Method:
- A traced baseline run monkeypatched `Job.assign_node`, `Node.set_down` and `Node.set_up` to log sim time for the 9 nodes involved (scratchpad `node_trace2.py`).
- Its final pickle is **byte-identical** to `baseline_5808717.pkl` (`compare_results.py`).
- Caveat for anyone writing a similar probe: the per-step status print ends in `\r` with no newline, so probe lines printed to stdout land mid-line. Split on `\r` before grepping. A first attempt that didn't do this appeared to show nodes never going down.

Result: **all 7 are output artifacts of node swaps.** L1 is not the cause, and the sim's state was right throughout.
- **6 "started on a DRAIN node":** the sim applied each drain on time (0–2 s after the real start) and lifted it 0–9 s after the real end. Each flagged job was assigned to the flagged node only **after** the drain ended. They started elsewhere 79–1,308 s into the drain, and were swapped onto the flagged node 1–37 min later, when their own node went down. The output keeps the original `start` but only the final `assigned_nodes`, so the job appears to start on the drained node.
- **1 "running on a DOWN node":** a 64-node job swapped onto the node after a `DRNG$` event. The sim applied that event 19 s late as a DOWN.
- L1 lateness was seen directly here (0–19 s), within its bound.

| ID | Finding | Category | Evidence | Output change |
|---|---|---|---|---|
| OUT1 (new) | **The output doesn't record node swaps.** `assigned_nodes` is the final set, and `node_timeline` records only shrinks (count changes), so post-hoc placement checks against node events or reservations can't be done from the pickle. The phase 2 "double-booking" (1,040 pairs) and these 7 mismatches are all this artifact. Fix: append `(time, removed, added)` to a swap history on the job. | inconsistency (output) | confirmed (trace) | output columns only |
| FD1′ (new detail) | `DRNG` and `DRNG$` (draining: running jobs continue, no new ones) don't contain the substring `DRAIN`, so `get_node_events` maps them to **DOWN**: 321 events in the dump (none starting in the window). `BOOT^` (7) also becomes DOWN. Fold into the FD1 fix with an explicit state map. | fidelity-divergence | confirmed (counts) | yes, outside this window |

### S-list — system-specific code (inventory in progress)

| Where | What | Proposed |
|---|---|---|
| `aux_funcs.py:141` | `system == "kestrel"` node-name regex (HPE Cray xname) | generic SLURM hostlist parser; drop `system` key |
| `partition.py:213` | rack = first 5 chars of node name; used as the switch unit for the same-rack wait in all three schedulers (MS1) | leaf switches from `topology.conf`, or a config mapping; only for jobs that request `--switches` |
| `job_queue.py:491-495` | ARCHER2: every job in QOS `short` without a reservation is put in reservation `shortqos` (applies to any system with a QOS named `short`; none on Kestrel) | config (QOS → reservation map) or plug-in |
| `priority_sorters.py:206` | job-size factor capped at a literal 256 nodes (R5) | remove; use `nodes / total_nodes` or the configured SLURM variant (removed in #32) |
| `data_reader.py:744-754` | ARCHER2 accounting fix: user `00:00:00` reassigned to the other user of a two-user account | config flag or remove |
| `data_reader.py:189` | any reservation with "repair" in its name is impromptu | config only (`impromptu_reservation_names`, or a pattern) |
| `data_reader.py` (≈400–470, 983–1342), `controller.py:2121` | HPE/ARCHER2 sliding reservations and LUMI blade-down grouping; most modes crash today (C4) | plug-in or remove (decide after inventory; C4 favours remove) |
| `scripts/slurm_dump.sh:24` | copies `slurm.conf` from a site-specific path | take the path as an argument or from `$SLURM_CONF` (as `slurm_dump_user.sh` does) |
| `configs/hpe_configs/` | 11 ARCHER2 configs | depends on the row above; also see data-policy |

### D-list — data policy (CONTRIBUTING §5)

- `configs/hpe_configs/*.yaml` contain absolute paths into a personal home
  directory, including a username.
- `configs/kestrel_conf.yaml` lists internal reservation names.

- `scripts/slurm_dump_anon.sh` is presented as the anonymising dump, but it
  leaves names in several columns and files (SC2).

The first two are already in public history; all are to be triaged.

## Phase 5: triage

Findings are grouped into fix issues **#15–#44**, plus the existing #13
(PP4 added by comment). They were drafted as T1–T30, and Tk is #(14+k);
the drafts were opened as written on 2026-12-10, after maintainer review.
The issues are high-level per AGENTS.md: they cite finding IDs and this
note, and the detail stays here.

### Rules for the fix phase

- **Tier 1, schedule byte-identical.** Crashes, latent bugs, hygiene,
  performance and output-schema work. Each PR is verified with
  `compare_results.py` against the current baseline. If a tier-1 PR turns
  out not to be byte-identical, the change that moved the output is split
  into its own tier-2 PR. Some tier-1 PRs change output columns or
  figures but not the schedule (#17, #25, #26). Those verify that the
  schedule columns are identical and describe the column change.
- **Code the baseline never runs.** Phase 1 coverage lists reservations,
  power priority, QOS holds, cancellation and the HPE modes. A
  byte-identical baseline proves nothing there, so fixes in those paths
  come with tests built from the audit repros. Decided: add pytest in the
  first fix PR (CONTRIBUTING says a test suite is planned). Two more
  baselines join when their features first run: a reservation baseline
  after #40 and a power plug-in baseline after #20.
- **Tier 2, behaviour-changing: one PR per change.** An issue may bundle
  related changes. Each one still lands in its own PR with its delta
  measured; earlier PRs say "Part of #N" and the last one closes the issue.
  That keeps one change per squash commit on master. After each tier-2
  merge, master's output becomes the new baseline.
- **Standard delta report** (`scripts/delta_report.py`, added with #27 and
  reused afterwards). Jobs are matched by `uniq_id`. The report gives:
  - mean, median and p95 wait (`start − submit`) over original jobs
    (`resub_*` excluded) and over all rows;
  - the number of jobs whose start changed;
  - the `resub_*` count;
  - multi-rack placements;
  - jobs added or removed.

  Deltas depend on the order fixes land in, so each report names the
  baseline commit it was measured against.
- **Before the first fix PR:** add the no-system-specific-code rule to
  AGENTS.md and CONTRIBUTING (attached to #15).

### Draft issues

Tier 1 (schedule byte-identical):

| Issue | Title (short) | Findings | Output change | Depends on | Decision needed |
|---|---|---|---|---|---|
| #15 | Crashes and latent errors in input parsing and config loading; no-system-specific-code rule; pytest | Q4, M2, DR4, DR8, AX1, CF1, CF2 (built-in defaults), CF3, DR9 | none expected; DR8's flag-scan fix to be verified | — | decided: add pytest |
| #16 | Serve mode crashes on its first step and reports a normal end | C1, SV1, I1 | none | — | — |
| #17 | pandas 3 breaks `ignore_in_eval` and the wait figures; pin dependencies | R6, PL1, Q11 (`None` values) | `ignore_in_eval` column, end-of-run summary, figures; schedule identical | — | — |
| #13 | (existing) Output paths outside the repo; add PP4 by comment | #13, PP4 | none | — | — |
| #18 | Job-queue holds, dependencies and limits | Q1, Q2, Q3, Q5, Q9 | none in baseline (latent); tests | — | — |
| #19 | Latent crashes and input errors in reservation handling | C2, B4, DR6 | none in baseline (latent); tests | — | — |
| #20 | Move power-aware priority into a plug-in (it currently cannot be enabled) | C3 | none for runs without the plug-in; plug-in baseline | #15 | decided: plug-in (power accounting stays in core); interface by design comment |
| #21 | Remove system-specific code from `scheduler/` | S-list (except rack, #37, and the 256 literal, #32), C4, `configs/hpe_configs/` | none (Kestrel config gains the moved settings) | #15 (rule) | decided: remove HPE modes |
| #22 | Dump scripts and data policy | SC1, SC2, DR3 (dump side), D-list, hard-coded dates, site path | none (scripts) | — | decided: clean up going forward, no history rewrite |
| #23 | Hygiene and docs drift | L5, RS3, I2, I3, Q11 (rest), F6, PT3, DR7, CF4, IS1, main-loop `min()` fold, `_print_stats` hour-of-day | none | — | — |
| #24 | Behaviour-preserving speed-ups | main-loop bookkeeping, per-step I/O, P3, B9, Q12, MS3, F7, PT2, DR10, PL2, RS2 (B8 moved to #34, 2026-12-29) | none | — | — |
| #25 | Record node swaps in the output; keep the original submit for held jobs | OUT1, Q8 | new output column; `submit` for held jobs (none in baseline) | — | schema (design comment) |
| #26 | Post-processing metrics | PP1, PP2, PP3, M1, Q8′ | post-processed metrics only | #25 (Q8) | report initial-state jobs separately; window-truncated metrics (with #29) |

Tier 2 (behaviour-changing; one PR per finding):

| Issue | Title (short) | Findings (one PR each) | Delta so far | Depends on | Decision needed |
|---|---|---|---|---|---|
| #27 | `default_queue_depth` lost when parsing SchedulerParameters; delta report tool | R7 | measured (3b): 20% of starts move, mostly by seconds; mean wait 5.140 → 5.142 h | — | — |
| #28 | Initial state at sim start | R9, R10 | not measured | — | — |
| #29 | Jobs still pending at `sim_end` are dropped | stop at `sim_end` (+ L6, L8), R8, DR13, DR15 | stop at `sim_end` (first PR): window metrics identical on both baselines, 891 / 897 jobs written as running at `sim_end` and 1 / 30 with no start; R8 prototype (measured in chat): 2,618 jobs added, 89% / 90% of starts move | #26 (metrics) | decided: keep all jobs, stop at `sim_end`, window-truncated metrics |
| #30 | Node-down shrink/terminate leaks QOS quota, power and energy | R3 | harness: quota and power drift (3a) | — | — |
| #31 | Fair Tree ties | R4 (bug) with F4 (one PR, agreed 2026-12-31: R4 alone moves factors further from SLURM's), then F5 | R4+F4 (#72): 85% / 83% of starts move, median 3 min 45 s / 1 min 8 s; F5: 14,272 starts move (median 12 s) without the plug-in, power output identical | — | F4 is a divergence |
| #32 | Job-size priority factor is effectively zero | R5 (+ 256 literal) | measured (#32): 89% / 67% of starts move, median 14 min / 1 min 15 s; mean wait 5.181 → 5.131 / 4.639 → 4.631 h, median 0.551 → 0.875 h without the plug-in | — | decided: SLURM whole-cluster formula |
| #33 | Equal-priority tie order | P1, P4, P2 (optional) | P1 inversions measured (3a.5) | — | — |
| #34 | Backfill correctness and `bf_continue` | B1, B5, B6, B3, B10; then B8 (performance, byte-identical; moved from #24) | B1 measured (#34's first PR): 81% / 63% of starts move, median 11 min 12 s / 18 s; mean wait 5.131 → 5.135 / 4.631 → 4.630 h; B5 (second PR): byte-identical on both baselines; B6 (third PR): 23,422 / 27,172 starts move, median 52 s / 25 s; mean wait 5.135 → 5.123 / 4.630 → 4.630 h; B3 (fourth PR): 36,361 / 35,024 starts move, median 12 min 40 s / 2 min 22 s; mean wait 5.123 → 5.335 / 4.630 → 4.730 h (through B10's stale map); B10 (fifth PR): 37,048 / 36,873 starts move, median 28 min 31 s / 8 min 22 s; mean wait 5.335 → 4.997 / 4.730 → 4.635 h; B8 (sixth PR): byte-identical, wall time 255.7 → 187.0 s (−27%) / 249.6 → 174.9 s (−30%) | — | B3 is a divergence |
| #35 | When scheduling passes run | L2, L3, L1 | not measured | #15 (config) | — |
| #36 | SchedulerParameters limits not modelled | L4 | — (feature) | #35 | priority vs other work |
| #37 | Make the same-rack wait configurable | MS1 (decided), PT1, MS2, wait clock (4.5, DR11) | `max_switch_wait: 0` measured (3a.1) | — | decided: default `all`; revisit after #38 |
| #38 | Honour per-job `--switches` | MS1 follow-up, 4.5 dragonfly rule | — (feature) | #37 | — |
| #39 | Jobs cancelled while pending never enter the sim | DR1, DR12, early cancellation | not measured (35% of window submissions) | #18 (Q2) | decided: never-run jobs queue until their cancel time, never start (B) |
| #49 | Supplementary reservations are dropped under pandas 3 (found in #17) | R6b | measured (#17): 31,436 of 39,582 starts move; mean wait 5.140 → 5.065 h | — | — |
| #40 | Reservations active at sim end are dropped | R1 + Option A (decided), `initialize` start filter | partial (3a.3: mean 5.14 → 5.81 h, machine-wide reservation excluded) | #19, new dumps | — |
| #41 | Reservation jobs ignore their partition and fall back to general nodes while the reservation is active | R2, RS1 | not measured | #40 | decided: hold race not modelled |
| #42 | DRAIN is modelled as a hard failure | FD1, FD1′, ND3 | not measured | #30 | decided: DRAIN lets jobs finish; DOWN keeps the swap model |
| #43 | Fairshare starting state | F1, F2/DR3 (filter side) | not measured | #22 (DR3 dump side) | decided: seed by perfect replay; adopt only if evaluation beats a clean slate |
| #44 | Design: revisit the node-failure model (same work as the machine) | ND1, ND2 | — (design discussion) | #42 | design |

Why #41 waits for #40: with R1 unfixed, a job's reservation has no
nodes. Flipping R2's condition would then keep the 19 baseline
reservation jobs pending while their reservation is still "active", which
runs past the window. They would vanish from the output (Q2's
termination rule) instead of running.

**Proposed tier-2 order.** Clear bugs first, smallest and most isolated
first. Divergences come after, once their decisions are made.
1. Bugs:
   - #27 (R7)
   - #28 (R9, then R10)
   - #30 (R3)
   - #31 (R4 with F4, then F5 straight after, agreed 2026-12-31)
   - #32 (R5)
   - #34 (B1, B5, B6)
   - #29 (R8)
   - #39 (DR1)
   - #49 (R6b, added 2026-12-14)
   - #40 (R1)
   - #41 (R2)
2. Divergences:
   - #33
   - #31 (F4, F5): moved up with R4
   - #34 (B3, then B10, agreed 2027-01-01; both done, then B8; #34 closed)
   - #35
   - #37 (wait clock)
   - #42
   - #43
   - #38
   - #36
   - #44, after its design discussion

R8, DR1 and R1 change which jobs and reservations are simulated, so the
largest shifts come from them. Running them after the engine bug fixes
keeps the engine fixes' deltas comparable with the audit's numbers.

### Findings with no issue

- **No action (match SLURM or not a defect):** B2, B7, ND4, PT4, DR2,
  RS4. DR5 is covered by ND3 in #42.
- **Deferred divergences.** No issue unless the maintainer wants one:
  - Q6, stale sort between length changes (small). #20 found that SLURM
    recomputes every factor once per `PriorityCalcPeriod`, and schedulers
    sort by the stored priority, so the faithful fix is that cadence for
    all factors. Opened as #55 (2026-12-28), with Q6 folded in;
  - Q7 moved to #46 after the #15 review (2026-12-11): SLURM resolves each
    limit separately along partition QOS → job QOS → associations, so a
    job-QOS limit the partition QOS doesn't set is ignored by the sim;
  - Q10, `--begin`, `--nodelist` and `--exclude` are not enforced (a feature);
  - CF2, the interactive-job `defer` path (needs interactive jobs identified from the submit line);
  - F3, billing for shared or mixed nodes (matches at this site; revisit if shared partitions are simulated).

  The partition-failed withholding lead matches SLURM, so it needs no issue.

### Decisions for the maintainer

All answered 2026-12-10 (two rounds):
1. **Issue granularity:** bundled issues, one PR per behaviour change.
   Agreed.
2. **pytest in #15:** agreed.
3. **#20 power-aware priority:** research customisation, so it lives in a
   plug-in. That settles where the weight comes from: the plug-in's own
   config. Core stops reading `PriorityWeightPower` and drops the
   `--power_*` flags. Power **accounting** (`power_usage`, energy, the
   power CSV) stays in core. This is the first concrete need for the
   plug-in mechanism, so the interface goes to a design comment.
4. **#21 HPE modes:** remove. Agreed.
5. **#22 data in public history:** clean up going forward; no rewrite.
6. **#29 R8.** Rejected: a cool-down that keeps simulating past `sim_end`
   until every window job has started. The maintainer's point: as those
   jobs start, the cluster empties, so they land in slots that wouldn't
   really have been open, and only the window matters. What R8 actually
   breaks is the queue **during** the window: jobs that really waited past
   the end are missing, so every other job sees less contention.
   Decided:
   - input every job queued at sim start or submitted by `sim_end`,
     whatever its real start;
   - stop at `sim_end`, writing unstarted jobs to the output with no
     start;
   - metrics treat the sim and the trace alike: wait truncated at
     `sim_end` (`min(start, sim_end) − submit`), plus the count of jobs
     not started by `sim_end`. Averaging only over started jobs would drop
     the longest waiters again.
7. **#32 R5:** SLURM's whole-cluster formula. Agreed.
8. **#37:** default `all`; revisit `requested` after #38. Agreed.
9. **#39 early cancellation:** under the same-work rule, jobs that never
   ran never start in the sim. Variant B: the job is queued until its
   recorded cancel time, then cancelled, and is skipped whenever it is
   selected to start (no start, no partition block). Jobs cancelled while
   running replay their recorded runtime as now.
10. **#41 hold race:** after a job's reservation ends it schedules as an
    ordinary job in its partition. SLURM's rare admin-hold case is not
    modelled.
11. **#42:** DRAIN lets running jobs finish; DOWN keeps the swap model.
    The swap model was a deliberate way to preserve work and is to be
    revisited for a better design (#44, which takes ND1 and ND2).
12. **#43:** seed usage by replaying pre-window jobs as they ran, with
    decay (`PriorityDecayHalfLife` 14 days at Kestrel). Without allocation
    information the factor is wrong either way, so the issue must show
    whether seeding beats a clean slate. It compares clean, seeded and a
    long-warm-up reference against early-window waits and start order in
    the trace.

## Open leads (not yet findings)

Noted while reading `_sched_main`, `_sched_reservations` and
`_check_down_nodes`; to be resolved in phases 3–4:

- ~~Cancelled jobs are absent from the results~~: resolved in 3b (DR1).
  Jobs cancelled while pending never enter the sim; `job_history` would
  also miss them, since it is appended only in `_end_job`.
- **Early cancellation** (`controller.py:1069`, `:1193`): a job with any
  recorded cancel time is cancelled as soon as it could start, even if its
  real cancel time is later. A comment by a previous maintainer questions
  this (queues would be shorter than reality). Phase 4.6: not a SLURM
  question; a research decision for triage. Unreachable today (DR1, DR12).
- ~~Partition-failed node withholding~~: matches SLURM (phase 4.2).
- **Rack as switch proxy**: `max_switch_nodes`/`max_switch_wait` group
  nodes by `node.rack` (first 5 chars of the name, an HPE Cray cabinet).
  SLURM's `--switches` uses `topology.conf` leaf switches. Fidelity and
  system-specific.
- ~~`_sched_reservations` keeps iterating~~: RS2.
- ~~`_find_replacement_node` planned status~~: ND4, not a defect.
- ~~Post-hoc event checks flagged 7 jobs~~: resolved in phase 4.7. All
  are swap artifacts in the output (OUT1), not L1.
- ~~Main-loop timing~~: resolved in 3a.1 (no defect).
- `_print_stats` rate-limits by hour-of-day (`self.time.hour`), so a time
  jump of exactly N days skips a print; cosmetic.
- Per-step I/O: `\r` status print, sreport log line, power CSV `flush()`.

## Next

- Phase 5 (triage) is done. On 2026-12-10, after maintainer review:
  - fix issues #15–#44 were opened as drafted;
  - PP4 was added to #13 by comment;
  - #14's phase subtasks were ticked;
  - the no-system-specific-code rule subtask moved to #15, the first fix
    PR.

  The audit PR (#45: this note plus the `scripts/` audit tools) merged
  on 2026-12-10 and closed #14. The fix phase started with #15
  (`dev/202612102258-input-config-fixes.md`). Tier-2 order is in "Phase
  5: triage". New findings made during the fix phase are recorded in the
  fix's dev note and listed here:
  - Q13 (#15's note): `Dependency` keeps only the last condition of a
    multi-condition dependency; latent here; for #18;
  - DR8b (#15's note): unexpanded array ranges were end-exclusive; fixed
    in #15;
  - CF2 addition (#15's note): built-in `sched_min_interval` was
    2,000,000 µs, SLURM's default is 2 µs; fixed in #15.
  - From the #15 review (2026-12-11): Q7 now has an issue, #46 (planned
    after #18); recording the dump time in the dump scripts was added to
    #22.
  - SV2 (#16's note, `dev/202612111225-serve-mode-fixes.md`): a serve GET
    beyond `last_acked_t + buffer_seconds` deadlocked; fixed in #16;
  - SV3 (#16's note): slices between two steps carried the later step's
    running set, so starts and finishes showed early by the step gap;
    fixed in #16;
  - I1b (#16's note): the pause handler's abort branch called `sys.exit`
    without `import sys` in `controller.py`; fixed in #16 by the I1 move;
  - the inspector's `step` command never worked (it needed a `_step_lock`
    nothing defines, and `_step` doesn't advance the clock); removed in
    #16, with a design for building it later in #16's note.
  - R6b (#17's note, `dev/202612112159-pandas3-missing-values-and-time-units.md`):
    under pandas 3 the supplementary-reservation fill tests a NaN
    `ReservationArg` for truthiness and never uses the supplementary
    reservation, so 63 baseline jobs run as ordinary jobs. Fixing it moves
    31,436 of 39,582 starts (mean wait 5.140 → 5.065 h), so it is held for
    its own tier-2 PR: issue #49, placed before #40 (2026-12-14);
  - PL1b (#17's note): the renewable-energy loader assumed nanoseconds;
    fixed in #17;
  - R6c (#17's note): results pickles held NaN instead of `None` in text
    columns under pandas 3; fixed in #17.
  - PP4 (#13's note, `dev/202612141154-post-processing-output-paths.md`):
    output paths fixed in #13. `sim_end` is kept and documented as unused;
    the window filter stays with #26/#29 (decided 2026-12-14). Also fixed
    in #13: the figure directory used the results directory's `stem`, so a
    dotted name lost its tail.
  - #18's note (`dev/202612141250-job-queue-holds-and-dependencies.md`):
    Q1, Q2, Q3, Q5, Q9 and Q13 fixed. New: Q14 (a singleton-only
    dependency crashed at load) and Q15 (an OR dependency on a job missing
    from the trace waited for its other parts) fixed there; Q16 (the
    "remove met dependencies" branch never fires; fixing it changes 2
    baseline rows' `dependency` and `ignore_in_eval`) recorded for a
    decision (moved to #23 in review). The unused
    `submitted_relevant`/`finished_relevant` (part of Q11, #23) were
    removed with the restructure. Q17 (zero association limits in the dump
    drop trace jobs; not on Kestrel) was raised in review: issue #52.
  - #19's note (`dev/202612281326-reservation-latent-fixes.md`): C2, B4
    and DR6 fixed. C2's overlaps come from several reservation segments
    falling due in one sim step; the small cases show late releases, not
    the crash. DR6 has no effect until R6b (#49) lands. Not changed: a
    segment that starts and ends between two steps still holds its node
    for one step (with #40).
  - #20's note (`dev/202612281435-power-site-factor-plugin.md`): C3. The
    power factor is a SLURM-style site-factor plug-in
    (`PrioritySiteFactorPlugin`, set at submit, updated once per
    `PriorityCalcPeriod`, unweighted) in `plugins/power_site_factor.py`;
    the renewable-energy variant is removed. Power baseline added. Found:
    SLURM recomputes all priority factors once per `PriorityCalcPeriod`,
    while the sim does at sort time. This extends Q6; both are #55.
  - #21's note (`dev/202612281601-remove-system-specific-code.md`): the
    S-list items in #21 and C4 are done. Node names are SLURM hostlists
    (`system` removed); "repair" became a `"*repair*"` pattern in the
    Kestrel config; the QOS `short` rule, the `00:00:00` user fix, the
    HPE/LUMI modes and the 39 ARCHER2/LUMI configs are removed. New: NO1
    (nodes of equal weight are chosen in name order; SLURM uses slurm.conf
    order, and expands hostlists with three or more groups in a different
    order); not changed here, issue #57 (tier 2, opened in the #21 review).
  - #22's note (`dev/202612282200-dump-scripts-and-data-policy.md`): SC1,
    SC2, DR3 (dump side) and the D-list done; the scripts take their window
    as options, find `slurm.conf` as SLURM does, and write `dump_time.txt`
    (new config key `dump_time`). `scripts/anonymise_dump.py` replaces every
    identifying field. New: SC3 (`slurm_dump.sh` association dumps lost
    their shares: sacctmgr's header is `Share`) and SC4 (`CANCELLED by
    <uid>` in `State`) fixed there; SC5 (`Fairshare=parent` prints `parent`)
    and DR14 (a job without an association crashes at submit) for #43; DR13
    (trace records split over lines are dropped by the reader) for #29. F2's
    4,314 user associations came from sshare, so none is deleted.
  - #23's note (`dev/202612282315-hygiene-and-docs-drift.md`): L5, RS3,
    I2, I3, Q11 (rest), F6, PT3, DR7, the main-loop `min()`, `_print_stats`
    and CF4 done; IS1 was already done in #16. Q16 fixed (output columns
    only). `approx_excess_assocs` kept, documented as having no effect, for
    #43. New: DR15 (`RESIZING` records read as separate jobs; none in the
    window), added to #29. I4 (raised in review: the power log's predicted
    power is 0 without predictions and NaN once a job without one starts)
    led to #60 (tier 1, output-schema): predictions move from the core into
    the power plug-in's parameters, which removes the code I4 is in.
    #60's place: tier 1, after #26 (agreed 2026-12-29), since #26 is the
    post-processing work that predicted power over time moves into.
  - #24's note (`dev/202612291244-behaviour-preserving-speed-ups.md`): the
    main-loop bookkeeping, P3, B9, Q12, F7, PT2, DR10, PL2 and RS2 done,
    each byte-identical on both baselines (results and run logs). A 3-day
    run is about 16% faster (no plug-in 248 → 207 s, power plug-in 240 →
    202 s, medians of three). Measured and not changed: per-step I/O (about
    2%; the flushes keep the logs crash-safe and tail-able), MS3 (its
    removals are negligible), DR4's upper bound (events after `sim_end`
    still act on jobs running past it). B8 moved to #34, after its other
    PRs, since it restructures the same code (2026-12-29). New: the
    dependency re-test every step (4.2% of the profile) is #62 (tier 1,
    after #24).
  - #25's note (`dev/202612292221-node-changes-and-held-submit.md`): OUT1
    and Q8 done (design agreed 2026-12-29, comment on #25). New output
    columns `node_changes` (swaps and shrinks) and `resubmit` (QOS
    submit-hold release); `submit` stays the trace submit. Every old column
    identical on both baselines. New `scripts/check_placement.py`: no node
    is held by two jobs at once on either baseline; every one of phase 2's
    1,040 pairs involves a job with node changes. Left for #26: per-segment
    node sets for shrunk jobs in post-processing.
  - #26's note (`dev/202612292345-post-processing-metrics.md`): PP1, PP2,
    PP3, M1 and Q8′ done, with #29's window-truncated waits and
    not-started counts (design agreed 2026-12-29, comment on #26).
    Post-processing now has one row per trace job (`sim_jobs_df`), a new
    `sim_segments_df` (node sets from `node_changes`), a `cohort` column,
    `window_wait_time`/`started_by_end`, and `window_summary` (printed at
    the end of a run, saved as `summary.csv`). Simulator results and run
    logs identical on both baselines. New: before, `compare_df` compared
    each shrunk job's splinter with the trace job (8 and 31 jobs), and two
    shrunk jobs running at start lost their pre-window node use. The 512
    `ignore_in_eval` jobs queued at start are all `ReqNodeNotAvail`. #29
    only has to write unstarted jobs out; the metrics already count them.
  - #60's note (`dev/202612301410-predictions-in-power-plugin.md`): the
    job predictions move from the core into the power plug-in's
    parameters (design agreed 2026-12-30, comment on #60), as a SLURM
    site-factor plug-in reads its own data. I4 is fixed by removing the
    controller's predicted total. Results lose `predicted_power`/
    `predicted_runtime` and gain `trace_jid` (the trace job a `resub_*`
    job's work belongs to; the plug-in looks jobs up by it); the power log
    loses `predicted_power_usage`, now `post_process.py --predicted-power`.
    Every other column, schedule and `site_factor` included, identical on
    both baselines. The post-processed series matches the old logged total
    except #30's shrink leak (7.36 / 23.32 kW at the end), so R3 drifts the
    old predicted column as it does `power_usage`.
  - #62's note (`dev/202612302339-dependency-recheck-measured.md`): the
    every-step dependency re-test stays (decided 2026-12-31). An
    event-driven version (re-test a waiting job only when a job it waits
    on, or one with its user and name, starts, ends, is cancelled or is
    rejected) cut `can_release` calls from 13.9M to 1,804 and was
    verified identical, but saved only a few percent of wall clock, added
    about 130 lines and six report call sites in paths #39, #44, #29 and
    #34 will change, and SLURM itself re-tests every pending job on each
    scheduling pass. The design and its verification are in the note, to
    revisit if a trace (e.g. many waiting singletons) makes the loop
    expensive. Landed: 17 tests pinning dependency releases. New: L6 (a
    reject or cancel that would release a waiting job, when nothing is
    left queued or running after it, ends the run first; for #52 or #29)
    and ND5 (the rest of a shrunk singleton waits for its parent, since
    `resub_*` jobs share its dependency; for #44).
  - #27's note (`dev/202612310145-default-queue-depth-and-delta-report.md`):
    the first tier-2 fix. R7 fixed: the first SchedulerParameters entry is
    read whole, so Kestrel's `default_queue_depth=10750` applies to
    event-triggered passes. The results equal master run with the depth
    set in the YAML. Against the 6b77a21 baselines: without the plug-in,
    7,960 of 39,593 starts move (median 8 s), mean wait 5.140 → 5.142 h,
    `resub_*` 38 → 52, the audit's 3b numbers exactly; with the power
    plug-in, 26,464 of 39,598 move (median 1 min 24 s), mean wait 4.935 →
    4.947 h. The standard delta report is `scripts/delta_report.py`; it
    adds the window metrics of #26 to the Phase 5 list. The rack rule is
    now `partition.node_rack`, which the report shares. New: L7 (an
    event-triggered pass tests `default_queue_depth + 1` jobs in SLURM,
    exactly the depth in the sim, and SLURM doesn't count jobs skipped by
    its earlier checks; no effect on Kestrel, where the queue stays under
    the depth; for #35).
  - #28's first note (`dev/202612310221-running-jobs-time-limit.md`): R9
    fixed. A job running at `sim_start` keeps only what is left of its
    time limit, `Timelimit − (sim_start − Start)`, so its `endlimit` is
    its real start plus its limit (SLURM's `job_end_time_reset`).
    Post-processing restores the full limit. Against the 9a858c7
    baselines: 35,463 / 35,214 of 39,583 starts move (no plug-in /
    power plug-in; medians 13 min 50 s / 7 min 55 s); mean wait 5.142 →
    5.101 h / 4.947 → 4.751 h. Backfill now plans the running jobs'
    nodes free hours earlier, and the two 150-node jobs queued at start
    start on the first day instead of the third (one of them without
    the plug-in); the rest is knock-on, with signs that differ between
    the two configs. R10 is #28's second PR.
  - #28's second note (`dev/202612310321-node-events-real-end.md`): R10
    fixed, and with it the up-time question: a node is back at its
    event's real `TimeEnd` (SLURM records when the node was resumed and
    has no duration), not at the firing step plus the duration. Events
    that began before `sim_start` still fire at the first step, before
    the running jobs are placed. Node-hours down in the window now match
    the trace (+51 before, on the 31 pre-window nodes). Against the
    3a9fbdd baselines: 32,346 / 31,547 starts move (medians 6 min 15 s /
    2 min 18 s); mean wait 5.101 → 5.202 h / 4.751 → 4.646 h. The
    pre-window part alone moves 19,189 / 18,158 starts and shortens
    waits a little on both configs (5.093 / 4.689 h); the seconds the
    in-window part moves spread from the first day and set the sign,
    which differs between the configs. #28 is closed.
  - #30's note (`dev/202612311010-node-down-accounting.md`): R3 fixed. A
    shrink gives the lost node's QOS node quota back as SLURM's resize
    does (`job_pre_resize_acctg` / `job_post_resize_acctg`: the old
    allocation leaves the limits, the smaller one is charged) and takes
    its power out of `power_usage` at once; `total_energy` counts each
    job's nodes over its `node_timeline` up to its real end. `runtime` is
    kept (post-processing reads it as the trace runtime). On the 3c0a7b3
    baselines the leak held no job (Kestrel's only node limit is
    `node=10000` per user), so the results are identical and only the
    power log changes (15.56 / 12.68 kW too high at the end before).
    Fair-share usage at a shrink is left (SLURM charges it at the resize;
    the sim loses at most 5 node-minutes per shrink; for #44). New: L8 (a
    job held for good keeps `run_sim` looping forever, since a queued job
    keeps the run going; for #29).
  - #31's note (`dev/202612311119-fair-tree-ties.md`): R4 and F4 fixed
    together. `_tree_traversal` follows SLURM's `_calc_tree_fs`: exact
    ties with the previous sibling only, `account_tied` carried into a
    tied account's first child, users before accounts, no account merge
    (`_count_tied_accounts` always returns 0 in 24.05, so the audit's "SLURM
    merges tied accounts" is corrected). R4 alone would have moved the
    factors further from SLURM's: it fixes no-usage ties but ties them
    across untied accounts (F4). Delta on the 3c0a7b3 baselines: 85% / 83%
    of starts move, median 3 min 45 s / 1 min 8 s; mean wait
    5.202 → 5.193 / 4.646 → 4.639 h. Found: F5's cap is on the other side
    in SLURM (the job-end update charges to the real end; the sim's
    finish-time cap at `endlimit` is what differs). F5 next, in its own PR.
  - #31's F5 note (`dev/202612311300-fairshare-finish-usage.md`): the
    finish update now charges to the job's real end, as SLURM's
    `priority_p_job_end` does (`end_time` is set to the real end on both
    end paths, `job_mgr.c:6063` and `:9301`). 1,588 / 1,598 jobs run past
    their limit (≤ 46 s), dropping 0.008% of root usage. Delta on the
    6e675c5 baselines: 14,272 starts move without the plug-in (all on day
    3, median 12 s; mean wait 5.193 → 5.181 h); the power output is
    identical (ranks swap in 21 passes, but those users had one pending job
    between them, which didn't move). #31 closed; next in tier 2 is #32.
  - #32's note (`dev/202612311419-job-size-factor.md`): R5 fixed with
    SLURM's job size factor over every node and effective CPU in
    slurm.conf (2,452 nodes, 257,936 CPUs), with `PriorityFavorSmall` and
    `SMALL_RELATIVE_TO_TIME` modelled. A job's CPUs are whole nodes', as
    SLURM's submit-time test sets them for exclusive partitions. 1 node
    is now worth 89.9k points (about an hour of age), against 374 before.
    Delta on the fa41bfe baselines: 35,335 / 26,460 starts move (median
    14 min / 1 min 15 s); mean wait 5.181 → 5.131 / 4.639 → 4.631 h;
    without the plug-in the median rises 0.551 → 0.875 h, and a third of
    the main pass's starts move to backfill (cause not pinned). #32
    closed; next in tier 2 is #34.
  - #34's first note (`dev/202612311619-backfill-now.md`): B1 fixed.
    Backfill's "now" is the time since the cycle began (lock holds are
    `bf_yield_interval + bf_yield_sleep` apart; it used to grow by
    `bf_yield_interval` only), and a block fits from the later of its
    start and now, as in SLURM. New finding, fixed there: jobs started in
    one hold could share a node once "now" is real (they start when the
    hold ends; SLURM starts each as it goes); the harness caught it.
    Delta on the a0b8e53 baselines: 31,981 / 25,090 starts move (median
    11 min 12 s / 18 s); mean wait 5.131 → 5.135 / 4.631 → 4.630 h;
    without the plug-in the median falls 0.875 → 0.686 h and the p95
    rises 34.5 → 36.1 h.
  - #34's second note (`dev/202701010958-backfill-rack-trim.md`): B5
    fixed. In rack mode, dropping a block that ends too early no longer
    removes a node still held by a later selected block (a plan had split
    its free time); the racks are rebuilt from the remaining blocks, as
    SLURM tests one set of nodes free through the job's window. Rack mode
    covers about 91% / 94% of backfill tests on the 634b6e6 baselines, but
    the undercount never arose there: both runs IDENTICAL, baselines
    unchanged.
  - #34's third note (`dev/202701011048-backfill-busy-nodes.md`): B6
    fixed. When a start-now job finds a chosen node busy (taken by the main
    scheduler during a yield, or past its limit within OverTimeLimit +
    KillWait), the busy nodes move in the map to their real free time and
    the job is tested again, as SLURM's will-run test sees current usage.
    Before, the job was left unstarted and unplanned (309 / 715 times on
    the 634b6e6 baselines; in 292 / 308 another rack had a free node).
    Delta: 23,422 / 27,172 starts move (median 52 s / 25 s); mean wait
    5.135 → 5.123 / 4.630 → 4.630 h; `resub_*` 5 → 53 / 49 → 60. New finding
    B10 (plans read only the snapshot), for a decision. Next in #34: B3.
  - #34's fourth note (`dev/202701011327-backfill-continue.md`): B3
    fixed. With `bf_continue`, a node going down or coming up no longer
    ends the backfill cycle; a node that went down is left out of later
    tests (SLURM masks with `up_node_bitmap`). Node changes cut 240 / 131
    cycles on the ed30138 baselines, almost all on day 3. A reservation
    starting is only a node state change in SLURM (left for #40/#41).
    Delta: 36,361 / 35,024 starts move; mean wait 5.123 → 5.335 / 4.630 →
    4.730 h, all on day 3: longer cycles run on the stale map (B10), which
    a probe measured. Agreed: B10 next, then B8. Next in #34: B10.
  - #34's fifth note (`dev/202701011653-backfill-current-usage.md`): B10
    fixed. `Partitions` records nodes whose free interval changed, and at
    each lock hold backfill brings them up to date in its map: a node
    whose job ended early is free from now, a node a job took loses its
    free time before that job's end. Each test then sees current usage, as
    SLURM's will-run does. The map hid 13% / 31% / 52% (no plug-in) and
    11% / 24% / 43% (power) of idle node-hours during cycles on days 1–3 of
    the b2403eb baselines. Delta: 37,048 / 36,873 starts move; mean wait
    5.335 → 4.997 / 4.730 → 4.635 h; runtime +10% / +21%, nearly all from
    backfill work the stale map skipped (the sync is 1.7 s). Next in #34:
    B8.
  - #34's sixth note (`dev/202701011917-backfill-sorted-map.md`): B8
    done, byte-identical. Each job test sorted its reservation's whole map
    (about 900 blocks) to walk it from the start; SLURM keeps node_space in
    time order. The map now stays in order (`BackfillBlocks`: sorted once at
    the cycle start, each added or removed block put in place), and a
    planned job's chosen nodes are a set once. `_get_backfill_jobs`
    92.7 → 25.9 s / 92.6 → 19.1 s; wall time 255.7 → 187.0 s (−27%) / 249.6 → 174.9 s (−30%). Measured and left: node sets per
    partition, grouping `_prep_bf_map` by job (slower). #34 is closed; next
    in the tier-2 order is #29 (R8).
  - #29's first note (`dev/202701021011-stop-at-sim-end.md`): the run
    stops at `sim_end` (no job starts after it), and every job read has a
    row: running jobs with their scheduled end, unstarted ones with no
    start. Jobs waiting on a dependency, a reservation or a QOS submit hold
    keep the run going to `sim_end`, which fixes L6; the stop bounds L8.
    Plotting counted a job with no start wrongly (wait over time) or not at
    all (queue); fixed. Nothing before `sim_end` changes: window summary
    identical, logs exact prefixes, harness only R2. R8 measured first with
    an observe-only reader probe: the input drops 2,477 of 8,606 jobs
    queued at sim start (all 1-node standby jobs of 2 users) and 141 of
    31,987 window submissions, as the audit found; every job submitted by
    `sim_end` ended before the dump, so the trace is complete. New: DR16
    (QOS limits are the dump's, not the window's: 864 of those queued jobs
    carry the trace reason `QOSMaxNodePerUserLimit`, but the dump's limit
    for their partition QOS, `node=10000` per user, can't bind on 2,106
    nodes; same family as Q17, for #52). DR13 and DR15 stay inert after R8:
    every split and `RESIZING` record ended before 2024-09-01. Next: R8's
    input change.
- The research decisions phase 4 surfaced are folded into the phase 5
  decision list:
  - expired-reservation hold path → 10;
  - early cancellation → 9;
  - DRAIN → 11;
  - interactive `defer` → deferred, no issue.
- SLURM source for phase 4: a shallow clone of SchedMD `slurm-24-05-3-1` in
  the session scratchpad (`slurmsrc/slurm-24.05.3`). Re-clone the same tag to
  recheck any citation.
- R8 and R9 are likely the largest output changes found so far and haven't
  been measured; per the decision above, measure them in the fix phase.
- Maintainer decisions so far: R1 → Option A (dump reservation
  flags/users/accounts); MS1 → make the same-rack wait configurable, with
  per-job `--switches` parsing as a separate issue; R8/R9 → measure in the
  fix phase, not before triage (2026-12-10).
- Scratch probes used in 3a–4 (session scratchpad, not committed):
  backfill probe (B1 stats), queue/QOS end-of-run probe, fairshare tie
  probe, `job_queue` repro script, an R1-fixed scratch copy of `scheduler/`,
  a `max_switch_wait: 0` config variant, the priority tie-order count (P1),
  the raw-dump probe (`dr_probe.py`: window accounting, cancelled, init
  state, events, merge), the HPE-mode repro (C4), the `get_config` reuse
  repro (CF1), a `default_queue_depth: 10750` config variant (R7), a serve-mode
  test client (C1/SV1), and a post-processing run on the baseline pickle
  (PP1–PP3, PL1). Phase 4 added the job/event mismatch probe
  (`event_mismatch.py`) and the node-assignment trace (`node_trace2.py`,
  4.7). Their methods and results are
  recorded above; recreate them from these descriptions if needed.
- The audit tools are in `scripts/` and ship in the audit PR together with
  this note (decided 2026-12-10, instead of a separate PR, so they don't live
  only in a session scratchpad). Usage and caveats are in their docstrings.
