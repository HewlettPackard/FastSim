# FastSim

FastSim is a lightweight SLURM scheduling simulator that replays a historical workload trace (from sacct / sacctmgr) against a simplified model of SLURM’s scheduling behavior. It was originally developed by Alexander Wilkinson in the HPE HPC/AI EMEA Research Lab to enable fast, repeatable comparisons of scheduling strategies, including experiments with energy-aware / power-aware prioritization.

FastSim is intentionally not a full SLURM emulator. It targets the subset of SLURM behavior that most strongly affects job start times and aggregate throughput, while remaining quick to iterate on for scheduling research.

---

## Overview

![image](docs/slurm_sim_diagram.png)

At a high level FastSim:

1. Loads SLURM accounting and configuration dumps (jobs, QOS, associations, reservations, node events, slurm.conf).
2. Builds a simulation state (nodes, partitions, fairshare tree, job queues).
3. Advances time event-to-event (job submit/end, reservation changes, node events).
4. Runs a simplified SLURM-like scheduling loop:
   - reservation scheduling
   - main scheduling
   - backfilling (approximate, time-sliced)

---

## References / Citation

If you use FastSim in academic work, please cite:

- Wilkinson, Alex & Jones, Jessica & Richardson, Harvey & Dykes, T. & Haus, Utz-Uwe. (2023).
  A Fast Simulator to Enable HPC Scheduling Strategy Comparisons.
  DOI: 10.1007/978-3-031-40843-4_24

---

## Key Features

FastSim models (approximately):

- Multi-factor priority ordering (age / fairshare / job size / partition / QOS)
- Fairshare via an association tree with decay, ranked by SLURM's Fair Tree
  rules (users with equal LevelFS tie, including users with no usage)
- QOS & association limits (e.g., MaxJobs / MaxSubmit… in a simplified form)
- Advanced reservations (from both current and historical reservation dumps)
- Backfilling (time-sliced approximation intended to match “throughput” behavior)
- Node state events (drain/down/up handling with pragmatic approximations)
- Optional site-factor priority plug-ins, including a power-aware one (reads its own predicted power + runtime inputs)

---

## Limitations (Notable)

Some notable behaviors are not implemented (or only partially approximated):

- Non-node resources (CPU/memory/GRES), and fine-grained TRES accounting
- Partition-level resource limits beyond basic filtering
- Full topology-aware placement
- Job preemption
- Heterogeneous jobs (each component is simulated as a separate job)
- OR (`?`) dependencies on a job array (the run stops with `NotImplementedError`)
- `afterok`/`afternotok` dependencies are treated as `afterany`, and `+time` offsets are ignored
- Jobs are chosen by what really happened: a job that started after `sim_end` is never simulated, even if it was queued at `sim_start` or submitted in the window, so the simulated queue is shorter than the real one (R8, #29)
- Jobs cancelled while pending are dropped from the trace, so they never queue, compete for priority or count against submit limits (DR1, #39)
- A node that drains is treated as down: its running jobs are moved to other nodes or shrunk instead of finishing (FD1, #42)
- Built-in priority factors are recomputed when a queue is sorted, not once per `PriorityCalcPeriod` as in SLURM (site factors do follow `PriorityCalcPeriod`; #55)
- Many SLURM flags/edge-case reservation behaviors

FastSim aims to be “right enough” for aggregate scheduling research on a given system/workload once calibrated, not a drop-in replacement for SLURM.

---

## Repository Layout

- scheduler/
  - `main.py` — CLI entry point (offline mode + strict-lockstep server mode)
  - `controller.py` — core simulation loop and scheduling/backfilling
  - `config.py` — YAML + slurm.conf config loader and defaults
  - `data_reader.py` — loads and cleans SLURM dumps
  - `partition.py` — node + partition models; free-block tracking
  - `job_queue.py` — job objects, queues, holds/limits, dependencies
  - `fairshare.py` — fairshare tree + decay
  - `priority_sorters.py` — priority calculation and job ordering
  - `site_factor.py` — loads a site-factor plug-in (`PrioritySiteFactorPlugin`)
  - `post_process.py` — post-processing: per-job, per-segment and comparison dataframes, and the end-of-run summary
  - `plotting.py` — plotting helpers (optional)
  - `interactive_shell.py` — Ctrl-C pause shell (inspect simulation state)
  - `aux_funcs.py` — parsing utilities (nodelists, submit lines, etc.)
- `plugins/` — site-factor plug-ins (`power_site_factor.py`: power-aware priority)
- `configs/` — example YAML configs
- `scripts/` — scripts to dump SLURM data and anonymise it (`slurm_dump.sh`, `slurm_dump_anon.sh`, `anonymise_dump.py`)
- `tests/` — pytest suite (synthetic inputs; `python -m pytest`)
- `docs/` — paper PDF + diagram
- `LICENSE`, `DCO`

---

## Installation

FastSim is Python-based and needs Python 3.12 or newer. `requirements.txt` requires pandas 3.x and numpy 2.5.x, the versions results are verified on, because results can differ between pandas versions; numpy 2.5 itself needs Python 3.12, so pip refuses an older Python.

### 1) Create and activate a virtual environment (recommended)

    python -m venv .venv
    source .venv/bin/activate

### 2) Install dependencies

    pip install -r requirements.txt

---

## Input Data

FastSim can run from two levels of input:

1. **Job trace + slurm.conf only (minimal mode)** — no privileged SLURM access
   required. Suitable when job history comes from a database rather than a live
   cluster.
2. **Full SLURM dumps** — collected from a live cluster with the provided
   scripts; enables real associations, QOS limits, node events, and
   reservations.

Any optional dump can be added independently on top of minimal mode; each is
used when provided and synthesized (or treated as empty) when not:

| Missing input | Behavior |
|---|---|
| `assocs_dump` | Fairshare tree synthesized from the trace: every account and user gets **identical shares** (allocation awards are generally not visible without privileged access). No association limits. |
| `qos_dump` | QOS synthesized for all names referenced by the trace and slurm.conf, with equal priority and no limits. |
| `node_events_dump` | No node down/drain events simulated. |
| `resv_dump_current` / `resv_dump_historic` | Each independently optional. Absent reservations are ignored; jobs that requested them run as normal jobs (marked `ignore_in_eval`). |
| `dump_time` | Node events still open when the dumps were taken (`TimeEnd` `Unknown`) end at the trace's latest job end instead of the dump time. |

A minimal example is `configs/trace_only_conf.yaml`.

### Job trace format (minimal mode)

A pipe-delimited CSV. Required columns:

    JobID|Submit|Start|End|State|Partition|User|Account|ReqNodes|AllocNodes|Timelimit

Optional columns used when present: `QOS` (default `normal`),
`ConsumedEnergyRaw` (default: zero-power fallback), `JobName`, `Reason`,
`SubmitLine` (dependencies/reservations/etc. are parsed from it).

## Collecting Input Data (SLURM Dumps)

FastSim expects a directory of SLURM accounting/configuration dumps. These scripts are provided:

- `scripts/slurm_dump.sh` — the full dump (needs access to all users' accounting data)
- `scripts/slurm_dump_anon.sh` — the same dump, anonymised for sharing (see below)
- `scripts/anonymise_dump.py` — anonymises a dump directory you already have
- `scripts/slurm_dump_user.sh` — **normal-user privileges only**: collects QOS,
  node events, reservations, slurm.conf, and reconstructs associations with
  real shares from `sshare -aP` (the full fairshare tree is usually visible
  even when `sacctmgr show association` is restricted). Does not collect the
  job trace — supply that from a job-history database. Run
  `scripts/check_dump_access.sh` first to see what your account can access.

### Output files expected

The simulator expects paths to these files (see config section):

- `sacct_jobs.csv`
- `sacctmgr_assocs.csv`
- `sacctmgr_qos.csv`
- `sacctmgr_events.csv`
- `sinfo_resv.csv`
- `sreport_resv.csv`
- `slurm.conf`
- `dump_time.txt` (when the dump was taken; config key `dump_time`)

Note: the scripts use SLURM’s `-p` “pipe output” formats and some sed/awk cleanup. If you generate these files differently, keep the same delimiter style and columns.

The association dump of `slurm_dump.sh` includes deleted associations
(`withDeleted`), because jobs in the window may belong to one deleted since;
its `Flags` column marks them `Deleted`. FastSim doesn't read `Flags` yet, so
deleted associations are still counted in the fairshare tree (#43).

### Example usage

Run on a login node with appropriate permissions:

    bash scripts/slurm_dump.sh --start 2024-09-01 --end 2024-10-01

This writes `slurm_dump/` and `slurm_dump.tar.gz`. `--start` and `--end`
(default: the last 90 days) set the window for the job trace, node events and
historic reservations. The `slurm.conf` copied is the one SLURM's commands
use: `$SLURM_CONF`, else the `SLURM_CONF` that `scontrol show config`
reports, else `/etc/slurm/slurm.conf`; `--slurm-conf` overrides it. Run any
script with `--help` for its options.

### Sharing a dump (anonymisation)

The dumps hold real user, account and reservation names. To share one, use

    bash scripts/slurm_dump_anon.sh --start 2024-09-01 --end 2024-10-01 --impromptu "*repair*"

which dumps into a private temporary directory, anonymises the result into
`slurm_dump/` and deletes the raw dump. To anonymise a dump you already have:

    python scripts/anonymise_dump.py slurm_dump/ shared_dump/ --impromptu "*repair*"

Both need FastSim's Python environment (`requirements.txt`). What changes:

- users, accounts, reservations, job names and node-event reasons become
  numbered stand-ins (`user0001`, `acct0001`, `resv0001`, `job0001`,
  `reason0001`), the same in every file and in the same sort order as the
  real names, so the simulator schedules the anonymised dump as it does the
  original; `root` stays `root`;
- a reservation matching an `--impromptu` pattern is named
  `resvNNNN_impromptu`, so a config for the shared dump can set
  `impromptu_reservation_names: ["*_impromptu"]`;
- `SubmitLine` keeps only the options FastSim reads (`--dependency`,
  `--reservation`, `--begin`, `--nodelist`, `--exclude`); scripts, paths and
  other options are dropped;
- `slurm.conf` keeps only the lines and options FastSim reads (nodes,
  node sets, partitions, priority and scheduler parameters); hosts, paths,
  credentials and comments are dropped;
- the user ID in a job state `CANCELLED by <uid>`, and the cluster name in
  the events and reservations, are replaced.

Node, partition and QOS names, job IDs, times, limits and shares are kept.
Files it doesn't recognise are left out (name a supplementary reservations
file with `--supplementary-resv`), and a column it doesn't know is an error.

---

## Configuration (YAML)

FastSim is configured via a YAML file (see `configs/`). The YAML file:

1. Points to the dump filepaths.
2. Specifies simulation start/end times.
3. Optionally overrides scheduler parameters and simulator knobs.

FastSim also reads slurm.conf and uses it as a source of defaults for known parameters. YAML can override those values.

### Required YAML fields

These keys must be present:

- `job_dump`
- `slurm_conf`
- `considered_partitions`
- `sim_start`, `sim_end`

Optional input dumps (see Input Data above): `assocs_dump`, `qos_dump`,
`node_events_dump`, `resv_dump_current`, `resv_dump_historic`, `dump_time`.

`supplementary_resv` (optional) names a `|`-separated file with columns
`job_id`, `reservation` and optionally `array_pos`, giving the reservation of
jobs whose submit line doesn't name one. Under pandas 3 it currently has no
effect (R6b, #49).

Examples: `configs/trace_only_conf.yaml` (minimal), `configs/default_conf.yaml`
(full dumps).

### Common simulation keys

Most commonly edited keys include:

- `considered_partitions` — list of partitions to simulate (jobs in other partitions are ignored)
- `initialize` — whether to build an initial running state at sim_start
- `sim_start`, `sim_end` — ISO8601 timestamps, e.g. 2025-01-01T00:00:00. The run stops at `sim_end`: no job starts after it (#29)
- `save_interval_steps` — checkpoint interval in steps
- `bd_threshold` — minimum runtime (minutes) in the bounded slowdown of the end-of-run summary

### Scheduler / backfill knobs

Examples (all are documented inline in `configs/default_conf.yaml`):

- `default_queue_depth`
- `sched_interval`
- `sched_min_interval`
- `bf_resolution`
- `bf_max_job_test`
- `bf_window`
- `bf_interval`
- `bf_max_time`
- `bf_yield_interval`
- `bf_yield_sleep`
- `max_switch_wait`
- `max_switch_nodes`
- `approx_bf_try_per_sec` — throughput calibration for backfill’s time-sliced approximation
- `approx_excess_assocs` — has no effect (kept for #43, which decides which associations the fairshare tree holds)

### Priority and other slurm.conf parameters

Read from slurm.conf when set there; YAML overrides them, and SLURM's defaults
apply otherwise:

- `PriorityWeightAge`, `PriorityWeightFairshare`, `PriorityWeightJobSize`,
  `PriorityWeightPartition`, `PriorityWeightQOS` — multifactor priority weights
- `PriorityCalcPeriod`, `PriorityDecayHalfLife`, `PriorityMaxAge`
- `OverTimeLimit`, `KillWait` — added to each job's time limit in backfill plans
- `defer`, `bf_continue` (SchedulerParameters) and `JobRequeue` — read, but
  with no effect: the simulator always behaves as if `defer` and `bf_continue`
  are set, and never requeues a job

### Reservations and system behavior

- `impromptu_reservation_names` — reservation names treated as reactive holds (do not cause advance draining). Each entry is a name or a shell-style pattern, e.g. `"*repair*"` for every reservation with "repair" in its name.

Node names (slurm.conf `NodeName=`/`Nodes=`, reservation node lists) are
read as standard SLURM hostlists, e.g. `n[01-64]` or
`x[1-2]c0s[0-7]b0n[0-1]`, so no per-system setting is needed. The
`system`, `nodes_down_in_blades` and `hpe_restrictlong_sliding_reservations`
options were removed in #21 and are rejected if set; give a site's
maintenance reservations and node events in the dumps instead.

### Site-factor plug-ins and power-aware priority (optional)

FastSim mirrors SLURM's `PrioritySiteFactorPlugin`: a plug-in adds a
site-defined value, the job's site factor, to its multifactor priority
**without a weight** (its own parameters set the scale). As in SLURM, the
plug-in is called at submit and once per `PriorityCalcPeriod`.

- `PrioritySiteFactorPlugin` — a Python file, relative to the repo root or absolute
- `PrioritySiteFactorParameters` — a mapping passed to the plug-in

A plug-in file defines `create(parameters, config)`, which checks the
parameters and returns an object with `set(job, now)` (the job's site
factor at submit) and `update(now, pending_jobs, ended_jobs)` (may assign
`job.site_factor` for pending jobs). See `scheduler/site_factor.py`. When a
plug-in is loaded, the results gain a `site_factor` column.

As in SLURM, where `slurmctld` only stores the parameter string, any outside
data a plug-in needs is its own to read, from paths in its parameters. It
looks a job up by `job.trace_jid`, the trace job ID; a job split off when a
node goes down (`resub_*`) keeps its original job's, as a requeued SLURM job
keeps its ID.

`plugins/power_site_factor.py` is the power-aware factor. By the time of
day, it favours jobs with high or low predicted power per node, up to
`max_points` priority points. A job without a prediction uses the mean
measured power of the jobs that ended in the last day (or `Pdefault`), and
its time limit for runtime. Its predictions are two of its parameters
(relative paths are read from the repo root):

- `predicted_power` — path to a pickle with columns `job_array_id` (the trace JobID, e.g. `1234567` or `1234567_3`) and `predicted_power` (W per node)
- `predicted_runtime` — the same with `predicted_runtime` (s)

See the plug-in's docstring for its other parameters and
`configs/kestrel_conf.yaml` for an example. The old options (`power_weight`,
`power_alpha`/`beta`/`gamma`, `power_time_boost_*`, `Pmin`/`Pmax`, `re_fp`,
`power_model`) are rejected, and slurm.conf's `PriorityWeightPower` (not a
SLURM option) is not read. So are the top-level `predicted_power` and
`predicted_runtime` keys (#60): the simulator itself no longer reads
predictions, and its results and power log no longer carry them. For
predicted power over time, see post-processing's `--predicted-power`.

---

## Running FastSim (Offline Mode)

The main CLI entry point is:

    python scheduler/main.py <config.yaml> --output <results.pkl>

Example:

    python scheduler/main.py configs/default_conf.yaml --output results.pkl

Optional:

- `--max_steps N` — stop after N simulation steps (0 means run to `sim_end`); the jobs left then are not written

Tip: Always provide `--output`. In offline mode FastSim saves the final job history to that pickle path.

At the end of a run FastSim prints a summary for each cohort: jobs submitted in the window, jobs queued at `sim_start` and jobs running at `sim_start`. For the trace and the simulator it gives the number of jobs, how many had not started by `sim_end`, the mean and median wait counted up to `sim_end`, and the mean bounded slowdown of the jobs that started by `sim_end` (`bd_threshold`). `ignore_in_eval` jobs are left out. It is the same summary post-processing saves (see below).

---

## Pausing / Interactive inspection

FastSim includes an interactive “pause-time” object browser that lets you inspect the live simulator state while it’s running.

### How to pause and resume
- Press `Ctrl-C` once during an offline run to pause and drop into the inspector. (In serve mode, `Ctrl-C` stops the server instead; see below. A `Controller` used as a library installs no handler.)
- Type `resume` (or `exit`, `quit`, `q`) to leave the inspector and continue the simulation.
- Press `Ctrl-C` again (or interrupt the process normally) if you want to abort the run entirely.

You’re browsing live Python objects from the simulator, so what you see reflects the exact state at the paused timestep.

---

### What you can inspect (top-level roots)

When the shell starts, it exposes a small set of “roots” at `/`:

- `ctl` — the controller instance (overall simulation state)
- `queue` — `ctl.queue` (queued jobs, holds, reservation queues, etc.)
- `parts` — `ctl.partitions` (nodes, partitions, free-blocks, reservation mapping)

From there, you can navigate into dictionaries, lists/tuples/sets, and object attributes uniformly.

How traversal works:
- For `dict`: children are keys
- For `list`/`tuple`/`set`: children are indices (`"0"`, `"1"`, …)
- For objects: children are non-private attributes (skips `_private` and callables/methods)

---

### Command reference

Navigation and display:
- `ls`  
  List children of the current object, with an index, name, and a short type/size description.
- `cd NAME` or `cd #`  
  Descend into a child by name or by the numeric index shown in `ls`.
- `cd ..` / `up`  
  Go up one level.
- `cd /`  
  Return to root.
- `pwd`  
  Print the current path.
- `cat` / `cat NAME` / `cat #`  
  Pretty-print the current object, or a selected child.

Simulation helpers (domain-specific):
- `stats`  
  One-line status: `Time=... Running=... Queued=...`
- `wait_history [-n COUNT] [partition]`  
  Show recent wait-reason entries for the first `COUNT` queued jobs (optionally filter by partition name). This is useful for answering “why isn’t this job starting?”
- `last_skip [partition]`  
  Print the most recent skip reason for each queued job (optionally filtered to a partition).

Exit:
- `resume` / `exit` / `quit` / `q`  
  Leave the shell and resume the simulation.

Convenience:
- `cd` has tab-completion for child names.

---

### Practical inspection “recipes”

These examples assume you’re at the root (`/`).

1) Check overall progress and queue depth
- Run: `stats`
- Then: `cd queue` → `ls` to find where the main pending queue lives (commonly `queue.queue`)

2) Inspect the first few queued jobs
- `cd queue`
- `cd queue` (the attribute that holds the list of pending jobs)
- `ls`
- `cd 0` (or any index)
- `cat` to view the job object (or `cat jid`, `cat req_nodes`, etc. depending on fields)

3) Why aren’t jobs starting?
- `wait_history -n 20`  
  Shows the last few “wait reason” entries per job (typically updated when a job is evaluated and skipped).
- `last_skip`  
  Quick glance: last skip reason per job.

4) Look at node / partition availability
- `cd parts`
- Use `ls` to find structures like partitions/nodes/free-blocks (often something like `parts.partitions`, `parts.nodes`, `parts.free_blocks`)
- `cat free_blocks` can be huge; prefer drilling down:
  - `cd free_blocks` → `ls` → `cd <reservation_name>` → `ls` → `cd <interval>` → `ls`

5) Inspect currently running jobs
- `cd ctl`
- Look for a container like `running_jobs` (often a `dict` keyed by job ID):
  - `cd running_jobs` → `ls` → `cd <jobid>` → `cat`

---

### Notes and safety

- The inspector is designed for read-only exploration, but you are interacting with live objects. Avoid mutating data structures from the shell unless you know exactly what you’re doing (FastSim doesn’t guard state against manual edits).
- `cat` can print very large objects. Prefer `ls` → `cd` into something smaller before printing.
- Sets are shown as indexed children in `ls`, but their order is not guaranteed.

---

## Running FastSim (Strict Lockstep Server Mode)

FastSim can act as a slice server for Digital Twin integration. In this mode it:

- runs the simulator in a background thread
- publishes per-second slices of running job IDs
- enforces strict lockstep backpressure: the simulator will stall if the client does not ACK progress

Run:

    python scheduler/main.py <config.yaml> --serve --endpoint ipc:///tmp/fastsim.sock --buffer_seconds 900

- `--endpoint` can be `ipc:///...` or `tcp://0.0.0.0:5555`
- `--buffer_seconds` controls how far ahead the simulator can run without client ACKs
- `--output results.pkl` is optional in serve mode. With it, the run writes logs next to it (as offline mode does), checkpoints, and saves the job history when the simulation ends or is stopped. Without it, nothing is written.
- When the client sends `END`, or on `Ctrl-C`, the simulation stops at its next step, saves (with `--output`), and the server exits.
- If the simulation fails, the error is printed on the server, returned to the client (below), and the server exits with status 1 after `END`. Nothing is saved.

### ZMQ protocol (REQ/REP)

Requests are JSON objects:

- `{"op":"INIT"}` → `{"init_time":"<ISO8601>"}`
- `{"op":"HEALTH"}` → `{"latest_t": int, "last_acked_t": int, "closed": bool, "error": str | null}`
- `{"op":"GET", "t": <int>}` → `{"t": <int>, "running_ids": ["<jobid_str>", ...]}`
  After replying, the server ACKs t internally (strict lockstep).
  `t` must be below `last_acked_t + buffer_seconds`, since the simulator waits for an ACK before running further.
  Once the simulation has ended, a `t` past the last slice gets `{"error": "simulation finished; ..."}`, or `{"error": "simulation failed after t=...: <exception>"}` if it failed.
- `{"op":"END"}` → `{"ok": true}`

---

## Output Format

In offline mode, FastSim writes a pickle (Pandas DataFrame) containing the simulated job history. The run stops at `sim_end` (#29), and every job the simulator read has a row:

- jobs that finished, in the order they ended;
- then jobs still running at `sim_end`, with `state` `RUNNING` and their scheduled `end` (start + runtime);
- then jobs that never started, with no `start` or `end`, their `state` (e.g. `PRIORITY`, `DEPENDENCY`, `QOS_SUBMIT`, `REJECTED`) and `last_skip` (the scheduler's last reason). The run log ends with a warning that counts them by where they waited.

Jobs cancelled while pending before the stop are not written (#39). The columns are derived from the internal Job object and typically include fields like:

- `jid`, `trace_jid` (the trace job whose work it carries: `jid` itself, or the original job's for a `resub_*` job), `user`, `account`, `name`
- `submit`, `start`, `end`, `runtime`, `reqtime` (for a job running at `sim_start`, `runtime` and `reqtime` are what was left at `sim_start`)
- `resubmit` (for jobs held at a QOS submit limit)
- `nodes`, `assigned_nodes`, `node_changes`
- `partition`, `qos`, `partition_qos`
- `reason`, `state`, `cancel`, `cancelled_t`
- `wait_history` (timestamps + reasons)
- `node_timeline` (for jobs affected by down-node behavior)
- `node_power`, `true_node_power` (measured power per node, W); `site_factor` when a site-factor plug-in is loaded
- `ignore_in_eval` (`True` for jobs marked as not suitable for evaluation, otherwise `False`)

Every value is a plain Python, NumPy, pandas or datetime value (or a list/tuple/dict of them), so a results pickle loads with pandas alone — no need for `scheduler/` on the path:

```python
import pandas as pd
jobs = pd.read_pickle("results.pkl")
```

Representations of fields that are objects inside the simulator:

| Column | Written as |
|---|---|
| `state` | `JobState` member name, e.g. `"COMPLETED"`, `"CANCELLED"` |
| `dependency` | the dependency string as submitted, e.g. `"afterok:811795"`; `None` if the job had no recognized dependency |
| `assigned_nodes` | sorted list of node IDs |
| `partition`, `qos`, `partition_qos` | names |
| `wait_history`, `node_timeline` | lists of `(timestamp string, value)` tuples |
| `node_changes` | list of `(timestamp string, removed node ID, added node ID or None)` tuples, one per change to a running job's nodes; empty for most jobs |

`submit` is the job's submit time in the trace. SLURM rejects a submit over a QOS or association submit limit; the simulator instead holds the job and resubmits it as soon as the limit allows, at `resubmit` (missing, i.e. `None` or `NaT`, if the job was never held). Waits measured from `submit` include that hold.

When a node goes down under a running job, the simulator swaps in a free node (`(time, down node, replacement)` in `node_changes`) or, with none free, shrinks the job (`(time, down node, None)`; `node_timeline` records the new count) or ends a one-node job and resubmits the rest of its work as `resub_<jid>`. SLURM would kill or requeue the job, so these are simulator-only records. A shrink gives back the lost node's QOS node quota and power at once, as SLURM does when it removes a failed node from a `--no-kill` job; a shrunk or ended job keeps its trace `runtime`, and `end - start` is how long it ran. A job's nodes at any time are its final `assigned_nodes` with its later changes undone; `scripts/check_placement.py` uses this to check that no node is held by two jobs at once.

Text columns are stored as Python objects, with `None` for a missing value, whichever pandas version wrote the file. Association objects are not serialized. Results written before this format (issue #8) embedded simulator objects and still need `scheduler/` importable to load.

---

## Post-processing & Plotting (Optional)

`scheduler/post_process.py` builds the dataframes the figures use from a results pickle, and `scheduler/plotting.py` draws the figures. From the repo root:

    python scheduler/post_process.py --sim-start 2024-09-01T00:00:00 --sim-end 2024-09-15T00:00:00 --results-fp results.pkl
    python scheduler/plotting.py --results-dir processed_results/results_<timestamp> --sim-start 2024-09-01T00:00:00 --sim-end 2024-09-15T00:00:00

`post_process.py` writes these to a new `<results stem>_<timestamp>/` in the repo's `processed_results/`:

| File | One row per | Holds |
|---|---|---|
| `true_jobs_df.pkl` | trace job | its trace submit, start and end |
| `sim_jobs_df.pkl` | trace job | its simulated times: start is its first start, end its last piece's end (with its `resub_*` pieces), `nodes` the count it started with, `pieces` how many parts it ran in |
| `sim_segments_df.pkl` | stretch of a simulated job or `resub_*` piece during which its nodes did not change | `start`, `end`, `nodes`, `assigned_nodes` (built from `node_changes`), `piece` (`job` or `resub`), `segment` (the trace job's stretches in order) |
| `compare_df.pkl` | trace job | the trace and simulated times side by side |
| `summary.csv` | cohort and source (trace or sim) | the end-of-run summary |
| `sim_predicted_power.csv` (with `--predicted-power`) | time the sim's predicted power changes | `predicted_power_usage` (MW): the running segments' predicted power per node × nodes |
| `jobs_df_processed.pkl` | results row | the results with `root_jid` (the trace job the row belongs to: the results' `trace_jid`), `cohort`, and the initial-state jobs' real times |

Every dataframe has a `cohort` column:

- `window`: submitted in the window.
- `queued_at_start`: queued at `sim_start`. Their real submit is restored, so `wait_time` includes the wait before the window, which the trace and the simulator share.
- `running_at_start`: running at `sim_start`. The simulator starts them at `sim_start` − 1 s with what was left of their runtime and time limit, so in the results `runtime` and `reqtime` are the remaining time. Post-processing restores their real submit, start, `runtime` and `reqtime`. They have no wait in the window, so they are left out of the wait figures and waits.

`window_wait_time` (seconds) is the wait inside the window, worked out the same way for the trace and the simulator: `min(start, sim_end) - max(submit, sim_start)`. A job with no start counts as waiting until `sim_end`, and `started_by_end` says whether a job started by `sim_end`. `wait_time` is the full wait from submit. In `compare_df` the waits are `true_*` and `sim_*`. The simulator's waits count from `submit`, the trace submit, including for a job held at a submit limit.

- The wait figures (1–7) leave out the jobs running at `sim_start`, and figures 4–7 use `window_wait_time`. The simulator's node use and power figures (8, 9, 15, 17) come from `sim_segments_df`; the queue figures use the per-job dataframes.
- Use the run's own `sim_start` and `sim_end`. The initial-state jobs are the ones with a `submit_priority`, and their submits are `sim_start` − 1 s (running) or + 5 s (queued). If those don't match `--sim-start`, post-processing stops with an error. `plotting.py` uses both as the time-axis range.
- `--bd-threshold` (minutes, default 60) should match the run's `bd_threshold`.
- `--predicted-power FILE` (the power plug-in's `predicted_power` pickle) writes the sim's predicted power over time, from `sim_segments_df`, so a shrunk job counts only the nodes it still holds. Jobs without a prediction are left out, and the count is printed. Before #60 the simulator wrote this to its power log as `predicted_power_usage`.
- `--out-root DIR` puts the output directory under `DIR` (`run(..., out_root=DIR)` from Python). `plotting.py` writes the figures to `<name of --results-dir>/` in the repo's `figures/`, and `--fig-root DIR` puts them under `DIR` instead. The defaults are the repo's own `processed_results/` and `figures/`, both ignored by git, whichever directory you run from. A relative `--out-root` or `--fig-root` is taken from the current directory, like any command-line path.

---

## Notes on Model Fidelity

### Backfilling

Backfilling is simulated in time steps tied to scheduler yield/lock intervals rather than per-job exact SLURM internals. The parameter approx_bf_try_per_sec is used to approximate how many backfill attempts could be made per second on the target system.

FastSim includes optimizations (e.g., early termination when the shortest request-time job cannot possibly fit immediately) that can significantly reduce runtime on large traces.

### Down nodes

A node goes down at the first step at or after its event's `TimeStart` and is back at the first step at or after its `TimeEnd`, as in SLURM, where the end is when the node was resumed. An event that began before `sim_start` takes the node down at the first step, before the jobs running at `sim_start` are placed, and still ends at its real `TimeEnd` (R10, #28).

Drain events are treated as down events (FD1, #42), so a draining node's running jobs don't finish where they are. Down events are handled pragmatically. If the node is idle when it goes down, it is placed in the down state as expected. When a node goes down while running a job, the simulator searches for a replacement node for that job. If no replacement node can be found, the job is shrunk by one node and a new, single-node job is added to the front of the queue with a runtime equal to the remaining runtime for that job. This maintains adherence to the actual historical node down events while minimizing impacts to the queue.

### Determinism

Where tie-breaking is needed, FastSim uses unique IDs to keep ordering deterministic across runs, which is helpful for regression testing and refactoring.

---

## Troubleshooting

- Simulation produces no/odd results
  Common causes:
  - `considered_partitions` excludes most jobs
  - `sim_start` / `sim_end` window does not overlap with job timestamps
  - dump scripts didn’t match expected columns/delimiters
  - reservation or node-event node names that don’t match the slurm.conf node names (they are ignored)

---

## Contributing

We require all commits to be signed off in compliance with the Developer Certificate of Origin (DCO) in ./DCO.

To sign off a commit, add a line like this at the end of your commit message:

    Signed-off-by: Your Name your.email@example.com

Git can do this automatically with the -s flag:

    git commit -s -m "Your commit message"

Pull requests with unsigned commits will not be merged.

---

## Contributors

The following people have contributed to this project, either via direct code contributions, or via design and/or supervisory input:

- Alexander Wilkinson
- Tim Dykes
- Jess Jones
- Harvey Richardson
- Utz-Uwe Haus
- Dmitry Duplyakin
- Kevin Menear

---

## License

MIT License — see LICENSE.
