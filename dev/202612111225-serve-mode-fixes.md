# Serve-mode fixes (#16): crash on the first status print, masked failures, Ctrl-C handler

- **Date:** 2026-12-11 12:25
- **Status:** Done; baseline byte-identical (see Verification)
- **Scope:** Findings C1, SV1 and I1 from `dev/202612101234-codebase-audit.md`,
  plus three found while fixing them: SV2 (a GET beyond the buffer hangs),
  SV3 (slices are stamped with the next step's running set) and I1b (the
  abort branch of the pause handler had no `import sys`). Also removes the
  inspector's never-working `step` command, with a design for building it
  later. Issue #16.

## Background

`--serve` runs the simulator in a background thread and serves per-second
slices of the running job IDs over ZeroMQ (REQ/REP, strict lockstep) for
Digital Twin use. The audit reproduced (3c) that a real serve run with a
test client died at sim t = 60 s, while the server told the client
"simulation finished; latest available t=60". The Kestrel baseline runs
offline mode only, so nothing in it reaches this code. All of these fixes
are tier 1: the offline schedule must stay byte-identical, and tests cover
the serve paths.

## Reproduction (master 519066e)

A script in the scratchpad ran `PublishingController` on the tiny 4-node,
2-job trace from the test suite with an in-process client:

- **C1:** the sim thread raised `AttributeError: 'NoneType' object has no
  attribute 'print_log_fp'` at the first hourly status print (t = 3572 s on
  this trace; t = 60 s on Kestrel, where the first step crosses an hour).
  The client was told "simulation finished; latest available t=3572".
- **I1:** after constructing the controller, `signal.getsignal(SIGINT)` was
  the controller's pause handler.
- **SV2:** with `capacity_seconds=10`, `get(20)` was still waiting after
  2 s, and the producer was stopped at t = 8. That is a permanent deadlock.
- **SV3:** see below; slices were 4 to 32 s early at each of the 4 changes
  of the running set.

## Changes

### C1: the controller runs without run logs

`Controller(run_logs=None)` was accepted, and the constructor already
handled it for the loggers and the power log, but `_print_stats` opened
`self.run_logs.print_log_fp` unconditionally. It now writes the log file
only when there are run logs. Without run logs it still clears the rich
console's record buffer every print, so memory doesn't grow over a long run.
The console table still prints to the terminal, as in offline mode.

The run loop also checkpointed to `results_filepath` every
`save_interval_steps` (50,000) steps. Serve mode without `--output` passes
`""`, so it would have crashed there with `FileNotFoundError` (the serve
twin of M2). Checkpoints are now skipped when there is no results path.
Offline mode always has one (#15 made `--output` required there), so the
offline loop is unchanged.

Serve mode now sets up run logs when `--output` is given, as offline mode
does (logs next to the results file). Without `--output` nothing is written.

**Judgment call (kept from #15):** `--output` stays optional in serve mode.
A Digital Twin client may want only the slices. The alternative was to
require it in both modes.

### SV1: failures are reported, END and Ctrl-C stop and save

The sim thread body moved from a closure in `main()` to
`start_simulation(controller, slices, output, max_steps)`, so tests can run
it without ZeroMQ. It:

- runs the simulation;
- on a normal end, or when stopped (below), saves the job history to
  `output` (if given), then closes the buffer. So when a client sees
  "simulation finished", the results are already on disk;
- if the simulation or the save raises, prints the traceback and closes the
  buffer with the error (`"<ExceptionType>: <message>"`). A failed
  simulation saves nothing, as in offline mode.

`SliceBuffer`:

- `close(error=None)` records the first error.
- `get(t)` past the last slice raises "simulation failed after
  t=<last>: <error>" instead of "simulation finished; ...". Slices already
  published are still served.
- HEALTH replies gain `"error": str | null`.
- `publish()` returns False once the buffer is closed.
  `PublishingController._maybe_publish` then raises `SimulationStopped`,
  which `start_simulation` catches as a stop.

**Stopping.** Before, END made the server loop return and `main()` return,
which killed the daemon sim thread mid-step, with no save. And once the
buffer was closed, `publish()` returned at once, so in the meantime the
simulator ran on with no backpressure. Now `main()` wraps `serve()` in
`try/finally`: close the buffer, then join the sim thread. The thread stops
at the end of its current step (the step completes, so the state is
consistent), saves, and exits. Ctrl-C does the same: the serve-mode handler
closes the buffer and raises `SystemExit(0)`, and the `finally` joins.
After the join, the process exits 1 if the buffer holds an error.

**Judgment call:** END and Ctrl-C save partial results, the job history up
to the stop, like an offline run cut short by `--max_steps`. The
alternatives were to save nothing, or to let the simulation run to the end
unthrottled after the client leaves (that can take hours).

The server socket is closed with a 1 s linger on exit, so the END reply is
delivered before the process exits.

### I1: the Ctrl-C pause handler belongs to the CLI

`Controller.__init__` called `signal.signal(SIGINT, ...)`. That is a
side effect for library use, for tests (pytest's process got the pause
handler), and for any caller off the main thread, where `signal.signal`
raises `ValueError`. The handler moves to `main.install_pause_handler(controller)`,
called in offline mode after the controller is built. `controller.py` no
longer imports `signal`.

**I1b (new):** the handler's second-Ctrl-C branch called `sys.exit(1)`, but
`controller.py` never imported `sys`, so aborting raised `NameError` inside
the signal handler. It still stopped the run, but with a confusing
traceback. `main.py` imports `sys`, so the moved handler exits with status 1.
The test calls the handler twice and checks `SystemExit(1)`.

A side effect of the move: Ctrl-C during data loading (before the
controller exists) is now a plain `KeyboardInterrupt` abort. Before, it set
`paused`, and the shell opened at the first step.

### SV2 (new): a GET beyond the buffer hung forever

**How the buffer works.** The client asks for seconds in order (t=0, 1,
2, …), and each second the server answers counts as acknowledged. The
simulator runs ahead of the client, but at most `--buffer_seconds`
(default 900) past the last acknowledged second; then it waits. That wait
is normal backpressure. A client asking for every second, or for small
jumps, always asks for a second the simulator has reached or soon will,
however far ahead it is. That is how serve mode was used, and it is
unchanged.

**The case that hung.** A client that jumps `--buffer_seconds` or more
past the last second it acknowledged. Example: it acknowledges t=100 and
then asks for t=1000. The simulator stops at t=999 and waits for an
acknowledgement newer than 100. The client waits for t=1000, which the
simulator won't produce until it gets that acknowledgement. Both waited
forever, silently. In code: the producer blocks while
`t - last_acked_t >= capacity`, so it can publish up to
`last_acked_t + capacity - 1`, and `get(t)` for a later `t` waited for a
slice that could never come.

**Now** `get` refuses such a `t` at once: "requested t=<t> is beyond the
buffer: at most t=<limit> until a later t is acknowledged
(--buffer_seconds <capacity>)". The client gets it as an `error` reply,
the simulator is unaffected, and the client can carry on with a smaller
`t` (the CLI test does exactly that). The README documents the limit.
Found while writing that test, whose first draft jumped straight to
t=1800.

### SV3 (new): slices showed starts and finishes early

The simulator doesn't tick every second; it jumps from event to event.
Slices exist for every second, so after each step the server fills in the
seconds since the previous step. It filled them with the running set
*after* this step. Example: steps at 10:00:00 and 10:00:30, and job X
starts at 10:00:30.

| Seconds | Before (wrong) | Now |
|---|---|---|
| 10:00:01 – 10:00:29 | X running | X not running |
| 10:00:30 | X running | X running |

So X appeared to start 29 s early. A job ending at 10:00:30 likewise
disappeared from the slices 29 s early. The running set only changes at
steps, so the seconds between two steps should show the set left by the
previous step, and only the step's own second gets the new set.

Measured on the tiny trace, each start and finish showed up early by the
gap since the previous step:

| Step t (s) | Previous step | Change | Seconds reported wrongly |
|---|---|---|---|
| 360 | 355 | job 1 starts | 356–359 |
| 420 | 387 | job 2 starts | 388–419 |
| 3960 | 3930 | job 1 ends | 3931–3959 |
| 4020 | 3995 | job 2 ends | 3996–4019 |

Gaps between steps are bounded by the scheduler and backfill intervals,
so on a busy system they are seconds to tens of seconds. `_maybe_publish` now keeps
the last published set and uses it for the seconds before the current
step. If several steps fall in one second, that second keeps the set from
the first of them. Later seconds use the newest set.

A Digital Twin following the slices saw each job's start and end a little
early. Runtimes were about right, just shifted. This changes what a serve
client sees, not the schedule or the results pickle.

## Tests

`tests/test_serve.py` (11 tests). Shared inputs moved to
`tests/sim_inputs.py` (`write_inputs`, `job`), which `test_simulation.py`
now uses too.

- C1: `Controller(run_logs=None)` runs past the first hourly print to the
  end, and writes no pickle.
- I1: constructing a controller leaves the SIGINT handler alone. The pause
  handler pauses, then exits 1.
- Buffer: the beyond-buffer refusal; an error survives a later plain
  `close()` and is reported; a plain close is a normal end.
- Sim thread (in process): a full session sees both jobs running at
  t = 1800 and saves both; a forced `_step` failure reaches the client as
  "simulation failed after t=0: ValueError: boom" and saves nothing;
  closing the buffer stops the simulation before 00:30 and saves an empty
  history.
- SV3: a per-second client checks every second between each pair of steps
  where the running set changes.
- CLI: a real `main.py --serve` subprocess on a free TCP port with a ZeroMQ
  client: INIT, a refused GET 900, GETs every 600 s to the end, HEALTH, END.
  It exits 0, saves the results, and writes the log file.

The test file imports `start_simulation` and `install_pause_handler`, which
master lacks, so it can't run on master as is. The scratchpad repro scripts
above show each failure on master.

Full suite: 73 tests, under a second.

## Verification

- Offline Kestrel baseline (`configs/kestrel_baseline_conf.yaml`,
  2024-09-01 to 09-04) run from a clean worktree of the branch at 9f2bd99.
  Compared with `scripts/compare_results.py` against
  `results/baseline_5808717.pkl`: identical, 39,620 rows × 37 columns.
  The later removal of `step` touches only the inspector, which a run
  enters only on Ctrl-C, so it can't change the baseline.
- `python -m pytest`: 73 passed.

## Removed: the inspector's `step` command (wanted again later)

Decided in review (2026-12-11): remove it now, and document it so it can
be built properly later. The maintainer expects it to be valuable.

**What it was meant to do.** In the pause-time inspector (Ctrl-C during an
offline run), `step [N]` was to advance the simulation N steps while
staying paused, so the state can be re-inspected after each step. For
example: watch one job move through the queue, or see what a single
backfill pass does.

**Why it never worked** (since the first public commit, 652b7dd):

1. `do_step` required `Controller._step_lock` and returned with
   "Controller has no _step_lock; step unavailable." when it was missing.
   Nothing ever defined it.
2. Even with a lock it would have done the wrong thing. It called
   `_step(False, None, False, False)`, but `_step` does not move the clock:
   `run_sim`'s loop picks the next event time and the scheduler and
   backfill flags before each call. A manual step would have re-run the
   current instant with the main scheduler, backfill and fairshare off.
3. The README called it "mainly useful in … ZMQ server mode", but serve
   mode has no pause handler, so the inspector never opens there.

Removed: `InteractiveShell.do_step`, its unused `threading` import, its
entry in README's inspector command list, and README's "About `step`"
section.

**How to build it later.**

- Move the per-iteration logic out of `run_sim` into a method, say
  `Controller.advance()`, that does one full iteration. It picks the next
  time and the flags, calls `_step`, and does the post-step bookkeeping
  (`step_cnt`, planned/idle node sets, the sreport line, checkpoint).
  `run_sim` becomes a loop over `advance()` plus the stop conditions.
- The scheduling clocks are now locals of `run_sim`: `next_bf_time`,
  `next_bf_sleep`, `next_sched_time`, `previous_small_sched`,
  `small_sched_waiting_time`, `next_fairtree_time`. They move to the
  controller (or a small clock object it owns), so that a step taken from
  the shell leaves the loop in the right state when it resumes.
- No lock is needed in offline mode. The inspector runs inside
  `run_sim`'s loop on the same thread, and the loop is blocked in
  `cmdloop()` while the shell is open. The shell's `step N` calls
  `advance()` N times, stopping early if the run ends.
- Serve mode has no inspector. Using it there would need a pause hook
  between the sim thread and a console, and only then a lock. Leave that
  until someone needs it.
- Verification: the refactor is a pure extraction, so the baseline must
  be byte-identical. Add a test that pauses, steps N, resumes, and gets
  the same job history as an uninterrupted run (determinism).

## Observations (not fixed here)

- The slice protocol has no way to ask for the last slice without knowing
  it. A client finds the end by requesting past it and reading the error.
  HEALTH's `latest_t` and `closed` give the same answer. Left as is.

## Follow-ups

- None required for #16.
- Inspector `step` command: wanted later; design above. No issue yet.
