"""
Backfill uses the real "now" at every lock hold (#34, B1).

SLURM reads the clock again after each lock yield and fits a job from the
later of its block's start and now (backfill.c: `sched_start = time(NULL)`
after `_yield_locks`, `now = time(NULL)` per job, `end_time = time_limit +
MAX(start_res, now)`). The sim used to add only `bf_yield_interval` per hold,
not the yield sleep, and fitted a job from its block's start.
"""
import pandas as pd

from aux_funcs import job_history_to_df
from controller import Controller
from sim_inputs import run_sim, write_inputs

# Two 1-CPU nodes. The size factor ranks a 2-node job above a 1-node job.
CONF = "PriorityWeightJobSize=1000\nNodeName=n[1-2]\nPartitionName=p Nodes=ALL\n"

# No end padding, so a node's free time in the backfill map is its job's
# limit; a 60 s map resolution.
BASE_YAML = "KillWait: 0\nOverTimeLimit: 0\nbf_resolution: 60\nmax_switch_wait: 0\n"


def row(jid, submit, start, end, nodes, limit):
    return (f"{jid}|2024-01-02T{submit}|2024-01-02T{start}|2024-01-02T{end}|COMPLETED|p|u|a"
            f"|{nodes}|{nodes}|{limit}|normal")


# R, H and L share n1 and n2; R starts at sim_start, so the sim places it at
# 23:59:59, and it holds n1 until 01:00:59. With one job tested per lock hold
# (2 s x 0.5 per second), the first cycle that sees H and L starts at
# 00:01:01.5: H (both nodes, first) is planned for when R ends, 3,597.5 s in,
# which the map's 60 s resolution floors to 3,540 s, so n2 is free until then.
# L's 59-minute limit fills that gap exactly, so it fits only if it starts at
# the cycle's start; its hold is 2.5 s later.
OVERRUN_JOBS = [
    row("R", "00:00:00", "00:00:00", "01:01:00", 1, "01:01:00"),
    row("H", "00:00:10", "01:01:00", "02:01:00", 2, "01:00:00"),
    row("L", "00:00:10", "02:01:00", "03:00:00", 1, "00:59:00"),
]
OVERRUN_YAML = BASE_YAML + "bf_interval: 60\napprox_bf_try_per_sec: 0.5\n"


def test_backfill_does_not_start_a_job_that_would_overrun_a_plan(tmp_path):
    results = run_sim(tmp_path, CONF, OVERRUN_JOBS, extra_yaml=OVERRUN_YAML)
    # Started at its hold, L would run 2.5 s into H's planned block, so it
    # waits for H. Before the fix it started at 00:01:04. (The map floors H's
    # start to 00:01:01.5 + 3,540 s; SLURM's node_space floors the same way.)
    assert results.start["H"] == results.end["R"]
    assert results.start["L"] >= results.end["H"]


# Lock holds are 60 s apart (2 s held, 58 s yielded), one job tested per
# hold, and the first cycle starts at 00:00:29 (bf_interval 90 s from the
# sim's start, 23:58:59). R1 (placed at 23:59:59) ends at its limit at
# 00:00:59, 30 s into the cycle, freeing n1. R2 holds n2 for hours, so H (both
# nodes, tested first) can't start, and it stops the main pass when R1 ends.
# At the second hold, 60 s in, n1 has been free for 30 s, so L starts then.
# Before the fix the map's "now" there was 2 s, so L was planned for 30 s in
# and waited for a later cycle.
MISSED_JOBS = [
    row("R1", "00:00:00", "00:00:00", "00:01:00", 1, "00:01:00"),
    row("R2", "00:00:00", "00:00:00", "05:00:00", 1, "05:00:00"),
    row("H", "00:00:10", "05:00:00", "06:00:00", 2, "01:00:00"),
    row("L", "00:00:10", "00:01:30", "00:11:30", 1, "00:10:00"),
]
MISSED_YAML = (BASE_YAML + "bf_interval: 90\nbf_max_time: 600\nbf_yield_sleep: 58000000\n"
               "approx_bf_try_per_sec: 0.5\n")


def run_recording_holds(tmp_path, monkeypatch, jobs, extra_yaml):
    """Run the sim; return its results and (time, "now", jobs started) per lock hold."""
    holds = []
    get_jobs = Controller._get_backfill_jobs

    def record(self, n_try):
        backfill_now, finished = get_jobs(self, n_try)
        holds.append((self.time, self.bf_secs_past, [job.jid for job, _ in backfill_now]))
        return backfill_now, finished

    monkeypatch.setattr(Controller, "_get_backfill_jobs", record)
    controller = Controller(write_inputs(tmp_path, jobs, slurm_conf=CONF, extra_yaml=extra_yaml),
                            "", run_logs=None)
    controller.run_sim()
    return job_history_to_df(controller.job_history).set_index("jid"), holds


def test_backfill_starts_a_job_on_a_node_freed_before_the_hold(tmp_path, monkeypatch):
    results, holds = run_recording_holds(tmp_path, monkeypatch, MISSED_JOBS, MISSED_YAML)
    assert results.end["R1"] == pd.Timestamp("2024-01-02T00:00:59")
    # L starts at the first cycle's second hold
    assert holds[1][:2] == (pd.Timestamp("2024-01-02T00:01:29"), 60)
    assert holds[1][2] == ["L"]
    assert results.start["L"] == pd.Timestamp("2024-01-02T00:01:29")


def test_backfill_now_is_the_time_since_the_cycle_began(tmp_path, monkeypatch):
    _, holds = run_recording_holds(tmp_path, monkeypatch, OVERRUN_JOBS,
                                   OVERRUN_YAML + "bf_max_time: 600\nbf_yield_sleep: 58000000\n")
    # Each later hold of a cycle comes one hold period (2 s held + 58 s
    # yielded) after the one before, and "now" moves on by the same 60 s.
    later = [(prev, hold) for prev, hold in zip(holds, holds[1:]) if hold[1] > 0]
    assert later
    for (prev_time, prev_now, _), (time, now, _) in later:
        assert (time - prev_time).total_seconds() == now - prev_now == 60
