"""The run stops at sim_end, and every job is in the results (#29).

Only the window matters: no job starts after sim_end. Jobs still running
then keep their scheduled end, and jobs that never started are written with
no start. The window in these runs is 2024-01-02 to 2024-01-03.
"""
import pandas as pd
import pytest

from aux_funcs import job_history_to_df
from controller import Controller
from logging_setup import setup_run_logs
from sim_inputs import write_inputs

SIM_END = pd.Timestamp("2024-01-03T00:00:00")
FOUR_NODES = "NodeName=n[1-4]\nPartitionName=p Nodes=ALL\n"
WATTS = 500.0  # per node, for every job
# Well above these runs' length (a day of passes is a few thousand steps),
# so a run that doesn't stop at sim_end is caught rather than left to hang.
MAX_STEPS = 50_000


def row(jid, start, end, nodes, timelimit="2-00:00:00"):
    """A job of user u submitted at its trace start; times are ISO datetimes."""
    return f"{jid}|{start}|{start}|{end}|COMPLETED|p|u|a|{nodes}|{nodes}|{timelimit}|normal"


def controller(tmp_path, jobs, **kwargs):
    config = write_inputs(tmp_path, jobs, slurm_conf=FOUR_NODES, **kwargs)
    output = tmp_path / "results.pkl"
    c = Controller(config, str(output), run_logs=setup_run_logs(output))
    for job in c.queue.all_jobs:
        job.true_node_power = job.node_power = WATTS
    return c


def results(c):
    return job_history_to_df(c.job_history).set_index("jid")


# Job 1 holds 3 nodes past sim_end. Job 0 runs an hour on the fourth. Job 2
# needs 2 nodes, so it waits for job 1; before, the run went on past sim_end
# and started it when job 1 ended.
JOBS = [
    row("0", "2024-01-02T00:01:00", "2024-01-02T01:01:00", 1),
    row("1", "2024-01-02T00:01:00", "2024-01-03T00:30:00", 3),
    row("2", "2024-01-02T00:02:00", "2024-01-02T01:02:00", 2),
]


def test_no_job_starts_after_sim_end(tmp_path):
    c = controller(tmp_path, JOBS)
    c.run_sim(max_steps=MAX_STEPS)
    r = results(c)
    assert c.time <= SIM_END
    assert r.start.dropna().max() <= SIM_END
    assert pd.isna(r.start["2"]) and pd.isna(r.end["2"])


def test_every_job_is_in_the_results_finished_then_running_then_not_started(tmp_path, capsys):
    c = controller(tmp_path, JOBS)
    c.run_sim(max_steps=MAX_STEPS)
    r = results(c)
    assert list(r.index) == ["0", "1", "2"]
    assert list(r.state) == ["COMPLETED", "RUNNING", "PRIORITY"]
    assert r.last_skip["2"]  # the scheduler's reason it waited
    out = capsys.readouterr().out
    assert "1 jobs still running at sim_end (2024-01-03 00:00:00) are in the results" in out
    assert "WARNING: 1 jobs had not started when the run ended" in out
    assert "1  main queue:" in out


def test_a_job_running_at_sim_end_keeps_its_scheduled_end(tmp_path):
    c = controller(tmp_path, JOBS)
    c.run_sim(max_steps=MAX_STEPS)
    r = results(c)
    # Its trace runtime is 24 h 29 min, from its start in the sim.
    assert r.end["1"] == r.start["1"] + pd.Timedelta(hours=24, minutes=29)
    assert r.end["1"] > SIM_END
    assert r.assigned_nodes["1"] and len(r.assigned_nodes["1"]) == 3


def test_the_energy_of_a_job_running_at_sim_end_counts_up_to_sim_end(tmp_path):
    # Submits at 00:01:29 put the run's last step at 23:59:39, before
    # sim_end, so the energy is not simply counted to the last step.
    c = controller(tmp_path, [job.replace(":00|", ":29|", 2) for job in JOBS])
    c.run_sim(max_steps=MAX_STEPS)
    assert c.time < SIM_END
    r = results(c)
    node_seconds = (1 * (r.end["0"] - r.start["0"]).total_seconds()
                    + 3 * (SIM_END - r.start["1"]).total_seconds())
    assert c.total_energy == pytest.approx(WATTS * node_seconds / 1e9)


def test_a_job_held_for_good_ends_the_run_at_sim_end(tmp_path):
    # L8: the QOS allows user u 2 nodes, so the 3-node job is held for good.
    # Before, a held job kept run_sim going for ever (here, to MAX_STEPS).
    qos_dump = (
        "Name|Priority|GrpTRES|GrpJobs|GrpSubmit|MaxTRESPU|MaxJobsPU|MaxJobs|MaxSubmitPU|MaxSubmit\n"
        "normal|0||||node=2||||\n"
    )
    c = controller(tmp_path, [row("1", "2024-01-02T00:01:00", "2024-01-02T01:01:00", 3)],
                   qos_dump=qos_dump)
    c.run_sim(max_steps=MAX_STEPS)
    assert c.step_cnt < MAX_STEPS
    assert c.time <= SIM_END
    r = results(c)
    assert list(r.index) == ["1"] and pd.isna(r.start["1"])
    assert r.last_skip["1"] == "PARTITION-QOS-RESOURCE-LIMIT p"


def test_a_job_that_finishes_by_sim_end_is_completed(tmp_path):
    c = controller(tmp_path, [row("1", "2024-01-02T00:01:00", "2024-01-02T23:00:00", 4)])
    c.run_sim(max_steps=MAX_STEPS)
    r = results(c)
    assert list(r.state) == ["COMPLETED"]
    assert r.end["1"] <= SIM_END


def test_events_at_sim_end_itself_are_run(tmp_path):
    # Job 2 is submitted at sim_end exactly, so it is in the queue at the
    # stop (or starts then); it was never left unsubmitted.
    c = controller(tmp_path, [
        row("1", "2024-01-02T00:01:00", "2024-01-02T01:01:00", 1),
        row("2", "2024-01-03T00:00:00", "2024-01-03T01:00:00", 1),
    ])
    c.run_sim(max_steps=MAX_STEPS)
    r = results(c)
    assert r.state["2"] != "FUTURE"
    assert pd.isna(r.start["2"]) or r.start["2"] == SIM_END
