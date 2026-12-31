"""What a node-down shrink or termination gives back (R3, #30).

When a node goes down under a job and no free node can take its place, the
sim shrinks a multi-node job by that node, or ends a one-node job, and
resubmits the rest of the lost node's work as a resub_* job. A shrink frees
the lost node's QOS node quota and power at once, as SLURM's resize does
(job_pre_resize_acctg / job_post_resize_acctg); the cluster's energy counts
each job's nodes over the time it held them.
"""
import pandas as pd
import pytest

from aux_funcs import job_history_to_df
from controller import Controller
from logging_setup import setup_run_logs
from sim_inputs import write_inputs

DAY = "2024-01-02T"
WATTS = 500.0  # per node, for every job
# These runs take a few hundred steps. The cap stops a run whose job is held
# for good: such a job stays queued and keeps run_sim going (L8, #30's note).
MAX_STEPS = 20_000
# The QOS allows 2 nodes per user and 2 in all.
NODE_LIMITS = (
    "Name|Priority|GrpTRES|GrpJobs|GrpSubmit|MaxTRESPU|MaxJobsPU|MaxJobs|MaxSubmitPU|MaxSubmit\n"
    "normal|0|node=2|||node=2||||\n"
)


def row(jid, submit, start, end, nodes):
    """A job of user u on 2024-01-02; times are HH:MM:SS. The runtime is end - start."""
    return (f"{jid}|{DAY}{submit}|{DAY}{start}|{DAY}{end}|COMPLETED|p|u|a"
            f"|{nodes}|{nodes}|04:00:00|normal")


def n1_down(start, end):
    return {"node_events_dump": ("NodeName|TimeStart|TimeEnd|State|Reason\n"
                                 f"n1|{DAY}{start}|{DAY}{end}|DOWN|test\n")}


def controller(tmp_path, slurm_conf, jobs):
    """A controller whose jobs all draw WATTS per node, with n1 down 01:30-02:00."""
    config = write_inputs(tmp_path, jobs, slurm_conf=slurm_conf, qos_dump=NODE_LIMITS,
                          dumps=n1_down("01:30:00", "02:00:00"))
    output = tmp_path / "results.pkl"
    c = Controller(config, str(output), run_logs=setup_run_logs(output))
    for job in c.queue.all_jobs:
        job.true_node_power = job.node_power = WATTS
    return c


def joules(node_minutes):
    """Energy in the controller's unit (GJ) of node_minutes at WATTS per node."""
    return WATTS * node_minutes * 60 / 1e9


TWO_NODES = "NodeName=n[1-2]\nPartitionName=p Nodes=ALL\n"
# Job 1 holds both nodes (the sim starts it at its first pass, 01:05), so
# when n1 goes down at 01:30 it shrinks to n2, and the rest of its work on n1
# runs as resub_1_n1 once n1 is back at 02:00. Job 2 needs the user's whole
# 2-node limit. The trace's work is 2 x 120 + 2 x 30 node-minutes.
SHRINK_JOBS = [row("1", "01:00:00", "01:00:00", "03:00:00", 2),
               row("2", "01:10:00", "01:10:00", "01:40:00", 2)]


def test_a_shrink_frees_the_lost_nodes_quota_and_power_at_once(tmp_path):
    c = controller(tmp_path, TWO_NODES, SHRINK_JOBS)
    qos = c.queue.qos_objects["normal"]
    job = next(j for j in c.queue.all_jobs if j.jid == "1")
    after_shrink = []
    check_down_nodes = c._check_down_nodes

    def recording():
        check_down_nodes()
        if job.nodes == 1 and not after_shrink:
            after_shrink.append((qos.usr_node_quota_remaining["u"], qos.node_quota_remaining,
                                 c.power_usage))

    c._check_down_nodes = recording
    c.run_sim(max_steps=MAX_STEPS)
    # Job 1 holds one node now. Before, it still held two of the quota and
    # 1,000 W until it ended.
    assert after_shrink == [(1, 1, pytest.approx(WATTS / 1e6))]
    # Everything has ended: the quota is whole and the power is zero. Before,
    # one node of each stayed taken for the rest of the run.
    assert (qos.usr_node_quota_remaining["u"], qos.node_quota_remaining) == (2, 2)
    assert c.power_usage == pytest.approx(0, abs=1e-12)


def test_a_job_needing_the_whole_limit_starts_after_a_shrunk_job_ends(tmp_path):
    # Job 2 waits for job 1 and resub_1_n1 to end, then gets both nodes.
    # Before, the leaked node left the user 1 node of quota, so job 2 was held
    # for good and never ran.
    c = controller(tmp_path, TWO_NODES, SHRINK_JOBS)
    c.run_sim(max_steps=MAX_STEPS)
    results = job_history_to_df(c.job_history).set_index("jid")
    resub_end = results.loc["resub_1_n1", "end"]
    assert resub_end > results.loc["1", "end"]
    assert resub_end <= results.loc["2", "start"] < resub_end + pd.Timedelta(minutes=1)


def test_a_shrunk_jobs_energy_counts_its_nodes_over_time(tmp_path):
    # Job 1 ran 2 nodes until the shrink and 1 after; with resub_1_n1's rest
    # of the work on n1 and job 2, that is the trace's work. Before, job 1
    # counted 1 node for its whole 120 minutes (and job 2 never ran).
    c = controller(tmp_path, TWO_NODES, SHRINK_JOBS)
    c.run_sim(max_steps=MAX_STEPS)
    job = next(j for j in c.job_history if j.jid == "1")
    assert [nodes for _, nodes in job.node_timeline] == [2, 1]
    assert c.total_energy == pytest.approx(joules(2 * 120 + 2 * 30))


def test_a_job_ended_by_a_node_down_event_counts_only_the_time_it_ran(tmp_path):
    # One node: job 1 ends at 01:30 and the rest of its work runs as resub_1
    # once n1 is back. Together that is the trace's 120 minutes. Before, job 1
    # counted its full 120 minutes and resub_1 the rest again.
    c = controller(tmp_path, "NodeName=n1\nPartitionName=p Nodes=ALL\n",
                   [row("1", "01:00:00", "01:00:00", "03:00:00", 1)])
    c.run_sim(max_steps=MAX_STEPS)
    results = job_history_to_df(c.job_history).set_index("jid")
    assert results.loc["1", "end"] == pd.Timestamp(f"{DAY}01:30:00")
    ran = results.loc["1", "end"] - results.loc["1", "start"]
    assert results.loc["resub_1", "runtime"] == pd.Timedelta(minutes=120) - ran
    assert c.total_energy == pytest.approx(joules(120))
    assert c.power_usage == pytest.approx(0, abs=1e-12)
