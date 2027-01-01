"""
Backfill counts a job's same-rack nodes from the time blocks it can use (#34, B5).

When a plan splits a node's free time in two, the node is in two of the
backfill map's intervals. A job that waits for one rack could walk past the
early interval to the later one; dropping the early interval as too short
also dropped the node from its rack, though the later interval still held
it. SLURM tests a job against one set of nodes free through its whole
window (backfill.c builds one avail_bitmap), so a node is in or out.
"""
import pytest

from aux_funcs import job_history_to_df
from controller import Controller
from sim_inputs import write_inputs

# Five nodes on one rack (the rack is a node name's first 5 characters).
# Partition q holds two of them. The age factor ranks jobs by submit time.
CONF = ("PriorityWeightAge=1000\nPriorityMaxAge=1-0\nNodeName=r0001n[1-5]\n"
        "PartitionName=p Nodes=ALL\nPartitionName=q Nodes=r0001n[3-4]\n")


def row(jid, partition, submit, start, end, nodes, limit):
    return (f"{jid}|2024-01-02T{submit}|2024-01-02T{start}|2024-01-02T{end}|COMPLETED|{partition}"
            f"|u|a|{nodes}|{nodes}|{limit}|normal")


# R and R4 are running at the start (the sim places them at 23:59:59): R on
# n1-n2 until 00:59:59, R4 on n3 until 00:29:59. P (q, first) is planned on
# n3-n4 from 00:29:59 for 10 minutes, which splits n4's free time into
# "now to 00:29" and "00:39 on". X (all five nodes, 15 minutes) walks n4's
# early block, n5, n3-n4 from 00:39 and n1-n2 from 00:59; there it has five
# nodes, and drops n4's early block as too short. Y (1 node, 2 hours) can
# start now only on n5, and only if X isn't planned there from 00:59.
JOBS = [
    row("R", "p", "00:00:00", "00:00:00", "01:00:00", 2, "01:00:00"),
    row("R4", "q", "00:00:00", "00:00:00", "00:30:00", 1, "00:30:00"),
    row("P", "q", "00:00:01", "00:30:00", "00:40:00", 2, "00:10:00"),
    row("X", "p", "00:00:02", "01:00:00", "01:15:00", 5, "00:15:00"),
    row("Y", "p", "00:00:03", "01:15:00", "03:15:00", 1, "02:00:00"),
]


@pytest.mark.parametrize("max_switch_wait", [0, 86400], ids=["any-rack", "same-rack"])
def test_a_node_split_by_a_plan_still_counts_for_its_rack(tmp_path, max_switch_wait):
    yaml = ('considered_partitions: ["p", "q"]\nKillWait: 0\nOverTimeLimit: 0\n'
            f"bf_resolution: 60\nmax_switch_wait: {max_switch_wait}\n")
    controller = Controller(write_inputs(tmp_path, JOBS, slurm_conf=CONF, extra_yaml=yaml),
                            "", run_logs=None)
    controller.run_sim()
    results = job_history_to_df(controller.job_history).set_index("jid")
    assert results.start["P"] == results.end["R4"]
    # X is planned from when R ends, so Y can't take n5 ahead of it. On
    # master, with the same-rack wait, n4 was dropped, X went unplanned and
    # Y started on n5 at 00:00:34, delaying X by an hour.
    assert results.start["X"] == results.end["R"]
    assert results.start["Y"] >= results.end["X"]
