"""
Backfill moves a busy node to its real free time and tests the job again (#34, B6).

The backfill map is a snapshot taken at the cycle's start. A node the map
shows free now can be busy by the time a job is tested: the main scheduler
started a job on it during a lock yield, or its job has passed its time
limit and is still within OverTimeLimit + KillWait. Such a job used to be
left unstarted and unplanned, with its window carved out of the map on the
nodes it had chosen, free ones included. SLURM's will-run test sees current
usage: it starts the job on nodes that are free, or plans it for when the
busy ones free up (cons_tres job_test.c, `_will_run_test`).

Both scenarios use lock holds 60 s apart (2 s held, 58 s yielded), one job
tested per hold, and a first cycle at 00:00:29 (bf_interval 90 s from the
sim's start, 23:58:59). A job whose trace start is sim_start is placed at
23:59:59, so its limit ends a second before the trace says.
"""
from sim_inputs import run_sim

HOLDS_YAML = ("bf_interval: 90\nbf_max_time: 600\nbf_yield_sleep: 58000000\n"
              "approx_bf_try_per_sec: 0.5\nbf_resolution: 60\nbf_window: 30\n")


def row(jid, partition, submit, start, end, nodes, limit):
    return (f"{jid}|2024-01-02T{submit}|2024-01-02T{start}|2024-01-02T{end}|COMPLETED|{partition}"
            f"|u|a|{nodes}|{nodes}|{limit}|normal")


# Rack r0001 has two nodes, rack r0002 one. R1 and R2 (partition a, rack
# r0001) pass their limit at 00:01:20 and run 20 s into their 30 s KillWait.
# The map shows both free from 00:01:20, as SLURM predicts for a running job.
# H (all three nodes, 2 hours, longer than the 30-minute window) can't be
# planned, and it stops the main pass. J (1 node, tested at the second hold,
# 00:01:29) waits for one rack; r0001 has more nodes in the map, so it was
# chosen though both its nodes were still busy.
RACK_CONF = ("PriorityWeightJobSize=1000\nNodeName=r0001n[1-2]\nNodeName=r0002n1\n"
             "PartitionName=p Nodes=ALL\nPartitionName=a Nodes=r0001n[1-2]\n")
RACK_JOBS = [
    row("R1", "a", "00:00:00", "00:00:00", "00:01:41", 1, "00:01:21"),
    row("R2", "a", "00:00:00", "00:00:00", "00:01:41", 1, "00:01:21"),
    row("H", "p", "00:00:10", "00:01:41", "02:01:41", 3, "02:00:00"),
    row("J", "p", "00:00:10", "02:01:41", "02:11:41", 1, "00:10:00"),
]
RACK_YAML = (HOLDS_YAML + 'considered_partitions: ["p", "a"]\nKillWait: 30\nOverTimeLimit: 0\n'
             "max_switch_wait: 86400\nmax_switch_nodes: 2\n")


def test_a_job_starts_on_a_free_rack_when_the_fuller_one_is_busy(tmp_path):
    results = run_sim(tmp_path, RACK_CONF, RACK_JOBS, extra_yaml=RACK_YAML)
    # J starts at its hold on r0002n1. Before the fix it was left unstarted;
    # H took all three nodes when R1 and R2 ended, and J waited two hours.
    assert str(results.start["J"]) == "2024-01-02 00:01:29"
    assert results.start["H"] == results.end["J"]


# n1 and n2. R (partition a, n1) passes its limit at 00:01:20 and runs 5 of
# its 10 minutes of OverTimeLimit, to 00:06:20; the map shows n1 free from
# 00:01:20. The age factor ranks H, J, L in submit order. H (both nodes, 2
# hours, longer than the window) can't be planned and stops the main pass.
# J (both nodes, 10 minutes) is tested at the second hold, 00:01:29, and can
# start "now" only with n1. L (1 node, 5 minutes) is tested at the third,
# 00:02:29.
CARVE_CONF = ("PriorityWeightAge=1000\nPriorityMaxAge=1-0\nNodeName=n[1-2]\n"
              "PartitionName=p Nodes=ALL\nPartitionName=a Nodes=n1\n")
CARVE_JOBS = [
    row("R", "a", "00:00:00", "00:00:00", "00:06:21", 1, "00:01:21"),
    row("H", "p", "00:00:05", "00:06:21", "02:06:21", 2, "02:00:00"),
    row("J", "p", "00:00:10", "02:06:21", "02:16:21", 2, "00:10:00"),
    row("L", "p", "00:00:15", "02:16:21", "02:21:21", 1, "00:05:00"),
]
CARVE_YAML = (HOLDS_YAML + 'considered_partitions: ["p", "a"]\nKillWait: 0\nOverTimeLimit: 10\n'
              "max_switch_wait: 0\n")


def test_a_busy_node_does_not_carve_the_jobs_window_out_of_a_free_one(tmp_path):
    results = run_sim(tmp_path, CARVE_CONF, CARVE_JOBS, extra_yaml=CARVE_YAML)
    # J is planned for when n1 really frees up (its limit plus OverTimeLimit,
    # 00:11:20, floored to 00:10:29), so n2 is free until then and L starts
    # there at its hold. Before the fix J's window was carved out of n2 from
    # the cycle's start, and L waited until H and J had run (02:16:20).
    assert str(results.start["L"]) == "2024-01-02 00:02:29"
    assert results.start["L"] < results.start["J"]
