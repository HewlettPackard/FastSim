"""
Backfill tests see current node usage, not only the cycle-start map (#34, B10).

SLURM keeps running jobs out of the backfill map (node_space holds only what
backfill reserved in the cycle) and its will-run test reads current usage at
every test (cons_tres `_will_run_test`). The sim's map is a snapshot taken
when the cycle starts, with each node joining when its running job is
predicted to end. A node whose job ended early stayed busy in it until the
next cycle, and a node a job took during the cycle stayed free in it.

The scenarios use lock holds 60 s apart (2 s held, 58 s yielded), one job
tested per hold, and a first cycle at 00:00:29 (bf_interval 90 s from the
sim's start, 23:58:59). The job at the top of the queue can't start, so the
main pass stops there and the other jobs can only start by backfill.
"""
from sim_inputs import run_sim

HOLDS_YAML = ("bf_interval: 90\nbf_max_time: 600\nbf_yield_sleep: 58000000\n"
              "approx_bf_try_per_sec: 0.5\nbf_resolution: 60\nbf_window: 180\n"
              "max_switch_wait: 0\nbf_continue: true\n")
DAY = "2024-01-02T"


def conf(nodes):
    return ("PriorityWeightAge=1000\nPriorityMaxAge=1-0\n"
            f"NodeName=n[1-{nodes}]\nPartitionName=p Nodes=ALL\n")


def row(jid, submit, start, end, nodes, limit):
    return (f"{jid}|{DAY}{submit}|{DAY}{start}|{DAY}{end}|COMPLETED|p|u|a"
            f"|{nodes}|{nodes}|{limit}|normal")


def events(*rows):
    return {"node_events_dump": "NodeName|TimeStart|TimeEnd|State|Reason\n" + "".join(
        f"{node}|{DAY}{start}|{DAY}{end}|DOWN|test\n" for node, start, end in rows)}


def test_a_node_freed_during_the_cycle_is_used_at_the_next_hold(tmp_path):
    # R1 has a 20-minute limit but ends at 00:00:59; R2 runs for 3 hours. H
    # (both nodes) can't start. J (1 node, 30 minutes) is tested at the
    # second hold, 00:01:29, when R1's node is idle. With a 40-minute window
    # the cycle-start map had R1's node free only from 00:20 to 00:40, too
    # short for J, so backfill counted the cycle as done for J's size; the
    # node freed early is free from now to 00:40.
    jobs = [
        row("R1", "00:00:00", "00:00:00", "00:01:00", 1, "00:20:00"),
        row("R2", "00:00:00", "00:00:00", "03:00:00", 1, "03:00:00"),
        row("H", "00:00:05", "00:05:00", "02:05:00", 2, "02:00:00"),
        row("J", "00:00:10", "00:05:00", "00:35:00", 1, "00:30:00"),
    ]
    results = run_sim(tmp_path, conf(2), jobs,
                      extra_yaml=HOLDS_YAML.replace("bf_window: 180", "bf_window: 40"))
    # Before the fix the map showed R1's node busy until 00:20, so J waited
    # for the next cycle.
    assert str(results.start["J"]) == "2024-01-02 00:01:29"
    assert list(results.assigned_nodes["J"]) == list(results.assigned_nodes["R1"])


def test_a_node_taken_during_the_cycle_is_not_planned_on(tmp_path):
    # R1 runs until 00:30 on n2 and R2 for 2 hours on n1; n3 and n4 are idle.
    # F1 and F2 (all four nodes, 10 hours, past the window) head the queue
    # and are tested at the first two holds. n1 goes down at 00:02 and R2
    # moves to an idle node (the swap model). H (3 nodes, 30 minutes) is
    # tested at 00:02:29: the nodes left are n2 (free at 00:30), the node R2
    # moved to (free at 02:00) and the other idle one, so H is planned at
    # 02:00. L (1 node, 60 minutes) is tested at 00:03:29 and fits on the idle
    # node before then.
    jobs = [
        row("R1", "00:00:00", "00:00:00", "00:30:00", 1, "00:30:00"),
        row("R2", "00:00:00", "00:00:00", "02:00:00", 1, "02:00:00"),
        row("F1", "00:00:01", "12:00:00", "22:00:00", 4, "10:00:00"),
        row("F2", "00:00:02", "12:00:00", "22:00:00", 4, "10:00:00"),
        row("H", "00:00:05", "12:00:00", "12:30:00", 3, "00:30:00"),
        row("L", "00:00:10", "12:00:00", "13:00:00", 1, "01:00:00"),
    ]
    results = run_sim(tmp_path, conf(4), jobs, dumps=events(("n1", "00:02:00", "23:00:00")),
                      extra_yaml=HOLDS_YAML)
    # Before the fix the map still showed R2's new node free, so H was planned
    # at 00:30 across all three, L couldn't fit before that, and it waited for
    # the next cycle (00:08:59).
    assert str(results.start["L"]) == "2024-01-02 00:03:29"
    assert str(results.start["H"]) == "2024-01-02 02:00:29"


def test_a_node_that_comes_up_during_the_cycle_waits_for_the_next_one(tmp_path):
    # n2 is down until 00:01:30, so it isn't in the cycle's map. J is tested
    # at 00:02:29, when n2 is up and idle; as in SLURM (node_space is copied
    # when the cycle starts) it isn't used in this cycle, and J starts at its
    # test in the next one.
    jobs = [
        row("R1", "00:00:00", "00:00:00", "03:00:00", 1, "03:00:00"),
        row("H", "00:00:05", "00:05:00", "02:05:00", 2, "02:00:00"),
        row("G", "00:00:06", "00:05:00", "02:05:00", 2, "02:00:00"),
        row("J", "00:00:10", "00:05:00", "00:15:00", 1, "00:10:00"),
    ]
    results = run_sim(tmp_path, conf(2), jobs, dumps=events(("n2", "00:00:00", "00:01:30")),
                      extra_yaml=HOLDS_YAML)
    assert str(results.start["J"]) == "2024-01-02 00:06:59"
