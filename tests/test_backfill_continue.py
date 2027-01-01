"""
With bf_continue, a node changing state during a backfill cycle doesn't end
the cycle (#34, B3).

SLURM ends a backfill cycle after a lock yield if partitions, config or
reservations changed; it ends it on job or node changes only without
bf_continue (backfill.c `_yield_locks`). A node that goes DOWN during the
cycle is left out of every later test (`bit_and(avail_bitmap,
up_node_bitmap)`), and a node that comes up joins at the next cycle, since the
map is copied when the cycle starts. The sim used to end the cycle on every
node change.

The scenarios use lock holds 60 s apart (2 s held, 58 s yielded), one job
tested per hold, and a first cycle at 00:00:29 (bf_interval 90 s from the
sim's start, 23:58:59). A node event fires at the first step at or after its
time, here the hold at 00:02:29, before backfill runs in that step.
"""
from sim_inputs import run_sim

HOLDS_YAML = ("bf_interval: 90\nbf_max_time: 600\nbf_yield_sleep: 58000000\n"
              "approx_bf_try_per_sec: 0.5\nbf_resolution: 60\nbf_window: 30\n"
              "max_switch_wait: 0\n")
DAY = "2024-01-02T"
CONF = ("PriorityWeightAge=1000\nPriorityMaxAge=1-0\nNodeName=n[1-4]\n"
        "PartitionName=p Nodes=ALL\n")


def row(jid, submit, start, end, nodes, limit):
    return (f"{jid}|{DAY}{submit}|{DAY}{start}|{DAY}{end}|COMPLETED|p|u|a"
            f"|{nodes}|{nodes}|{limit}|normal")


# R holds n1 until 00:05. The age factor ranks H, A, B in submit order. H (all
# four nodes, 2 hours, longer than the 30-minute window) can't be planned and
# stops the main pass. A is tested at the second hold (00:01:29) and starts
# on n2; B is tested at the third (00:02:29).
JOBS = [
    row("R", "00:00:00", "00:00:00", "00:05:00", 1, "00:05:01"),
    row("H", "00:00:05", "00:05:00", "02:05:00", 4, "02:00:00"),
    row("A", "00:00:10", "00:05:00", "00:15:00", 1, "00:10:00"),
    row("B", "00:00:15", "00:05:00", "00:15:00", 1, "00:10:00"),
]


def down(node, start, end):
    return {"node_events_dump": ("NodeName|TimeStart|TimeEnd|State|Reason\n"
                                 f"{node}|{DAY}{start}|{DAY}{end}|DOWN|test\n")}


def test_a_node_going_down_does_not_end_the_cycle(tmp_path):
    results = run_sim(tmp_path, CONF, JOBS, dumps=down("n4", "00:02:00", "01:00:00"),
                      extra_yaml=HOLDS_YAML + "bf_continue: true\n")
    assert str(results.start["A"]) == "2024-01-02 00:01:29"
    # B is tested at its hold and starts. Before the fix n4 going down
    # emptied the backfill queue, and B waited for the next cycle (00:05:59).
    assert str(results.start["B"]) == "2024-01-02 00:02:29"


def test_a_node_that_went_down_is_not_used_later_in_the_cycle(tmp_path):
    results = run_sim(tmp_path, CONF, JOBS, dumps=down("n3", "00:02:00", "01:00:00"),
                      extra_yaml=HOLDS_YAML + "bf_continue: true\n")
    # n3 is free in the cycle's map and comes before n4, but it is down now.
    assert str(results.start["B"]) == "2024-01-02 00:02:29"
    assert results.assigned_nodes["B"] == ["n4"]


def test_without_bf_continue_a_node_change_still_ends_the_cycle(tmp_path):
    results = run_sim(tmp_path, CONF, JOBS, dumps=down("n4", "00:02:00", "01:00:00"),
                      extra_yaml=HOLDS_YAML + "bf_continue: false\n")
    # The queue is emptied at 00:02:29; the next cycle starts bf_interval
    # after it ends, and B is tested at its third hold.
    assert str(results.start["B"]) == "2024-01-02 00:05:59"
