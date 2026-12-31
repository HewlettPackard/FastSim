"""When node events take a node down and bring it back (R10, #28).

In SLURM a node event's TimeEnd is when the node was resumed, so the node is
back then, however late the sim's step fires the event. These tests set the
controller's time and run its node-event check directly, so the times are
exact rather than depending on when the sim steps.
"""
import pandas as pd
import pytest

from controller import Controller
from sim_inputs import write_inputs

TWO_NODES = "NodeName=n[1-2]\nPartitionName=p Nodes=ALL\n"
DAY = "2024-01-02T"
JOB = f"j|{DAY}00:01:00|{DAY}00:01:00|{DAY}00:02:00|COMPLETED|p|u|a|1|1|01:00:00|normal"


def t(time):
    return pd.Timestamp(f"{DAY}{time}").to_pydatetime()


def controller(tmp_path, *events):
    """A controller over two nodes with n2's events: (start, end, state) per row."""
    dump = "NodeName|TimeStart|TimeEnd|State|Reason\n" + "".join(
        f"n2|{DAY}{start}|{DAY}{end}|{state}|test\n" for start, end, state in events
    )
    config = write_inputs(tmp_path, [JOB], slurm_conf=TWO_NODES,
                          dumps={"node_events_dump": dump})
    c = Controller(config, str(tmp_path / "results.pkl"))
    return c, next(node for node in c.partitions.nodes if node.nid == "n2")


def check_at(c, time):
    c.time = t(time)
    c._check_down_nodes()


def test_a_node_is_back_at_its_events_end_however_late_it_fires(tmp_path):
    # The event fires 15 s late; n2 is still back at 00:40:15. Counting the
    # event's 30 minutes from the firing step brought it back at 00:40:30.
    c, n2 = controller(tmp_path, ("00:10:15", "00:40:15", "DOWN"))
    check_at(c, "00:10:30")
    assert n2.down and n2.up_time == t("00:40:15")
    check_at(c, "00:40:15")
    assert not n2.down


def test_back_to_back_events_add_no_lag(tmp_path):
    # A DRAIN then a DOWN with no gap (different states, so not merged). At
    # the first step after 00:40:15 n2 comes up and goes down again, until
    # the second event's end. Before, the second event found n2 still down
    # (back at 00:40:30), waited, and then ran its whole 30 minutes.
    c, n2 = controller(tmp_path, ("00:10:15", "00:40:15", "DRAIN"),
                       ("00:40:15", "01:10:15", "DOWN"))
    check_at(c, "00:10:30")
    check_at(c, "00:40:20")
    assert n2.down and n2.up_time == t("01:10:15")
    assert not n2.down_schedule


@pytest.mark.parametrize("second, back", [
    (("00:20:15", "01:10:15", "DOWN"), "01:10:15"),  # ends later: down until it ends
    (("00:20:15", "00:30:15", "DOWN"), "00:40:15"),  # inside the first: no change
])
def test_overlapping_events_keep_the_node_down_until_the_later_end(tmp_path, second, back):
    # SLURM never records overlapping events for one node; other input can.
    # n2 is down over the union of the two. Before, the second event waited
    # for n2 to come back and then ran its whole length again.
    c, n2 = controller(tmp_path, ("00:10:15", "00:40:15", "DOWN"), second)
    check_at(c, "00:10:30")
    check_at(c, "00:20:30")
    assert n2.down and n2.up_time == t(back)
    assert not n2.down_schedule
    check_at(c, back)
    assert not n2.down
