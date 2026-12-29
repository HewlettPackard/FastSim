"""Tests for the behaviour-preserving speed-ups (#24)."""
from controller import Controller
from logging_setup import setup_run_logs
from sim_inputs import write_inputs

DAY = "2024-01-02T"
SLURM_CONF = "NodeName=n[1-4]\nPartitionName=p Nodes=ALL\n"


def row(jid, submit, start, end, nodes=1):
    """A job on 2024-01-02; times are HH:MM:SS."""
    return (
        f"{jid}|{DAY}{submit}|{DAY}{start}|{DAY}{end}|COMPLETED|p|u|a"
        f"|{nodes}|{nodes}|02:00:00|normal"
    )


def busy_controller(tmp_path):
    """
    A run that exercises every way a node's free flag changes: jobs start
    and end, a reservation starts and ends, and a node goes down (with a job
    on it) and comes back.
    """
    jobs = [
        row("1", "01:00:00", "01:00:00", "02:00:00", nodes=2),
        row("2", "01:05:00", "01:05:00", "01:50:00", nodes=1),
        row("3", "01:10:00", "02:10:00", "03:00:00", nodes=4),
        row("4", "01:20:00", "03:00:00", "03:30:00", nodes=1),
    ]
    dumps = {
        "resv_dump_current": (
            "RESV_NAME|START_TIME|END_TIME|NODELIST\n"
            f"r|{DAY}01:30:00|{DAY}02:00:00|n4\n"
        ),
        "node_events_dump": (
            "NodeName|TimeStart|TimeEnd|State|Reason\n"
            f"n1|{DAY}01:15:00|{DAY}01:45:00|DOWN|test\n"
        ),
    }
    config = write_inputs(tmp_path, jobs, slurm_conf=SLURM_CONF, dumps=dumps)
    output = tmp_path / "results.pkl"
    return Controller(config, str(output), run_logs=setup_run_logs(output))


def test_free_node_count_follows_every_change_of_a_nodes_free_flag(tmp_path):
    controller = busy_controller(tmp_path)
    nodes = controller.partitions.nodes
    seen = []
    step = controller._step

    def checked_step(*args):
        step(*args)
        actual = sum(1 for node in nodes if node.free)
        assert controller.partitions.free_node_count == actual
        seen.append(actual)

    controller._step = checked_step
    assert controller.partitions.free_node_count == len(nodes)
    controller.run_sim()
    # The run went through busy, partly free and all-free states.
    assert min(seen) == 0 and max(seen) == len(nodes) and len(set(seen)) > 2


def test_sreport_idle_nodes_are_the_free_nodes_not_planned(tmp_path):
    # The idle column was the size of a set rebuilt over every node each
    # step; it is now a count, and must give the same number.
    controller = busy_controller(tmp_path)
    expected = []
    step = controller._step

    def recording_step(*args):
        step(*args)
        planned = {node for node in controller.planned_nodes if node.free}
        idle = {node for node in controller.partitions.nodes
                if node.free and node not in planned}
        expected.append(len(idle))

    controller._step = recording_step
    controller.run_sim()
    lines = (tmp_path / "logs" / "sreport_results.log").read_text().splitlines()
    assert lines[0].endswith(",idle_nodes")
    assert [int(line.rsplit(",", 1)[1]) for line in lines[1:]] == expected
