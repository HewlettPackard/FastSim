"""End-to-end runs for reservation handling (#19)."""
from datetime import datetime, timedelta
from types import SimpleNamespace

from controller import Controller
from data_reader import read_supplementary_reservations
from sim_inputs import JOB_HEADER, run_sim

HEADER = JOB_HEADER + "|JobName|SubmitLine"
RESV_HEADER = "RESV_NAME|START_TIME|END_TIME|NODELIST"
DAY = "2024-01-02T"


def at(hhmmss):
    return datetime.fromisoformat(DAY + hhmmss)


def row(jid, submit, start, end, *, nodes=1, line="sbatch job.sh"):
    """A job on 2024-01-02; times are HH:MM:SS. The runtime is end - start."""
    return (
        f"{jid}|{DAY}{submit}|{DAY}{start}|{DAY}{end}|COMPLETED|p|u|a"
        f"|{nodes}|{nodes}|04:00:00|normal|j{jid}|{line}"
    )


def reservations(*rows):
    """(name, start, end, nodelist) rows, times HH:MM:SS on 2024-01-02."""
    return "\n".join(
        [RESV_HEADER] + [f"{name}|{DAY}{start}|{DAY}{end}|{nodes}" for name, start, end, nodes in rows]
    ) + "\n"


def test_reservations_due_in_the_same_step_release_their_nodes_on_time(tmp_path):
    # C2. The sim checks reservations at its own steps, so on n1 the short
    # reservation ra and the one after it, rb, both start in the same step,
    # while n1 still holds ra. Before, n1 was then listed twice, and its
    # first entry's end changed in place, which broke the list's order: n2's
    # reservation (rd, ending 01:30) was released only when rb ended
    # (02:00). The job needs one node and waits for n2.
    results = run_sim(
        tmp_path,
        "NodeName=n[1-2]\nPartitionName=p Nodes=ALL\n",
        [row("1", "01:00:00", "01:30:00", "01:40:00")],
        header=HEADER,
        dumps={"resv_dump_current": reservations(
            ("ra", "01:00:10", "01:00:20", "n1"),
            ("rd", "01:00:15", "01:30:00", "n2"),
            ("rb", "01:00:20", "02:00:00", "n1"),
        )},
    )
    assert at("01:30:00") <= results.loc["1", "start"] < at("01:32:00")


def test_nodes_come_free_after_a_chain_of_overlapping_reservations(tmp_path):
    # C2. Short reservations on n1 and n2 start in the same step while the
    # node still holds the one before, then n1 gets a third (rc). All
    # three nodes are free from 02:00, so the 3-node job starts then.
    results = run_sim(
        tmp_path,
        "NodeName=n[1-3]\nPartitionName=p Nodes=ALL\n",
        [row("1", "01:00:00", "02:00:00", "02:10:00", nodes=3)],
        header=HEADER,
        dumps={"resv_dump_current": reservations(
            ("ra", "01:00:10", "01:00:20", "n1"),
            ("rd", "01:00:15", "01:30:00", "n2"),
            ("rb", "01:00:20", "01:10:00", "n1"),
            ("re", "01:00:25", "01:20:00", "n2"),
            ("rc", "01:20:00", "02:00:00", "n1"),
        )},
    )
    assert at("02:00:00") <= results.loc["1", "start"] < at("02:02:00")


def test_a_nested_reservation_returns_the_node_to_the_outer_one(tmp_path):
    # n1 is in ra from 01:00 to 04:00, with rb nested from 02:00 to 03:00.
    # A 2-node job without a reservation can't start until n1 is free of
    # both, at 04:00.
    results = run_sim(
        tmp_path,
        "NodeName=n[1-2]\nPartitionName=p Nodes=ALL\n",
        [row("1", "00:30:00", "04:00:00", "04:10:00", nodes=2)],
        header=HEADER,
        dumps={"resv_dump_current": reservations(
            ("ra", "01:00:00", "04:00:00", "n1"),
            ("rb", "02:00:00", "03:00:00", "n1"),
        )},
    )
    # The job could have started at 00:30, but not without running past
    # 01:00 on n1 (its time limit is 4 h), so it waits for 04:00.
    assert results.loc["1", "start"] >= at("04:00:00")


def test_a_qos_does_not_put_a_job_in_a_reservation(tmp_path):
    # #21: an ARCHER2 rule put every job in QOS "short" without a
    # reservation into reservation "shortqos". SLURM gives a job a
    # reservation only when it asks for one, so the job runs on n2 (n1 is
    # reserved) at its trace start.
    job = row("1", "00:30:00", "00:30:00", "01:00:00").replace("|normal|", "|short|")
    results = run_sim(
        tmp_path,
        "NodeName=n[1-2]\nPartitionName=p Nodes=ALL\n",
        [job],
        header=HEADER,
        dumps={"resv_dump_current": reservations(("shortqos", "00:00:00", "04:00:00", "n1"))},
    )
    assert results.loc["1", "qos"] == "short"
    assert results.loc["1", "reservation"] == ""
    assert results.loc["1", "start"] == at("00:30:00")


class QueuedJob:
    """A queued job for _prep_bf_q: only its ID and time limit matter."""

    def __init__(self, jid, reqtime):
        self.jid, self.reqtime = jid, reqtime


def test_bf_done_covers_a_reservation_with_no_free_blocks():
    # B4. A reservation with no free blocks has no entry in bf_max_reqtime.
    # Building bf_done used to raise KeyError there, which was only logged,
    # so bf_done kept the previous cycle's values (or was unset on the first
    # cycle). Now that reservation counts as done, and the rest is current.
    hour = timedelta(hours=1).total_seconds()
    controller = Controller.__new__(Controller)
    controller.config = SimpleNamespace(bf_max_job_test=100)
    controller.queue = SimpleNamespace(
        queue=[QueuedJob("1", timedelta(hours=1))],
        reservations={"rz": [QueuedJob("2", timedelta(hours=1))]},
    )
    controller.resv_end_times = {}
    controller.bf_max_reqtime = {"": 2 * hour}  # no "rz"
    controller.bf_done = {"": True}  # left over from the previous cycle
    controller._prep_bf_q()
    assert controller.bf_done == {"": False, "rz": True}


SUPPLEMENTARY = (
    "job_id|array_pos|reservation\n"
    "10||ra\n"
    "11|0.0|rb\n"
    "11|1.0|rc\n"
    "12||rd\n"
    "12||re\n"
)


def test_supplementary_reservations_are_keyed_like_sacct_job_ids(tmp_path):
    # DR6: array tasks are keyed "<job_id>_<array_pos>" (array_pos is
    # written as a float), plain jobs by job_id; a repeated JobID keeps its
    # first row. Before, array_pos was ignored, so no array task matched.
    path = tmp_path / "supplementary.csv"
    path.write_text(SUPPLEMENTARY)
    assert read_supplementary_reservations(path) == {
        "10": "ra", "11_0": "rb", "11_1": "rc", "12": "rd"
    }


def test_supplementary_reservations_with_numeric_job_ids(tmp_path):
    # DR6: read_csv reads an all-numeric JobID column as integers, and the
    # supplementary job_id was cast to str, so the old merge raised
    # (int64 vs object). The lookup now uses the JobID as text.
    results = run_sim(
        tmp_path,
        "NodeName=n[1-2]\nPartitionName=p Nodes=ALL\n",
        [row("10", "00:01:00", "00:01:00", "00:30:00")],
        header=HEADER,
        dumps={"supplementary_resv": SUPPLEMENTARY},
    )
    assert list(results.index) == ["10"]
