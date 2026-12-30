"""
Output records added in #25: node_changes (OUT1) and resubmit (Q8).
"""
import sys
from pathlib import Path

import pandas as pd

from controller import Controller
from job_queue import JobState
from logging_setup import setup_run_logs
from sim_inputs import run_sim, write_inputs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_placement import node_intervals, overlaps  # noqa: E402

DAY = "2024-01-02T"
FOUR_NODES = "NodeName=n[1-4]\nPartitionName=p Nodes=ALL\n"
TWO_NODES = "NodeName=n[1-2]\nPartitionName=p Nodes=ALL\n"
MAX_SUBMIT_PU_1 = (
    "Name|Priority|GrpTRES|GrpJobs|GrpSubmit|MaxTRESPU|MaxJobsPU|MaxJobs|MaxSubmitPU|MaxSubmit\n"
    "normal|0|||||||1|\n"
)


def row(jid, submit, start, end, nodes, *, alloc=None, state="COMPLETED", user="u"):
    """A job on 2024-01-02; times are HH:MM:SS. The runtime is end - start."""
    alloc = nodes if alloc is None else alloc
    return (
        f"{jid}|{DAY}{submit}|{DAY}{start}|{DAY}{end}|{state}|p|{user}|a"
        f"|{nodes}|{alloc}|04:00:00|normal"
    )


def down(node, start, end):
    return {"node_events_dump": (
        "NodeName|TimeStart|TimeEnd|State|Reason\n"
        f"{node}|{DAY}{start}|{DAY}{end}|DOWN|test\n"
    )}


def nodes_at(job, time):
    """The nodes a results row held at time, rebuilt from node_changes."""
    time = pd.Timestamp(time)
    return {node for node, held_from, held_to in
            node_intervals(job.start, job.end, job.assigned_nodes, job.node_changes)
            if held_from <= time < held_to}


def test_a_swap_is_recorded_with_the_node_removed_and_the_node_added(tmp_path):
    # A 2-node job on n1 and n2; n1 goes down while it runs and n3 is free.
    results = run_sim(tmp_path, FOUR_NODES, [row("1", "01:00:00", "01:00:00", "03:00:00", 2)],
                      dumps=down("n1", "01:30:00", "02:00:00"))
    job = results.loc["1"]
    assert job.node_changes == [("2024-01-02 01:30:00", "n1", "n3")]
    assert job.assigned_nodes == ["n2", "n3"]
    assert len(job.node_timeline) == 1  # a swap doesn't change the count
    assert nodes_at(job, f"{DAY}01:29:59") == {"n1", "n2"}
    assert nodes_at(job, f"{DAY}01:30:00") == {"n2", "n3"}
    assert overlaps(results.reset_index()) == []


def test_a_shrink_is_recorded_with_no_node_added(tmp_path):
    # Both nodes are busy, so the job shrinks to n2 and the rest of its work
    # on n1 is resubmitted as resub_1_n1.
    results = run_sim(tmp_path, TWO_NODES, [row("1", "01:00:00", "01:00:00", "03:00:00", 2)],
                      dumps=down("n1", "01:30:00", "02:00:00"))
    job = results.loc["1"]
    assert job.node_changes == [("2024-01-02 01:30:00", "n1", None)]
    assert job.assigned_nodes == ["n2"] and job.nodes == 1
    assert nodes_at(job, f"{DAY}01:15:00") == {"n1", "n2"}
    assert nodes_at(job, f"{DAY}02:59:59") == {"n2"}
    # The splinter job is a new job: it has no changes of its own.
    assert results.loc["resub_1_n1"].node_changes == []
    assert overlaps(results.reset_index()) == []


def test_an_ended_single_node_job_needs_no_change(tmp_path):
    # A 1-node job whose node goes down with no free node ends there; it ran
    # on that node until the down event, so assigned_nodes is already right.
    results = run_sim(
        tmp_path, "NodeName=n1\nPartitionName=p Nodes=ALL\n",
        [row("1", "01:00:00", "01:00:00", "03:00:00", 1)],
        dumps=down("n1", "01:30:00", "02:00:00"),
    )
    job = results.loc["1"]
    assert job.node_changes == [] and job.assigned_nodes == ["n1"]
    assert job.end == pd.Timestamp(f"{DAY}01:30:00")


def test_node_intervals_undo_changes_last_first():
    # A node swapped in and later swapped out again.
    start, end = pd.Timestamp(f"{DAY}01:00:00"), pd.Timestamp(f"{DAY}05:00:00")
    changes = [(f"{DAY}02:00:00", "n1", "n3"), (f"{DAY}03:00:00", "n3", "n4"),
               (f"{DAY}04:00:00", "n2", None)]
    intervals = sorted(node_intervals(start, end, ["n4"], changes))
    t = pd.Timestamp
    assert intervals == [
        ("n1", start, t(f"{DAY}02:00:00")),
        ("n2", start, t(f"{DAY}04:00:00")),
        ("n3", t(f"{DAY}02:00:00"), t(f"{DAY}03:00:00")),
        ("n4", t(f"{DAY}03:00:00"), end),
    ]


def two_jobs(job_2_end):
    # Job 1 starts on n1 and is swapped onto n2 at 02:00; job 2 runs on n2
    # from 01:00 until job_2_end.
    return pd.DataFrame({
        "jid": ["1", "2"],
        "start": [pd.Timestamp(f"{DAY}01:00:00"), pd.Timestamp(f"{DAY}01:00:00")],
        "end": [pd.Timestamp(f"{DAY}03:00:00"), pd.Timestamp(f"{DAY}{job_2_end}")],
        "assigned_nodes": [["n2"], ["n2"]],
        "node_changes": [[(f"{DAY}02:00:00", "n1", "n2")], []],
    })


def test_a_swap_is_not_an_overlap_once_the_changes_are_used():
    # Before #25 a check could only use the final nodes, so job 1 seemed to
    # hold n2 from 01:00, while job 2 was on it.
    df = two_jobs("01:50:00")
    assert overlaps(df) == []
    assert overlaps(df, ignore_changes=True) == [
        ("n2", "2", "1", pd.Timestamp(f"{DAY}01:00:00"), pd.Timestamp(f"{DAY}01:50:00"))
    ]


def test_a_real_overlap_is_found_with_the_changes():
    df = two_jobs("02:30:00")
    assert overlaps(df) == [
        ("n2", "2", "1", pd.Timestamp(f"{DAY}02:00:00"), pd.Timestamp(f"{DAY}02:30:00"))
    ]


def test_a_held_job_keeps_its_trace_submit_and_records_its_resubmit(tmp_path):
    # Q8: with MaxSubmitPU=1, job 2 is held at submit until job 1 ends.
    jobs = [row("1", "01:00:00", "01:00:00", "02:00:00", 2),
            row("2", "01:10:00", "01:10:00", "01:40:00", 2)]
    results = run_sim(tmp_path, FOUR_NODES, jobs, qos_dump=MAX_SUBMIT_PU_1)
    first, held = results.loc["1"], results.loc["2"]
    assert pd.isnull(first.resubmit)  # None on the job; NaT in a datetime column
    assert held.submit == held.true_submit == pd.Timestamp(f"{DAY}01:10:00")
    assert held.resubmit == first.end
    assert held.start >= held.resubmit
    assert [reason for _, reason in held.wait_history][:1] == ["QOS-SUBMIT-HOLD"]


def test_a_held_cancelled_job_counts_its_cancel_time_from_its_resubmit(tmp_path):
    # A job cancelled while pending waits cancelled_t (its trace end - submit)
    # from its latest submission, as before #25. In the trace, sacct gives a
    # job cancelled while pending Start = End. Cancelled jobs are not in the
    # results, so the Job itself is checked.
    jobs = [row("1", "01:00:00", "01:00:00", "02:00:00", 4),
            row("2", "01:10:00", "01:20:00", "01:20:00", 4, alloc=0, state="CANCELLED")]
    config = write_inputs(tmp_path, jobs, slurm_conf=FOUR_NODES, qos_dump=MAX_SUBMIT_PU_1)
    output = tmp_path / "results.pkl"
    controller = Controller(config, str(output), run_logs=setup_run_logs(output))
    held = next(job for job in controller.queue.all_jobs if job.jid == "2")
    controller.run_sim()
    assert held.state == JobState.CANCELLED
    assert held.submit == pd.Timestamp(f"{DAY}01:10:00")
    first = next(job for job in controller.job_history if job.jid == "1")
    assert held.resubmit == first.end
    assert held.cancel == held.resubmit + pd.Timedelta(minutes=10)


def test_the_new_columns_are_plain_values(tmp_path):
    results = run_sim(tmp_path, FOUR_NODES, [row("1", "01:00:00", "01:00:00", "03:00:00", 2)],
                      dumps=down("n1", "01:30:00", "02:00:00"))
    job = results.loc["1"]
    assert all(type(value) is str for value in job.node_changes[0])
    assert pd.isnull(job.resubmit)
