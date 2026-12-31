"""
When jobs waiting on a dependency are released (#62).

Each scenario pins when a dependent job starts, relative to the event in
the run that releases it: each dependency type, AND and OR lists, cancels
and rejects, singletons, and the order of releases within a step. The
queue re-tests every waiting job every step, as SLURM re-tests every
pending job on each scheduling pass; any change to how it does so must
keep these passing (see dev/202612302339-dependency-recheck-measured.md).
"""
import pandas as pd

from job_queue import Queue
from sim_inputs import JOB_HEADER, run_sim

HEADER = JOB_HEADER + "|JobName|SubmitLine"
FOUR_NODES = "NodeName=n[1-4]\nPartitionName=p Nodes=ALL\n"
THREE_NODES = "NodeName=n[1-3]\nPartitionName=p Nodes=ALL\n"


def row(jid, submit, end, *, start=None, nodes=1, name="x", user="u", qos="normal",
        dependency=None, cancelled=False, reservation=None):
    """
    A trace row on 2024-01-02; times are HH:MM. The runtime is end - start
    (start defaults to submit). A cancelled row is a job cancelled while
    pending: it waits from submit to end, then is cancelled (no nodes
    allocated, Start = End). A cancelled job that gets nodes before its
    cancel time is cancelled then ("cancel early", in both schedulers).
    """
    day = "2024-01-02T"
    start = submit if start is None else start
    options = "".join([
        f" --dependency={dependency}" if dependency else "",
        f" --reservation={reservation}" if reservation else "",
    ])
    line = f"sbatch{options} job.sh"
    if cancelled:
        return (f"{jid}|{day}{submit}:00|{day}{end}:00|{day}{end}:00|CANCELLED|p|{user}|a"
                f"|{nodes}|0|04:00:00|{qos}|{name}|{line}")
    return (f"{jid}|{day}{submit}:00|{day}{start}:00|{day}{end}:00|COMPLETED|p|{user}|a"
            f"|{nodes}|{nodes}|04:00:00|{qos}|{name}|{line}")


def at(hhmm):
    return pd.Timestamp(f"2024-01-02T{hhmm}:00")


def soon_after(start, event):
    """
    Whether a job started at the event or on a scheduler pass shortly after
    it (within 5 minutes), rather than at some later event.
    """
    return event <= start < event + pd.Timedelta(minutes=5)


def run(tmp_path, jobs, slurm_conf=FOUR_NODES, **kwargs):
    return run_sim(tmp_path, slurm_conf, jobs, header=HEADER, **kwargs)


# --- Each dependency type ---------------------------------------------------------

def test_after_is_released_when_the_job_starts(tmp_path):
    # Job 2 waits on job 1, which is submitted later; "after" only needs it
    # to start.
    r = run(tmp_path, [
        row("1", "00:10", "02:00", name="a"),
        row("2", "00:01", "01:00", dependency="after:1"),
    ])
    assert soon_after(r.start["2"], r.start["1"])
    assert r.start["2"] < r.end["1"]


def test_afterany_and_afterok_are_released_when_the_job_ends(tmp_path):
    r = run(tmp_path, [
        row("1", "00:01", "01:00", name="a"),
        row("2", "00:02", "01:00", dependency="afterany:1"),
        row("3", "00:02", "01:00", dependency="afterok:1"),
    ])
    assert soon_after(r.start["2"], r.end["1"])
    assert soon_after(r.start["3"], r.end["1"])


def test_an_and_list_is_released_by_the_last_job_it_waits_on(tmp_path):
    # Two job IDs in one condition and two conditions: every one counts.
    # Job 3 ends last; job 5 only needs job 3 to start.
    r = run(tmp_path, [
        row("1", "00:01", "01:00", name="a"),
        row("2", "00:01", "02:00", name="b"),
        row("3", "00:01", "03:00", name="c", nodes=2),
        row("4", "00:02", "01:00", dependency="afterok:1:2,afterany:3"),
        row("5", "00:02", "01:00", dependency="afterok:1,after:3"),
    ])
    assert r.end["1"] < r.end["2"] < r.end["3"]
    assert soon_after(r.start["4"], r.end["3"])
    assert soon_after(r.start["5"], max(r.end["1"], r.start["3"]))


def test_an_or_list_is_released_by_the_first_job_it_waits_on(tmp_path):
    r = run(tmp_path, [
        row("1", "00:01", "03:00", name="a"),
        row("2", "00:01", "01:00", name="b"),
        row("3", "00:02", "01:00", dependency="afterok:1?afterok:2"),
    ])
    assert soon_after(r.start["3"], r.end["2"])
    assert r.start["3"] < r.end["1"]


def test_a_cancelled_job_releases_jobs_that_wait_on_it(tmp_path):
    # Job 1 needs all four nodes while job 9 holds one, so it stays pending
    # until it is cancelled at 01:00.
    r = run(tmp_path, [
        row("9", "00:01", "03:00", name="y"),
        row("1", "00:02", "01:00", name="a", nodes=4, cancelled=True),
        row("2", "00:03", "01:00", dependency="afterany:1"),
    ])
    assert set(r.index) == {"9", "2"}
    assert soon_after(r.start["2"], at("01:00"))


def test_a_job_the_main_scheduler_cancels_early_releases_jobs_that_wait_on_it(tmp_path):
    # Job 2 waits on job 1, submitted later. Job 1 is cancelled at 03:00 in
    # the trace, but the main scheduler finds it nodes at once and cancels
    # it then.
    r = run(tmp_path, [
        row("2", "00:01", "01:00", dependency="afterany:1"),
        row("1", "00:10", "03:00", name="a", cancelled=True),
        row("3", "03:00", "03:30", name="b"),  # keeps the run going (L6)
    ])
    assert set(r.index) == {"2", "3"}
    assert soon_after(r.start["2"], at("00:10"))


def test_a_job_a_reservation_scheduler_cancels_early_releases_jobs_that_wait_on_it(tmp_path):
    # As above, in reservation r (n1-n2, all day).
    r = run(tmp_path, [
        row("2", "00:01", "01:00", dependency="afterany:1"),
        row("1", "00:10", "03:00", name="a", cancelled=True, reservation="r"),
        row("3", "03:00", "03:30", name="b"),  # keeps the run going (L6)
    ], dumps={"resv_dump_current": (
        "RESV_NAME|START_TIME|END_TIME|NODELIST\n"
        "r|2024-01-02T00:00:00|2024-01-03T00:00:00|n[1-2]\n"
    )})
    assert set(r.index) == {"2", "3"}
    assert soon_after(r.start["2"], at("00:10"))


def test_a_job_cancelled_while_waiting_on_a_dependency_is_never_released(tmp_path):
    # Job 2 waits on job 1 and is cancelled at 01:00, before job 1 ends.
    r = run(tmp_path, [
        row("1", "00:01", "02:00", name="a"),
        row("2", "00:02", "01:00", dependency="afterany:1", cancelled=True),
        row("3", "00:03", "01:00", name="b", dependency="afterany:1"),
    ])
    assert set(r.index) == {"1", "3"}
    assert soon_after(r.start["3"], r.end["1"])


def test_a_job_cancelled_in_the_step_the_job_it_waits_on_is_cancelled_is_never_released(
        tmp_path):
    # Job 1 (4 nodes, pending behind job 9) and job 2, which waits on it,
    # are both cancelled at 01:00. Job 1 goes first, which marks job 2 for
    # re-test; job 2 is then cancelled before the next check.
    r = run(tmp_path, [
        row("9", "00:01", "03:00", name="y"),
        row("1", "00:02", "01:00", name="a", nodes=4, cancelled=True),
        row("2", "00:03", "01:00", dependency="afterany:1", cancelled=True),
    ])
    assert set(r.index) == {"9"}


def test_a_job_rejected_after_its_dependents_were_submitted_releases_them(tmp_path):
    # Job 1 waits on job 2, which is submitted later and rejected at
    # submit (its association may not run jobs).
    assocs_dump = (
        "User|Account|ParentName|Partition|Shares|MaxJobs|MaxSubmit\n"
        "|a|root||1||\n"
        "u|a|||1||\n"
        "z|a|||1|0|\n"
    )
    r = run(tmp_path, [
        row("1", "00:01", "01:00", dependency="afterok:2"),
        row("2", "00:30", "01:00", name="a", user="z"),
        # Keeps the run going past the reject: the main loop stops when
        # nothing is left to submit, queued or running, before the next
        # step would release job 1 (#62's note).
        row("3", "03:00", "03:30", name="b"),
    ], assocs_dump=assocs_dump)
    assert set(r.index) == {"1", "3"}
    assert soon_after(r.start["1"], at("00:30"))


# --- singleton --------------------------------------------------------------------

def test_a_singleton_waits_for_a_running_job_with_its_name(tmp_path):
    r = run(tmp_path, [
        row("1", "00:01", "01:00"),
        row("2", "00:02", "01:00", dependency="singleton"),
        row("3", "00:02", "01:00", name="other", dependency="singleton"),
    ])
    assert soon_after(r.start["2"], r.end["1"])
    assert r.start["3"] < r.end["1"]


def test_a_singleton_waits_for_an_earlier_pending_job_until_it_ends(tmp_path):
    # Job 1 (4 nodes) is pending until job 9 ends, then runs; it blocks
    # the singleton while pending and while running.
    r = run(tmp_path, [
        row("9", "00:01", "01:00", name="y", nodes=4),
        row("1", "00:02", "01:00", nodes=4),
        row("2", "00:03", "01:00", dependency="singleton"),
    ])
    assert soon_after(r.start["1"], r.end["9"])
    assert soon_after(r.start["2"], r.end["1"])


def test_a_singleton_is_released_when_an_earlier_pending_job_is_cancelled(tmp_path):
    # Job 1 (4 nodes) can't start while job 9 holds three nodes, and is
    # cancelled at 01:00; the singleton fits on the fourth node.
    r = run(tmp_path, [
        row("9", "00:01", "03:00", name="y", nodes=3),
        row("1", "00:02", "01:00", nodes=4, cancelled=True),
        row("2", "00:03", "01:00", dependency="singleton"),
    ])
    assert set(r.index) == {"9", "2"}
    assert soon_after(r.start["2"], at("01:00"))
    assert r.start["2"] < r.end["9"]


def test_a_job_leaving_a_qos_submit_hold_blocks_only_later_singletons(tmp_path):
    # QOS "lim" allows one submitted job per user. Job 2 ("x") is held from
    # 00:02 until job 1 ends, then resubmitted and run.
    # - Job 3 (singleton, 00:03): job 2 is held, so not pending, and does
    #   not block it.
    # - Job 4 (singleton, 02:30): job 2 is running, so it waits for it.
    qos_dump = (
        "Name|Priority|GrpTRES|GrpJobs|GrpSubmit|MaxTRESPU|MaxJobsPU|MaxJobs|MaxSubmitPU|MaxSubmit\n"
        "normal|0||||||||\n"
        "lim|0|||||||1|\n"
    )
    r = run(tmp_path, [
        row("1", "00:01", "02:00", name="y", qos="lim"),
        row("2", "00:02", "03:00", start="02:00", qos="lim"),
        row("3", "00:03", "00:30", dependency="singleton"),
        row("4", "02:30", "03:30", dependency="singleton"),
    ], qos_dump=qos_dump)
    assert r.start["3"] == at("00:03")
    assert soon_after(r.start["2"], r.end["1"])
    assert r.start["2"] < at("02:30") < r.end["2"]
    assert soon_after(r.start["4"], r.end["2"])


def test_an_or_list_with_singleton_is_released_by_either_part(tmp_path):
    # Job 3 waits on job 1 (the long one) or for no other "x" job to run;
    # job 2 ("x") ends first, which frees the singleton part.
    r = run(tmp_path, [
        row("1", "00:01", "03:00", name="a"),
        row("2", "00:01", "01:00"),
        row("3", "00:02", "01:00", dependency="afterok:1?singleton"),
    ])
    assert soon_after(r.start["3"], r.end["2"])
    assert r.start["3"] < r.end["1"]


def test_the_rest_of_a_shrunk_singleton_waits_for_its_parent(tmp_path):
    # Job 1 (2 nodes, singleton) shrinks when n1 goes down at 01:30 with no
    # node free to swap in. resub_1_n1 carries the rest of n1's work and
    # shares job 1's dependency, so as a singleton it waits for job 1 (same
    # user and name, running) to end, though job 9 frees n3 well before.
    r = run(tmp_path, [
        row("1", "01:00", "03:00", nodes=2, dependency="singleton"),
        row("9", "01:00", "01:45", name="y"),
    ], slurm_conf=THREE_NODES, dumps={"node_events_dump": (
        "NodeName|TimeStart|TimeEnd|State|Reason\n"
        "n1|2024-01-02T01:30:00|2024-01-02T05:00:00|DOWN|test\n"
    )})
    assert set(r.index) == {"1", "9", "resub_1_n1"}
    assert r.end["9"] < at("02:00")
    assert soon_after(r.start["resub_1_n1"], r.end["1"])


# --- Release order ----------------------------------------------------------------

def test_jobs_released_in_one_step_are_enqueued_in_the_order_they_started_waiting(
        tmp_path, monkeypatch):
    # Jobs 4, 2 and 3 (submitted in that order) wait on job 1 and are all
    # released when it ends. They go to the queue in the order they started
    # waiting, not in job ID order.
    enqueued = []
    enqueue = Queue._enqueue

    def record(self, job):
        enqueued.append(job.jid)
        enqueue(self, job)

    monkeypatch.setattr(Queue, "_enqueue", record)
    run(tmp_path, [
        row("1", "00:01", "01:00", name="a"),
        row("4", "00:02", "01:00", dependency="afterok:1"),
        row("2", "00:03", "01:00", dependency="afterok:1"),
        row("3", "00:04", "01:00", dependency="afterok:1"),
    ])
    assert enqueued == ["1", "4", "2", "3"]
