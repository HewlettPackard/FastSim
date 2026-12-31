"""End-to-end tests of the initial state at sim start (#28), on synthetic inputs."""
import pandas as pd

from sim_inputs import run_sim

TWO_NODES = "NodeName=n[1-2]\nPartitionName=p Nodes=ALL\n"
S = pd.Timestamp("2024-01-02T00:00:00")


def row(jid, submit, start, end, nodes, limit):
    """A trace row; times as HH:MM:SS on 2024-01-02, or full datetimes."""
    def t(time):
        return pd.Timestamp(time if "T" in time else f"2024-01-02T{time}").isoformat()
    return f"{jid}|{t(submit)}|{t(start)}|{t(end)}|COMPLETED|p|u|a|{nodes}|{nodes}|{limit}|normal"


# Running at sim start on one of the two nodes: started an hour before it
# with a 2-hour limit, so its limit runs out at 01:00.
RUNNING = row("run", "2024-01-01T22:00:00", "2024-01-01T23:00:00", "00:50:00", 1, "02:00:00")


def test_a_running_jobs_limit_ends_at_its_real_start_plus_its_limit(tmp_path):
    # R9 (#28): SLURM's end_time for a running job is start_time +
    # time_limit. The sim starts it at sim start - 1 s, so its end and its
    # limit's end are both 1 s early.
    results = run_sim(tmp_path, TWO_NODES, [RUNNING])
    run = results.loc["run"]
    assert run.start == S - pd.Timedelta(seconds=1)
    assert run.end == pd.Timestamp("2024-01-02T00:49:59")
    assert run.reqtime == pd.Timedelta(hours=1)
    assert run.endlimit == pd.Timestamp("2024-01-02T00:59:59")


def test_a_job_past_its_limit_at_sim_start_still_runs_to_its_trace_end(tmp_path):
    # Its limit ran out before sim start (an hour's limit, two hours run):
    # the remaining limit is negative and it still runs its trace runtime.
    over = row("over", "2024-01-01T21:00:00", "2024-01-01T22:00:00", "00:20:00", 1, "01:00:00")
    results = run_sim(tmp_path, TWO_NODES, [over])
    job = results.loc["over"]
    assert job.reqtime == pd.Timedelta(hours=-1)
    assert job.end == pd.Timestamp("2024-01-02T00:19:59")


def test_backfill_plans_a_running_jobs_nodes_free_at_its_real_limit(tmp_path):
    # R9 (#28). "wide" (2 nodes) waits for the running job's node; backfill
    # plans its start at the running job's limit, 01:00. "short" (1 node,
    # 90-minute limit) would run past 01:00 on the free node, so backfill
    # must not start it. With the running job's full limit counted from sim
    # start (02:00), short fitted before wide and was backfilled at once.
    wide = row("wide", "00:05:00", "00:50:00", "01:50:00", 2, "01:00:00")
    short = row("short", "00:10:00", "00:10:00", "00:40:00", 1, "01:30:00")
    results = run_sim(tmp_path, TWO_NODES, [RUNNING, wide, short])
    assert results.loc["wide", "start"] == results.loc["run", "end"]
    assert results.loc["short", "start"] >= results.loc["wide", "end"]


def drained(start, end, node="n2"):
    """A node event dump: node drained from start to end (full datetimes)."""
    return {"node_events_dump": (
        "NodeName|TimeStart|TimeEnd|State|Reason\n"
        f"{node}|{start}|{end}|DRAIN|test\n"
    )}


def test_a_node_down_since_before_sim_start_is_back_at_its_events_end(tmp_path):
    # R10 (#28): n2 was drained two days before sim start until 01:00 on the
    # first day. The event fires at the first step, so the running job can't
    # be placed on n2, and n2 is back at 01:00, its event's TimeEnd, when
    # "wide" (2 nodes) starts at the next scheduling pass. Counting the
    # event's whole length (49 h) from the first step kept n2 down until
    # about 01:00 two days later.
    wide = row("wide", "00:05:00", "01:00:00", "01:30:00", 2, "01:00:00")
    results = run_sim(tmp_path, TWO_NODES, [RUNNING, wide],
                      dumps=drained("2023-12-31T00:00:00", "2024-01-02T01:00:00"))
    assert results.loc["run", "assigned_nodes"] == ["n1"]
    back = pd.Timestamp("2024-01-02T01:00:00")
    assert back <= results.loc["wide", "start"] < back + pd.Timedelta(minutes=1)
