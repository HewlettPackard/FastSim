"""Tests for the wait-over-time helpers (scheduler/plotting.py)."""
import pandas as pd
import pytest

from plotting import _hours_to_datetime, _ymax_in_range, compute_wait_event_df

SIM_START, SIM_END = pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")


def jobs(unit):
    # Two 1-node jobs, queued 01:00-04:00 and 02:00-05:00.
    df = pd.DataFrame({
        "submit": pd.to_datetime(["2024-01-02 01:00", "2024-01-02 02:00"]),
        "start": pd.to_datetime(["2024-01-02 04:00", "2024-01-02 05:00"]),
        "nodes": [1, 1],
    })
    df["submit"] = df["submit"].astype(f"datetime64[{unit}]")
    df["start"] = df["start"].astype(f"datetime64[{unit}]")
    return df


@pytest.mark.parametrize("unit", ["ns", "us", "s"])
def test_wait_events_do_not_depend_on_the_datetime_unit(unit):
    # PL1 (#17): results written under pandas 3 hold datetime64[us]. The
    # helpers assumed nanoseconds, so every event landed in January 1970,
    # outside the sim window, and the waits came out 1000x too small.
    events = compute_wait_event_df(jobs(unit))
    assert list(_hours_to_datetime(events.time)) == list(pd.to_datetime([
        "2024-01-02 01:00", "2024-01-02 02:00", "2024-01-02 04:00", "2024-01-02 05:00",
    ]))
    # The mean time already waited by the jobs in the queue: at 02:00 (before
    # job 2 counts) job 1 has waited 1 h; at 04:00 (after job 1 leaves) job 2
    # has waited 2 h. The queue is empty before 01:00 and after 05:00.
    waits = events.avg_wait.tolist()
    assert pd.isna(waits[0]) and waits[1:3] == [1.0, 2.0] and pd.isna(waits[3])
    assert _ymax_in_range(events, SIM_START, SIM_END) == 2.0


def test_hours_round_trip():
    t = pd.Series(pd.to_datetime(["2024-09-01 00:00:01", "2024-09-03 13:45:00"]))
    hours = t.dt.as_unit("s").astype("int64") / 3600
    assert list(_hours_to_datetime(hours)) == list(t)


def test_wait_events_count_each_node_of_a_job():
    # PL2 (#24): a job counts once per node. Job a (2 nodes) waits 01-05,
    # b 02-06, c 03-04. At 03:00 the queue holds a twice and b: mean
    # submit 01:20, so the mean wait is 1h40 (1.5 h if a counted once).
    # The index repeats a label, which a label-based repeat would get wrong.
    df = pd.DataFrame({
        "submit": pd.to_datetime(["2024-01-02 01:00", "2024-01-02 02:00", "2024-01-02 03:00"]),
        "start": pd.to_datetime(["2024-01-02 05:00", "2024-01-02 06:00", "2024-01-02 04:00"]),
        "nodes": [2, 1, 1],
    }, index=[7, 7, 8])
    events = compute_wait_event_df(df)
    wait = dict(zip(_hours_to_datetime(events.time), events.avg_wait))
    assert wait[pd.Timestamp("2024-01-02 03:00")] == pytest.approx(5 / 3)
    assert wait[pd.Timestamp("2024-01-02 04:00")] == pytest.approx(4 - 4 / 3)


def test_a_job_that_never_started_waits_to_the_end_of_the_curve():
    # #29: the run stops at sim_end, so a job can have no start. Job a waits
    # 01:00-04:00; job b, submitted at 02:00, never starts. At 04:00 only b
    # is left, having waited 2 h; nothing leaves the queue after that.
    df = pd.DataFrame({
        "submit": pd.to_datetime(["2024-01-02 01:00", "2024-01-02 02:00"]),
        "start": pd.to_datetime(["2024-01-02 04:00", None]),
        "nodes": [1, 1],
    })
    events = compute_wait_event_df(df)
    assert list(_hours_to_datetime(events.time)) == list(pd.to_datetime([
        "2024-01-02 01:00", "2024-01-02 02:00", "2024-01-02 04:00",
    ]))
    waits = events.avg_wait.tolist()
    assert pd.isna(waits[0]) and waits[1:] == [1.0, 2.0]
