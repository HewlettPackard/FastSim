"""
Post-processed metrics (#26): one row per job (PP1), shrunk jobs' segments
(PP2), initial-state cohorts (PP3), the end-of-run summary (M1), held jobs'
waits (Q8'), and waits counted up to sim_end (with #29).
"""
import matplotlib

matplotlib.use("Agg")

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import plotting  # noqa: E402
import post_process as pp  # noqa: E402
from main import print_sim_result  # noqa: E402
from sim_inputs import run_sim  # noqa: E402

S, E = pd.Timestamp("2024-01-02T00:00:00"), pd.Timestamp("2024-01-03T00:00:00")
FOUR_NODES = "NodeName=n[1-4]\nPartitionName=p Nodes=ALL\n"
TWO_NODES = "NodeName=n[1-2]\nPartitionName=p Nodes=ALL\n"
MAX_SUBMIT_PU_1 = (
    "Name|Priority|GrpTRES|GrpJobs|GrpSubmit|MaxTRESPU|MaxJobsPU|MaxJobs|MaxSubmitPU|MaxSubmit\n"
    "normal|0|||||||1|\n"
)


def t(time):
    """A time on 2024-01-02 (HH:MM:SS), or a full datetime."""
    return pd.Timestamp(time if "T" in time else f"2024-01-02T{time}")


def trace(jid, submit, start, end, nodes):
    """A trace row; times as for t(). The runtime is end - start."""
    return (f"{jid}|{t(submit).isoformat()}|{t(start).isoformat()}|{t(end).isoformat()}"
            f"|COMPLETED|p|u|a|{nodes}|{nodes}|08:00:00|normal")


def down(node, start, end):
    return {"node_events_dump": (
        "NodeName|TimeStart|TimeEnd|State|Reason\n"
        f"{node}|{t(start).isoformat()}|{t(end).isoformat()}|DOWN|test\n"
    )}


def processed(results):
    """(jobs, true_jobs_df, sim_jobs_df, sim_segments_df, compare_df) for a results frame."""
    jobs = pp.prepare_jobs_df(results.reset_index(), S)
    true_jobs = pp.build_true_jobs_df(jobs, S, E)
    sim_jobs = pp.build_sim_jobs_df(jobs, S, E)
    return (jobs, true_jobs, sim_jobs, pp.build_sim_segments_df(jobs),
            pp.build_compare_df(true_jobs, sim_jobs))


def by_jid(df):
    return df.reset_index(drop=True).set_index("jid")


# --- root_jid --------------------------------------------------------------

@pytest.mark.parametrize("jid, root", [
    ("123", "123"),
    ("123_7", "123_7"),                    # an array element is its own job
    ("resub_123", "123"),                  # a one-node job ended at a down event
    ("resub_123_n4", "123"),               # the node a shrunk job lost
    ("resub_123_7_n4", "123_7"),
    ("resub_123_node_4", "123"),           # a node name with an underscore
    ("resub_123_42", "123"),               # a node name of digits only
    ("resub_resub_123_n4", "123"),         # a piece of a piece
    ("resub_999_n1", "999_n1"),            # no such job: the name without resub_
])
def test_root_jid_matches_the_jobs_that_exist(jid, root):
    # Before #26, root_jid parsed the name: resub_shrunk_123_0 gave 123_0,
    # and a node name of digits read as an array suffix.
    assert pp.root_jid(jid, {"123", "123_7"}) == root


# --- node stretches ----------------------------------------------------------

def test_node_stretches_split_at_each_change_and_join_simultaneous_ones():
    changes = [("2024-01-02 02:00:00", "n1", "n3"),
               ("2024-01-02 03:00:00", "n2", None), ("2024-01-02 03:00:00", "n3", "n4")]
    assert pp.node_stretches(t("01:00:00"), t("05:00:00"), ["n4"], changes) == [
        (t("01:00:00"), t("02:00:00"), ["n1", "n2"]),
        (t("02:00:00"), t("03:00:00"), ["n2", "n3"]),
        (t("03:00:00"), t("05:00:00"), ["n4"]),
    ]


def test_a_job_with_no_changes_or_no_time_has_one_stretch():
    assert pp.node_stretches(t("01:00:00"), t("02:00:00"), ["n2", "n1"], []) == [
        (t("01:00:00"), t("02:00:00"), ["n1", "n2"])]
    assert pp.node_stretches(t("01:00:00"), t("01:00:00"), ["n1"], []) == [
        (t("01:00:00"), t("01:00:00"), ["n1"])]


# --- one row per job, and segments (PP1, PP2) -------------------------------

def test_a_shrunk_job_is_one_job_and_its_segments_hold_its_nodes(tmp_path):
    # Two nodes, both busy: n1 goes down at 01:30 under job 1, which shrinks
    # to n2; the rest of its work on n1 is resubmitted as resub_1_n1.
    results = run_sim(tmp_path, TWO_NODES, [trace("1", "01:00:00", "01:00:00", "03:00:00", 2)],
                      dumps=down("n1", "01:30:00", "02:00:00"))
    jobs, true_jobs, sim_jobs, segments, compare = processed(results)
    resub_end = results.loc["resub_1_n1", "end"]

    assert len(true_jobs) == len(sim_jobs) == len(compare) == 1
    job = by_jid(sim_jobs).loc["1"]
    assert job.nodes == 2 and job.pieces == 2
    assert by_jid(true_jobs).loc["1"].nodes == 2  # the results' nodes is 1 after the shrink
    assert job.start == results.loc["1", "start"]
    assert job.end == max(results.loc["1", "end"], resub_end)
    assert job.wait_time == (job.start - t("01:00:00")).total_seconds()
    # Before #26 the second segment was a job of its own with a 30-minute
    # "wait" (it kept the job's submit).
    assert list(segments.jid) == ["1", "1", "resub_1_n1"]
    assert list(segments.piece) == ["job", "job", "resub"]
    assert list(segments.segment) == [0, 1, 2]
    assert [s.assigned_nodes for s in segments.itertuples()][:2] == [["n1", "n2"], ["n2"]]
    assert list(segments.nodes) == [2, 1, 1]
    # The work is kept: 2 nodes x 2 hours, in node-seconds.
    node_seconds = (segments.nodes * (segments.end - segments.start).dt.total_seconds()).sum()
    assert node_seconds == 2 * 2 * 3600
    assert set(jobs.root_jid) == {"1"}


def test_a_swap_starts_a_new_segment_with_the_same_node_count(tmp_path):
    results = run_sim(tmp_path, FOUR_NODES, [trace("1", "01:00:00", "01:00:00", "03:00:00", 2)],
                      dumps=down("n1", "01:30:00", "02:00:00"))
    _, _, sim_jobs, segments, _ = processed(results)
    assert len(sim_jobs) == 1 and by_jid(sim_jobs).loc["1"].pieces == 1
    start, end = results.loc["1", "start"], results.loc["1", "end"]
    assert [(s.start, s.end, s.assigned_nodes) for s in segments.itertuples()] == [
        (start, t("01:30:00"), ["n1", "n2"]),
        (t("01:30:00"), end, ["n2", "n3"]),
    ]


# --- cohorts (PP3) ----------------------------------------------------------

INITIAL_STATE = [
    trace("run", "2024-01-01T22:00:00", "2024-01-01T23:00:00", "02:00:00", 2),  # running at S
    trace("queued", "2024-01-01T23:30:00", "01:00:00", "02:00:00", 2),          # queued at S
    trace("win", "00:30:00", "00:40:00", "01:40:00", 2),                         # submitted in the window
]


def test_initial_state_jobs_are_found_by_submit_priority_and_get_their_real_times(tmp_path):
    results = run_sim(tmp_path, FOUR_NODES, INITIAL_STATE)
    # The simulator sees the injected submits.
    assert results.loc["run", "submit"] == S - pd.Timedelta(seconds=1)
    assert results.loc["queued", "submit"] == S + pd.Timedelta(seconds=5)
    # ...and what was left of the running job's runtime and time limit (R9, #28).
    assert results.loc["run", "runtime"] == pd.Timedelta(hours=2)
    assert results.loc["run", "reqtime"] == pd.Timedelta(hours=7)
    jobs, true_jobs, sim_jobs, segments, compare = processed(results)

    assert by_jid(jobs).cohort.to_dict() == {
        "run": "running_at_start", "queued": "queued_at_start", "win": "window"}
    for df in (true_jobs, sim_jobs, segments, compare):
        assert set(df.cohort) == {"running_at_start", "queued_at_start", "window"}

    sim = by_jid(sim_jobs)
    assert sim.loc["run", "submit"] == t("2024-01-01T22:00:00")
    assert sim.loc["run", "start"] == t("2024-01-01T23:00:00")
    assert sim.loc["run", "runtime_orig"] == pd.Timedelta(hours=3)
    assert sim.loc["run", "reqtime"] == pd.Timedelta(hours=8)
    assert sim.loc["queued", "submit"] == t("2024-01-01T23:30:00")
    true = by_jid(true_jobs)
    assert true.loc["queued", "submit"] == t("2024-01-01T23:30:00")
    assert true.loc["queued", "start"] == t("01:00:00")
    assert true.loc["run", "reqtime"] == pd.Timedelta(hours=8)

    # Waits in the window: none for the running job, from S for the queued
    # one; wait_time keeps the full wait.
    assert pd.isna(true.loc["run", "window_wait_time"])
    assert true.loc["queued", "window_wait_time"] == 3600
    assert true.loc["queued", "wait_time"] == 90 * 60
    assert sim.loc["queued", "window_wait_time"] == (sim.loc["queued", "start"] - S).total_seconds()
    assert true.loc["win", "window_wait_time"] == 600


def test_a_sim_start_that_does_not_fit_the_run_is_an_error(tmp_path):
    # Before #26 the initial-state jobs were matched to the second, and a
    # wrong --sim-start skipped the rewrite without a word.
    results = run_sim(tmp_path, FOUR_NODES, INITIAL_STATE)
    with pytest.raises(ValueError, match="use the run's own sim_start"):
        pp.prepare_jobs_df(results.reset_index(), S + pd.Timedelta(hours=1))


def test_a_resub_piece_has_its_roots_cohort(tmp_path):
    results = run_sim(tmp_path, TWO_NODES, [
        trace("1", "2024-01-01T23:00:00", "2024-01-01T23:30:00", "03:00:00", 2)],
        dumps=down("n1", "01:30:00", "02:00:00"))
    jobs = by_jid(pp.prepare_jobs_df(results.reset_index(), S))
    assert jobs.loc["resub_1_n1", "cohort"] == jobs.loc["1", "cohort"] == "running_at_start"
    segments = pp.build_sim_segments_df(jobs.reset_index())
    # The first segment starts at the job's real start, before the window.
    assert segments.start.min() == t("2024-01-01T23:30:00")


# --- waits up to sim_end (with #29) -------------------------------------------

def frame(rows):
    """A results-like frame: (jid, submit, start) per job, 1 node, 1 hour."""
    return pd.DataFrame({
        "jid": [r[0] for r in rows],
        "submit": [t(r[1]) for r in rows], "true_submit": [t(r[1]) for r in rows],
        "start": [None if r[2] is None else t(r[2]) for r in rows],
        "true_job_start": [None if r[3] is None else t(r[3]) for r in rows],
        "end": [None if r[2] is None else t(r[2]) + pd.Timedelta(hours=1) for r in rows],
        "runtime": [pd.Timedelta(hours=1)] * len(rows), "reqtime": [pd.Timedelta(hours=2)] * len(rows),
        "nodes": 1, "assigned_nodes": [["n1"]] * len(rows), "node_timeline": [[]] * len(rows),
        "node_changes": [[]] * len(rows), "submit_priority": None, "ignore_in_eval": False,
        "user": "u", "account": "a", "partition": "p", "qos": "normal", "reservation": None,
        "node_power": 0.0, "reason": None,
    })


def test_waits_are_counted_up_to_sim_end_the_same_way_for_trace_and_sim():
    df = frame([
        ("a", "10:00:00", "12:00:00", "11:00:00"),             # started in both
        ("b", "20:00:00", "2024-01-03T02:00:00", "21:00:00"),  # sim starts after E
        ("c", "22:00:00", None, "2024-01-03T05:00:00"),        # sim no start; trace after E
    ])
    jobs = pp.prepare_jobs_df(df, S)
    sim = by_jid(pp.build_sim_jobs_df(jobs, S, E))
    true = by_jid(pp.build_true_jobs_df(jobs, S, E))
    assert sim.window_wait_time.to_dict() == {"a": 7200, "b": 4 * 3600, "c": 2 * 3600}
    assert sim.started_by_end.to_dict() == {"a": True, "b": False, "c": False}
    assert true.window_wait_time.to_dict() == {"a": 3600, "b": 3600, "c": 2 * 3600}
    assert true.started_by_end.to_dict() == {"a": True, "b": True, "c": False}
    assert sim.loc["b", "wait_time"] == 6 * 3600  # the full wait is kept

    summary = pp.summarise(pp.build_true_jobs_df(jobs, S, E), pp.build_sim_jobs_df(jobs, S, E))
    window = summary.loc["window"]
    assert window.loc["sim", "jobs"] == window.loc["trace", "jobs"] == 3
    assert window.loc["sim", "not_started"] == 2 and window.loc["trace", "not_started"] == 1
    assert window.loc["sim", "mean_wait_h"] == pytest.approx(8 / 3)
    assert window.loc["trace", "median_wait_h"] == 1
    # Bounded slowdown over started jobs only: sim a is (2 h + 1 h) / 1 h.
    assert window.loc["sim", "mean_bsld_started"] == 3
    assert window.loc["trace", "mean_bsld_started"] == 2


def test_the_summary_skips_ignore_in_eval_jobs_and_gives_bounded_slowdown_a_floor():
    df = frame([("a", "10:00:00", "10:30:00", "10:30:00"), ("b", "10:00:00", "11:00:00", "11:00:00")])
    df["runtime"] = [pd.Timedelta(minutes=10), pd.Timedelta(hours=1)]
    df.loc[1, "ignore_in_eval"] = True
    summary = pp.window_summary(df, S, E, bd_threshold=pd.Timedelta(minutes=20))
    # (30 + 10 min) / max(10 min, 20 min) = 2; job b is skipped.
    assert summary.loc[("window", "sim"), "jobs"] == 1
    assert summary.loc[("window", "sim"), "mean_bsld_started"] == 2


# --- held jobs (Q8') ------------------------------------------------------------

def test_a_held_jobs_wait_counts_from_its_trace_submit(tmp_path):
    # With MaxSubmitPU=1, job 2 is held at submit until job 1 ends.
    jobs = [trace("1", "01:00:00", "01:00:00", "02:00:00", 2),
            trace("2", "01:10:00", "01:10:00", "01:40:00", 2)]
    results = run_sim(tmp_path, FOUR_NODES, jobs, qos_dump=MAX_SUBMIT_PU_1)
    held = results.loc["2"]
    assert held.resubmit > held.submit
    compare = by_jid(processed(results)[4])
    assert compare.loc["2", "sim_wait_time"] == (held.start - t("01:10:00")).total_seconds()
    assert compare.loc["2", "sim_window_wait_time"] == compare.loc["2", "sim_wait_time"]


# --- end-of-run summary (M1) ------------------------------------------------------

class _Controller:
    def __init__(self):
        self.config = type("Config", (), {
            "sim_start": "2024-01-02T00:00:00", "sim_end": "2024-01-03T00:00:00",
            "bd_threshold": pd.Timedelta(minutes=60)})()


def test_the_end_of_run_summary_covers_a_one_day_window(tmp_path, capsys):
    # Before #26 the summary kept only jobs submitted more than 2 days after
    # the start and 2 days before the last submit: none in a window of 4
    # days or less, so it printed nan.
    results = run_sim(tmp_path, FOUR_NODES, INITIAL_STATE)
    print_sim_result(_Controller(), results.reset_index())
    out = capsys.readouterr().out
    assert "nan" not in out
    lines = {line.split()[0]: line.split() for line in out.splitlines()[2:] if line.split()}
    assert lines["window"][2] == "1" and lines["queued_at_start"][2] == "1"
    assert lines["running_at_start"][2] == "1"


def test_the_end_of_run_summary_of_an_empty_run(capsys):
    # max() of an empty history raised before #26.
    print_sim_result(_Controller(), pd.DataFrame())
    summary = pp.window_summary(pd.DataFrame(), S, E)
    assert (summary.jobs == 0).all()


# --- figures -------------------------------------------------------------------------

def test_the_figures_draw_from_the_new_frames(tmp_path):
    results = run_sim(tmp_path, TWO_NODES, INITIAL_STATE[2:] + [
        trace("1", "2024-01-01T23:00:00", "2024-01-01T23:30:00", "03:00:00", 2)],
        dumps=down("n1", "01:30:00", "02:00:00"))
    results.reset_index().to_pickle(tmp_path / "r.pkl")
    out_dir = pp.run(S, E, tmp_path / "r.pkl", out_root=tmp_path / "processed")
    (tmp_path / "figures").mkdir()
    plotting.run_all_plots(*plotting.load_pickled_results(out_dir), S, E, tmp_path / "figures")
    assert any((tmp_path / "figures").iterdir())


def test_node_use_joins_segments_across_swaps_and_the_queue_has_each_piece(tmp_path):
    # Five nodes: job 1 (n1, n2) is swapped onto the free n5 when n1 goes
    # down at 01:30; job 2 (n3, n4) shrinks when n4 goes down at 02:00 with
    # no free node, and the rest of its work on n4 is queued as resub_2_n4.
    results = run_sim(tmp_path, "NodeName=n[1-5]\nPartitionName=p Nodes=ALL\n", [
        trace("1", "01:00:00", "01:00:00", "03:00:00", 2),
        trace("2", "01:00:00", "01:00:00", "03:00:00", 2)],
        dumps={"node_events_dump": (
            "NodeName|TimeStart|TimeEnd|State|Reason\n"
            f"n1|{t('01:30:00').isoformat()}|{t('05:00:00').isoformat()}|DOWN|test\n"
            f"n4|{t('02:00:00').isoformat()}|{t('05:00:00').isoformat()}|DOWN|test\n")})
    _, _, sim_jobs, segments, _ = processed(results)
    spans = plotting._node_count_spans(segments)
    # One span per constant node count: job 1's swap is not a node-use event.
    counts = {jid: list(group.nodes) for jid, group in spans.groupby("jid")}
    assert counts["1"] == [2] and counts["2"] == [2, 1] and len(segments) > len(spans)
    queue = by_jid(plotting._queue_entries(segments, sim_jobs))
    assert sorted(queue.index) == ["1", "2", "resub_2_n4"]
    assert queue.loc["2", "nodes"] == 2 and queue.loc["2", "runtime_orig"] == pd.Timedelta(hours=2)
    assert queue.loc["resub_2_n4", "submit"] == results.loc["resub_2_n4", "submit"]


def test_a_job_not_started_by_sim_end_is_on_the_queue_until_the_end(tmp_path):
    # Job 1 holds both nodes past sim_end, so job 2 never starts (#29). It
    # has no segment, but it waited on the sim's queue from its submit.
    results = run_sim(tmp_path, TWO_NODES, [
        trace("1", "01:00:00", "01:00:00", "2024-01-03T02:00:00", 2),
        trace("2", "01:10:00", "01:10:00", "02:10:00", 2)])
    assert pd.isna(results.loc["2", "start"])
    _, _, sim_jobs, segments, _ = processed(results)
    assert "2" not in set(segments.jid)
    queue = by_jid(plotting._queue_entries(segments, sim_jobs))
    assert sorted(queue.index) == ["1", "2"]
    assert queue.loc["2", "submit"] == t("01:10:00") and pd.isna(queue.loc["2", "start"])
    assert queue.loc["2", "nodes"] == 2 and queue.loc["2", "runtime"] == pd.Timedelta(hours=1)
