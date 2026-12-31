"""
The standard delta report (scripts/delta_report.py, #27): rows matched by
uniq_id, start moves, waits, window metrics and multi-rack placements.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

from partition import Node, node_rack
from sim_inputs import job, run_sim

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import delta_report as dr  # noqa: E402

# Two racks of two nodes (node_rack takes the first 5 characters).
TWO_RACKS = "NodeName=r0001n[1-2],r0002n[1-2]\nPartitionName=p Nodes=ALL\n"
SIM_START, SIM_END = "2024-01-02T00:00:00", "2024-01-03T00:00:00"


def three_node_job(jid, submit_minute):
    """A 3-node job: it can't fit in one rack, so it spans two."""
    return job(jid, submit_minute).replace("|2|2|", "|3|3|")


@pytest.fixture
def base(tmp_path):
    """A small run: two 2-node jobs and one 3-node job."""
    results = run_sim(tmp_path, TWO_RACKS, [job("1", 0), job("2", 1), three_node_job("3", 2)])
    return results.reset_index()


def candidate_of(base):
    """The baseline with job 2 starting 90 s later, job 1 gone and a resub_ row added."""
    cand = base.copy()
    two = cand["jid"] == "2"
    cand.loc[two, "start"] += pd.Timedelta(seconds=90)
    cand = cand[cand["jid"] != "1"]
    resub = cand[cand["jid"] == "3"].copy()
    resub["jid"] = "resub_3_1"
    resub["uniq_id"] = "resub-uid"
    return pd.concat([cand, resub], ignore_index=True)


def indexed(df):
    return dr._by_uniq_id(df)


def test_node_rack_is_the_rule_the_simulator_uses():
    node = Node("r0012n05", 1, [], [], [])
    assert node.rack == node_rack("r0012n05") == "r0012"


def test_a_run_against_itself_has_no_delta(base, tmp_path):
    b = indexed(base)
    assert dr.start_changes(b, b)["changed"] == 0
    counts = dr.row_counts(b, b)
    assert (counts[["added", "removed"]] == 0).all().all()
    assert counts.loc["all", "baseline"] == 3
    path = tmp_path / "base.pkl"
    base.to_pickle(path)
    text = dr.report(path, path, SIM_START, SIM_END)
    assert "started at a different time: 0 (0 earlier, 0 later)" in text


def test_rows_matched_by_uniq_id(base):
    counts = dr.row_counts(indexed(base), indexed(candidate_of(base)))
    assert counts.loc["original"].to_dict() == {"baseline": 3, "candidate": 2, "added": 0, "removed": 1}
    assert counts.loc["resub_*"].to_dict() == {"baseline": 0, "candidate": 1, "added": 1, "removed": 0}
    assert counts.loc["all"].to_dict() == {"baseline": 3, "candidate": 3, "added": 1, "removed": 1}


def test_start_moves(base):
    s = dr.start_changes(indexed(base), indexed(candidate_of(base)))
    assert (s["matched"], s["changed"], s["earlier"], s["later"]) == (2, 1, 0, 1)
    assert s["median_move"] == s["max_move"] == pd.Timedelta(seconds=90)


def test_wait_is_start_minus_submit_per_row_set(base):
    waits = dr.wait_stats(indexed(base))
    expected = (base["start"] - base["submit"]).dt.total_seconds() / 3600
    assert waits.loc["original", "rows"] == 3
    assert waits.loc["original", "mean_h"] == pytest.approx(expected.mean())
    cand = dr.wait_stats(indexed(candidate_of(base)))
    assert cand.loc["original", "rows"] == 2 and cand.loc["all", "rows"] == 3


def test_multi_rack_counts_first_placement(base):
    # Job 1 starts in rack r0001, job 2 in r0002; job 3 needs 3 nodes, so spans both.
    assert dr.multi_rack(indexed(base)) == (1, 3)
    # A job swapped into a second rack after it started still started in one.
    swapped = base.copy()
    i = swapped.index[swapped["jid"] == "1"][0]
    assert sorted(swapped.at[i, "assigned_nodes"]) == ["r0001n1", "r0001n2"]
    swapped.at[i, "assigned_nodes"] = ["r0001n1", "r0002n2"]
    swapped.at[i, "node_changes"] = [(swapped.at[i, "start"], "r0001n2", "r0002n2")]
    assert dr.multi_rack(indexed(swapped)) == (1, 3)
    # Without the change record, the same nodes count as a multi-rack start.
    swapped.at[i, "node_changes"] = []
    assert dr.multi_rack(indexed(swapped)) == (2, 3)


def test_window_metrics_are_the_simulator_side_of_the_summary(base):
    w = dr.window_metrics(indexed(base), SIM_START, SIM_END)
    # Job 1 is submitted at sim_start, so it is queued at start.
    assert w.loc["window", "jobs"] == 2
    assert w.loc["queued_at_start", "jobs"] == 1
    assert w.loc["window", "not_started"] == 0


def test_report_prints_every_section(base, tmp_path):
    base_path, cand_path = tmp_path / "base.pkl", tmp_path / "cand.pkl"
    base.to_pickle(base_path)
    candidate_of(base).to_pickle(cand_path)
    text = dr.report(base_path, cand_path, SIM_START, SIM_END)
    for heading in ("Rows (matched by uniq_id)", "Starts", "Wait (start - submit",
                    "Window metrics", "Multi-rack placements"):
        assert heading in text
    assert "started at a different time: 1 (0 earlier, 1 later)" in text
    assert "max 0:01:30" in text


def test_duplicate_uniq_id_is_an_error(base):
    with pytest.raises(ValueError, match="uniq_id"):
        dr._by_uniq_id(pd.concat([base, base.iloc[[0]]]))
