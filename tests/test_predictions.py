"""
Job predictions are the power plug-in's own input (#60): the core no longer
reads them, every job records the trace job it carries (trace_jid), and
predicted power over time comes from post-processing.
"""
import math

import pandas as pd
import pytest

import post_process as pp
from config import get_config
from controller import Controller
from logging_setup import setup_run_logs
from sim_inputs import run_sim, write_inputs

S = pd.Timestamp("2024-01-02T00:00:00")
ONE_NODE = "NodeName=n1\nPartitionName=p Nodes=ALL\n"
TWO_NODES = "NodeName=n[1-2]\nPartitionName=p Nodes=ALL\n"


def trace(jid, submit, start, end, nodes):
    """A trace row on 2024-01-02; times are HH:MM:SS. The runtime is end - start."""
    return (f"{jid}|2024-01-02T{submit}|2024-01-02T{start}|2024-01-02T{end}"
            f"|COMPLETED|p|u|a|{nodes}|{nodes}|08:00:00|normal")


def down(*events):
    """Node events: (node, start, end) on 2024-01-02."""
    return {"node_events_dump": "NodeName|TimeStart|TimeEnd|State|Reason\n" + "".join(
        f"{node}|2024-01-02T{start}|2024-01-02T{end}|DOWN|test\n" for node, start, end in events)}


# --- The core no longer reads predictions --------------------------------------

@pytest.mark.parametrize("key", ["predicted_power", "predicted_runtime"])
def test_the_old_prediction_keys_are_rejected(tmp_path, key):
    path = write_inputs(tmp_path, [], extra_yaml=f'{key}: "power_data/{key}.pkl"\n')
    with pytest.raises(ValueError, match=rf"no longer read: {key} \(.*PrioritySiteFactorParameters"):
        get_config(path)


def test_results_and_the_power_log_carry_no_predictions(tmp_path):
    config = write_inputs(tmp_path, [trace("1", "01:00:00", "01:00:00", "02:00:00", 1)],
                          slurm_conf=ONE_NODE)
    output = tmp_path / "results.pkl"
    run_logs = setup_run_logs(output)
    controller = Controller(config, str(output), run_logs=run_logs)
    controller.run_sim()
    controller._power_log_file.close()

    assert not hasattr(controller.job_history[0], "predicted_power")
    assert not hasattr(controller.job_history[0], "predicted_runtime")
    assert not hasattr(controller, "predicted_power_usage")
    log = pd.read_csv(run_logs.power_log_fp)
    assert list(log.columns) == ["time", "power_usage"]


# --- trace_jid -------------------------------------------------------------------

def test_every_job_records_the_trace_job_it_carries(tmp_path):
    # Job 1 (2 nodes, both busy) shrinks when n1 goes down: resub_1_n1
    # carries the rest of its work on n1.
    (tmp_path / "shrink").mkdir()
    shrunk = run_sim(tmp_path / "shrink", TWO_NODES, [trace("1", "01:00:00", "01:00:00", "03:00:00", 2)],
                     dumps=down(("n1", "01:30:00", "02:00:00")))
    # On one node, job 2 is ended when n1 goes down and resubmitted as
    # resub_2, which is ended in turn the next time: resub_resub_2.
    (tmp_path / "ended").mkdir()
    ended = run_sim(tmp_path / "ended", ONE_NODE, [trace("2", "04:00:00", "04:00:00", "08:00:00", 1)],
                    dumps=down(("n1", "04:30:00", "05:00:00"), ("n1", "06:00:00", "06:30:00")))

    assert dict(shrunk.trace_jid) == {"1": "1", "resub_1_n1": "1"}
    assert dict(ended.trace_jid) == {"2": "2", "resub_2": "2", "resub_resub_2": "2"}
    # Post-processing takes it as the root, which the names gave before
    for results in (shrunk, ended):
        jobs = pp.prepare_jobs_df(results.reset_index(), S)
        roots = set(results.index[~results.index.str.startswith("resub_")])
        assert list(jobs.root_jid) == [pp.root_jid(jid, roots) for jid in results.index]


def test_post_processing_still_reads_results_from_before_trace_jid(tmp_path):
    results = run_sim(tmp_path, TWO_NODES, [trace("1", "01:00:00", "01:00:00", "03:00:00", 2)],
                      dumps=down(("n1", "01:30:00", "02:00:00")))
    old = results.reset_index().drop(columns="trace_jid")
    assert list(pp.prepare_jobs_df(old, S).root_jid) == ["1", "1"]


def test_the_power_plugin_gives_a_split_off_job_its_original_jobs_prediction(tmp_path):
    # The plug-in looks jobs up by trace_jid: resub_1_n1's site factor is
    # job 1's (400 W of 800: 500 of 1000 points before boost_start; not the
    # 600 W fallback, so a failed lookup shows).
    pd.DataFrame({"job_array_id": ["1"], "predicted_power": [400.0]}).to_pickle(tmp_path / "power.pkl")
    pd.DataFrame({"job_array_id": ["1"], "predicted_runtime": [7200.0]}).to_pickle(tmp_path / "runtime.pkl")
    results = run_sim(
        tmp_path, TWO_NODES, [trace("1", "01:00:00", "01:00:00", "03:00:00", 2)],
        dumps=down(("n1", "01:30:00", "02:00:00")),
        extra_yaml=(
            "PrioritySiteFactorPlugin: plugins/power_site_factor.py\n"
            "PrioritySiteFactorParameters:\n"
            f'  predicted_power: "{tmp_path}/power.pkl"\n'
            f'  predicted_runtime: "{tmp_path}/runtime.pkl"\n'
            "  max_points: 1000\n  p_min: 0\n  p_max: 800\n  alpha: 2\n"
            "  boost_start: 5\n  boost_end: 15\n"
        ),
    )
    assert math.isclose(results.loc["resub_1_n1", "site_factor"], 500)
    assert math.isclose(results.loc["1", "site_factor"], 500)


# --- Predicted power over time -----------------------------------------------------

def test_predicted_power_over_time_follows_the_segments(tmp_path):
    # Job 1 (2 nodes, 500 W predicted) shrinks at 01:30 and its lost node's
    # work runs as resub_1_n1 once n1 is back. Job 2 has no prediction: it is
    # left out and counted.
    results = run_sim(
        tmp_path, TWO_NODES,
        [trace("1", "01:00:00", "01:00:00", "03:00:00", 2),
         trace("2", "05:00:00", "05:00:00", "06:00:00", 1)],
        dumps=down(("n1", "01:30:00", "02:00:00")),
    ).reset_index()
    segments = pp.build_sim_segments_df(pp.prepare_jobs_df(results, S))
    predicted, missing = pp.build_predicted_power_df(segments, pd.Series({"1": 500.0}))
    assert missing == 1

    r = results.set_index("jid")
    shrink = pd.Timestamp("2024-01-02T01:30:00")
    expected = {  # MW from each time on
        r.loc["1", "start"]: 1000e-6,
        shrink: 500e-6,
        r.loc["resub_1_n1", "start"]: 1000e-6,
        r.loc["1", "end"]: 500e-6,
        r.loc["resub_1_n1", "end"]: 0.0,
    }
    assert list(predicted.time) == sorted(expected)
    assert predicted.predicted_power_usage.to_numpy() == pytest.approx(
        [expected[time] for time in sorted(expected)], abs=1e-12)


def test_post_processing_writes_predicted_power_only_when_given_the_file(tmp_path, capsys):
    results = run_sim(tmp_path, ONE_NODE, [trace("1", "01:00:00", "01:00:00", "02:00:00", 1)])
    results.reset_index().to_pickle(tmp_path / "r.pkl")
    pd.DataFrame({"job_array_id": ["1"], "predicted_power": [400.0]}).to_pickle(tmp_path / "power.pkl")
    args = ["--sim-start", "2024-01-02T00:00:00", "--sim-end", "2024-01-03T00:00:00",
            "--results-fp", str(tmp_path / "r.pkl")]

    pp.main(args + ["--out-root", str(tmp_path / "without")])
    (out,) = (tmp_path / "without").iterdir()
    assert not (out / "sim_predicted_power.csv").exists()

    pp.main(args + ["--out-root", str(tmp_path / "with"), "--predicted-power", str(tmp_path / "power.pkl")])
    (out,) = (tmp_path / "with").iterdir()
    predicted = pd.read_csv(out / "sim_predicted_power.csv")
    assert list(predicted.predicted_power_usage) == pytest.approx([400e-6, 0.0])
    assert "0 jobs without a predicted power left out" in capsys.readouterr().out
