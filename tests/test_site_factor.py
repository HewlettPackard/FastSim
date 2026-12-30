"""Site-factor plug-ins (#20): the loader, the config checks and the power plug-in."""
from datetime import datetime, timedelta
import math
import os
from types import SimpleNamespace

import pandas as pd
import pytest

from config import get_config
from site_factor import REPO_ROOT, load_site_factor_plugin
from sim_inputs import run_sim, write_inputs

POWER_PLUGIN = "plugins/power_site_factor.py"
POWER_PARAMETERS = {
    "max_points": 1000, "p_min": 0, "p_max": 800, "alpha": 2, "boost_start": 5, "boost_end": 15,
}


def config(**fields):
    fields.setdefault("Pdefault", 600)
    return SimpleNamespace(**fields)


def predictions(tmp_path, name, values):
    """Write a prediction pickle ({job ID: value}) as the plug-in reads it; return its path."""
    path = tmp_path / f"{name}.pkl"
    pd.DataFrame({"job_array_id": list(values), name: list(values.values())}).to_pickle(path)
    return str(path)


def power_parameters(tmp_path, power=None, runtime=None, **parameters):
    return {
        "predicted_power": predictions(tmp_path, "predicted_power", power or {}),
        "predicted_runtime": predictions(tmp_path, "predicted_runtime", runtime or {}),
        **POWER_PARAMETERS, **parameters,
    }


def power_plugin(tmp_path, power=None, runtime=None, **parameters):
    """The power plug-in, with power ({job ID: W per node}) and runtime ({job ID: s}) predictions."""
    return load_site_factor_plugin(config(
        PrioritySiteFactorPlugin=POWER_PLUGIN,
        PrioritySiteFactorParameters=power_parameters(tmp_path, power, runtime, **parameters),
    ))


def pending(trace_jid="J", reqtime_h=4):
    return SimpleNamespace(trace_jid=trace_jid, reqtime=timedelta(hours=reqtime_h))


def ended(start, end, nodes, power):
    return SimpleNamespace(start=start, end=end, nodes=nodes, true_node_power=power)


# The loader

def test_no_plugin_configured():
    assert load_site_factor_plugin(config()) is None


def test_parameters_without_a_plugin_are_an_error():
    with pytest.raises(ValueError, match="PrioritySiteFactorPlugin is not"):
        load_site_factor_plugin(config(PrioritySiteFactorParameters={"max_points": 1}))


def test_a_relative_plugin_path_is_read_from_the_repo_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # not from the working directory
    assert power_plugin(tmp_path) is not None
    assert (REPO_ROOT / POWER_PLUGIN).is_file()


@pytest.mark.parametrize("source, message", [
    (None, "no file at"),
    ("x = 1\n", r"does not define create\(parameters, config\)"),
    ("def create(parameters, config):\n    return object()\n", r"has no set\(\)"),
])
def test_a_bad_plugin_file_is_an_error(tmp_path, source, message):
    path = tmp_path / "plugin.py"
    if source is not None:
        path.write_text(source)
    with pytest.raises((ValueError, FileNotFoundError), match=message):
        load_site_factor_plugin(config(PrioritySiteFactorPlugin=str(path)))


def test_the_plugin_gets_its_parameters_and_the_config(tmp_path):
    path = tmp_path / "plugin.py"
    path.write_text(
        "class P:\n"
        "    def __init__(self, parameters, config):\n"
        "        self.parameters, self.config = parameters, config\n"
        "    def set(self, job, now):\n"
        "        return 0\n"
        "    def update(self, now, pending_jobs, ended_jobs):\n"
        "        pass\n"
        "def create(parameters, config):\n"
        "    return P(parameters, config)\n"
    )
    cfg = config(PrioritySiteFactorPlugin=str(path), PrioritySiteFactorParameters={"k": 3})
    plugin = load_site_factor_plugin(cfg)
    assert plugin.parameters == {"k": 3} and plugin.config is cfg


# Config

def test_the_old_power_options_are_rejected(tmp_path):
    # They were read nowhere (C3), so a config that set them ran without the
    # factor it asked for. Now it fails, pointing to the plug-in.
    path = write_inputs(tmp_path, [], extra_yaml="power_weight: 1000\nPmin: 0\n")
    with pytest.raises(ValueError, match=r"no longer read: Pmin, power_weight \(the power-aware.*PrioritySiteFactorPlugin"):
        get_config(path)


def test_slurm_conf_priority_weight_power_is_not_read(tmp_path, capsys):
    path = write_inputs(tmp_path, [], slurm_conf="PriorityWeightPower=1000\nNodeName=n1\nPartitionName=p Nodes=ALL\n")
    cfg = get_config(path)
    assert "slurm.conf PriorityWeightPower is not read" in capsys.readouterr().out
    assert not hasattr(cfg, "PriorityWeightPower")


# The power plug-in

def test_the_power_plugin_checks_its_parameters(tmp_path):
    with pytest.raises(ValueError, match="unknown parameters beta"):
        power_plugin(tmp_path, beta=2)
    with pytest.raises(ValueError, match="p_max must be greater"):
        power_plugin(tmp_path, p_max=0)
    with pytest.raises(ValueError, match="boost_start <= boost_end"):
        power_plugin(tmp_path, boost_start=16)
    with pytest.raises(ValueError, match="max_points must be a number"):
        power_plugin(tmp_path, max_points="lots")
    for name in ("alpha", "predicted_runtime"):
        parameters = power_parameters(tmp_path)
        del parameters[name]
        with pytest.raises(ValueError, match=f"missing parameters {name}"):
            load_site_factor_plugin(config(
                PrioritySiteFactorPlugin=POWER_PLUGIN, PrioritySiteFactorParameters=parameters,
            ))


def test_the_power_plugin_checks_its_prediction_files(tmp_path):
    def load(**files):
        return load_site_factor_plugin(config(
            PrioritySiteFactorPlugin=POWER_PLUGIN,
            PrioritySiteFactorParameters={**power_parameters(tmp_path), **files},
        ))

    with pytest.raises(FileNotFoundError, match="predicted_power: no file at"):
        load(predicted_power=str(tmp_path / "none.pkl"))
    wrong = tmp_path / "wrong.pkl"
    pd.DataFrame({"job_array_id": ["1"], "power": [1.0]}).to_pickle(wrong)
    with pytest.raises(ValueError, match="has no predicted_power column"):
        load(predicted_power=str(wrong))
    twice = tmp_path / "twice.pkl"
    pd.DataFrame({"job_array_id": ["1", "1"], "predicted_runtime": [1.0, 2.0]}).to_pickle(twice)
    with pytest.raises(ValueError, match="lists a job more than once"):
        load(predicted_runtime=str(twice))


def test_relative_prediction_paths_are_read_from_the_repo_root(tmp_path, monkeypatch):
    parameters = power_parameters(tmp_path, {"J": 600}, {"J": 3600})
    parameters["predicted_power"] = os.path.relpath(parameters["predicted_power"], REPO_ROOT)
    monkeypatch.chdir(tmp_path / "..")  # not from the working directory
    plugin = load_site_factor_plugin(config(
        PrioritySiteFactorPlugin=POWER_PLUGIN, PrioritySiteFactorParameters=parameters,
    ))
    assert math.isclose(plugin.set(pending(), datetime(2024, 1, 2, 3)), 750)


def test_jobs_are_looked_up_by_trace_jid_as_text(tmp_path):
    # A job split off when a node goes down (resub_*) carries its original
    # job's trace_jid, so it gets that job's predictions (#60). IDs are
    # matched as text, whatever type the prediction file holds them as.
    # (400 W, not the 600 W fallback, so a failed lookup shows.)
    plugin = power_plugin(tmp_path, {123: 400, "7_2": 200}, {123: 3600, "7_2": 3600})
    now = datetime(2024, 1, 2, 3)
    assert math.isclose(plugin.set(SimpleNamespace(jid="resub_123", trace_jid="123", reqtime=timedelta(hours=4)), now), 500)
    assert math.isclose(plugin.set(pending("7_2"), now), 250)


@pytest.mark.parametrize("hour, power, runtime_h, expected", [
    (3, 600, 1, 750),        # before boost_start: favour high power (600 / 800)
    (16, 600, 1, 250),       # from boost_end: favour low power
    (10, 600, 2, 750),       # lead-in, job ends before 15:00: no overlap, high power
    (14, 600, 2, 0.25 * 250 + 0.75 * 750),  # lead-in, half the run after 15:00: (1/2)^2 blend
    (14, 900, 1, 1000),      # above p_max: clamped
])
def test_the_power_rule(tmp_path, hour, power, runtime_h, expected):
    plugin = power_plugin(tmp_path, {"J": power}, {"J": runtime_h * 3600})
    now = datetime(2024, 1, 2, hour)
    assert math.isclose(plugin.set(pending(), now), expected)


@pytest.mark.parametrize("power", [{"J": float("nan")}, {}])  # NaN, or not in the file
def test_a_job_without_a_prediction_gets_the_recent_mean_power(tmp_path, power):
    plugin = power_plugin(tmp_path, power, {"J": 3600})
    now = datetime(2024, 1, 2, 3)
    no_power = pending()
    # Before any job has ended: fallback_power, which defaults to Pdefault
    assert math.isclose(plugin.set(no_power, now), 1000 * 600 / 800)

    # Two jobs ended in the last 24 h: 1 node x 1 h at 200 W, 3 nodes x 1 h
    # at 400 W, so 350 W per node-second. A job that ended 25 h ago and one
    # that never started are not counted.
    jobs = [
        ended(now - timedelta(hours=26), now - timedelta(hours=25), 1, 800),
        ended(None, now - timedelta(hours=2), 1, 800),
        ended(now - timedelta(hours=3), now - timedelta(hours=2), 1, 200),
        ended(now - timedelta(hours=2), now - timedelta(hours=1), 3, 400),
    ]
    plugin.update(now, [no_power], jobs)
    assert math.isclose(no_power.site_factor, 1000 * 350 / 800)

    # 24 h later they are out of the window: back to the default
    later = now + timedelta(hours=24)
    plugin.update(later, [no_power], [])
    assert math.isclose(no_power.site_factor, 1000 * 600 / 800)


@pytest.mark.parametrize("runtime", [{"J": float("nan")}, {}])  # NaN, or not in the file
def test_a_job_without_a_runtime_prediction_uses_its_time_limit(tmp_path, runtime):
    plugin = power_plugin(tmp_path, {"J": 600}, runtime)
    now = datetime(2024, 1, 2, 14)
    # Time limit 2 h: half of it after 15:00, as in test_the_power_rule
    assert math.isclose(plugin.set(pending(reqtime_h=2), now), 0.25 * 250 + 0.75 * 750)


# End to end

JOBS = [
    # The one node is busy until 01:00. A and B wait; with equal priority,
    # A, which has waited longer, starts first.
    "R|2024-01-02T00:00:00|2024-01-02T00:00:00|2024-01-02T01:00:00|COMPLETED|p|u|a|1|1|01:00:00|normal",
    "A|2024-01-02T00:10:00|2024-01-02T01:00:00|2024-01-02T01:10:00|COMPLETED|p|u|a|1|1|01:00:00|normal",
    "B|2024-01-02T00:11:00|2024-01-02T01:10:00|2024-01-02T01:20:00|COMPLETED|p|u|a|1|1|01:00:00|normal",
]


def plugin_yaml(tmp_path, set_value, update_value):
    """A plug-in that gives job B set_value at submit and update_value at each update."""
    (tmp_path / "plugin.py").write_text(
        "class P:\n"
        "    def set(self, job, now):\n"
        f"        return {set_value} if job.jid == 'B' else 0\n"
        "    def update(self, now, pending_jobs, ended_jobs):\n"
        "        for job in pending_jobs:\n"
        f"            job.site_factor = {update_value} if job.jid == 'B' else 0\n"
        "def create(parameters, config):\n"
        "    return P()\n"
    )
    return f'PrioritySiteFactorPlugin: "{tmp_path}/plugin.py"\n'


@pytest.mark.parametrize("set_value, update_value", [(1000, 1000), (0, 1000)])
def test_the_site_factor_reorders_the_queue(tmp_path, set_value, update_value):
    # (1000, 0) would be undone by the updates; (0, 1000) shows the update
    # alone, at the PriorityCalcPeriod steps, re-sorts the queue.
    conf = "NodeName=n1\nPartitionName=p Nodes=ALL\n"
    (tmp_path / "without").mkdir()
    without = run_sim(tmp_path / "without", conf, JOBS)
    assert without.loc["A", "start"] < without.loc["B", "start"]
    assert "site_factor" not in without.columns  # no plug-in: the output is unchanged

    (tmp_path / "with").mkdir()
    results = run_sim(tmp_path / "with", conf, JOBS, extra_yaml=plugin_yaml(tmp_path, set_value, update_value))
    assert results.loc["B", "start"] < results.loc["A", "start"]
    assert results.loc["B", "site_factor"] == update_value
