"""Tests for config loading (scheduler/config.py)."""
from datetime import timedelta

import pytest

import config


def write_inputs(tmp_path, slurm_conf, yaml_extra=""):
    """Write a slurm.conf and a minimal YAML config; return the YAML path."""
    conf = tmp_path / "slurm.conf"
    conf.write_text(slurm_conf)
    yaml_path = tmp_path / "sim.yaml"
    yaml_path.write_text(
        f'job_dump: "jobs.csv"\n'
        f'slurm_conf: "{conf}"\n'
        f'considered_partitions: ["p"]\n'
        f"sim_start: '2024-01-01T00:00:00'\n"
        f"sim_end: '2024-01-02T00:00:00'\n"
        + yaml_extra
    )
    return yaml_path


def test_yaml_overrides_slurm_conf(tmp_path):
    yaml_path = write_inputs(
        tmp_path, "SchedulerParameters=bf_interval=99\n", yaml_extra="bf_interval: 45\n"
    )
    assert config.get_config(yaml_path).bf_interval == timedelta(seconds=45)


def test_second_config_does_not_inherit_the_first_slurm_conf(tmp_path):
    # CF1: loading a config used to write slurm.conf values into the shared
    # defaults, so a later config in the same process inherited them.
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    config.get_config(write_inputs(first, "SchedulerParameters=bf_window=10,bf_interval=99\n"))
    fresh = config.get_config(write_inputs(second, "ClusterName=x\n"))
    assert fresh.bf_interval == timedelta(seconds=30)
    assert config.defaults["bf_interval"] == 30


def test_built_in_defaults_are_slurm_defaults(tmp_path):
    # CF2: SLURM's defaults (slurm.conf(5), SLURM 24.05)
    c = config.get_config(write_inputs(tmp_path, "ClusterName=x\n"))
    assert c.max_switch_wait == timedelta(seconds=300)
    assert c.sched_min_interval == timedelta(microseconds=2)
    assert c.defer is False
    assert c.bf_continue is False


def test_scheduler_parameters_flags_and_values(tmp_path):
    c = config.get_config(write_inputs(
        tmp_path, "SchedulerParameters=bf_window=2880,bf_continue,max_switch_wait=600\n"
    ))
    assert c.bf_window == timedelta(minutes=2880)
    assert c.bf_continue is True
    assert c.max_switch_wait == timedelta(seconds=600)


def test_first_scheduler_parameters_entry_is_read_whole(tmp_path):
    # R7 (#27): the first entry lost its leading letters that are in
    # "SchedulerParameters=" (str.lstrip strips a set of characters), so
    # Kestrel's default_queue_depth=10750 became fault_queue_depth.
    c = config.get_config(write_inputs(
        tmp_path, "SchedulerParameters=default_queue_depth=10750,bf_continue\n"
    ))
    assert c.default_queue_depth == 10750
    assert not hasattr(c, "fault_queue_depth")
    c = config.get_config(write_inputs(tmp_path, "SchedulerParameters=sched_interval=30\n"))
    assert c.sched_interval == timedelta(seconds=30)
    assert not hasattr(c, "_interval")


def test_slurm_conf_time_values(tmp_path):
    # CF3: SLURM time strings in any form; plain numbers are minutes.
    c = config.get_config(write_inputs(
        tmp_path,
        "PriorityDecayHalfLife=14-0\n"
        "PriorityMaxAge=1-12:00:00\n"
        "PriorityCalcPeriod=00:10:00\n",
    ))
    assert c.PriorityDecayHalfLife == timedelta(days=14)
    assert c.PriorityMaxAge == timedelta(days=1.5)
    assert c.PriorityCalcPeriod == timedelta(minutes=10)
    c = config.get_config(write_inputs(tmp_path, "PriorityMaxAge=1440\n"))
    assert c.PriorityMaxAge == timedelta(days=1)


def test_slurm_conf_keys_are_case_insensitive_and_comments_ignored(tmp_path):
    # CF3: slurm.conf keys are case-insensitive; '#' starts a comment anywhere
    c = config.get_config(write_inputs(
        tmp_path, "killwait=45 # seconds\npriorityweightage=1000\n"
    ))
    assert c.KillWait == timedelta(seconds=45)
    assert c.PriorityWeightAge == 1000


def test_system_specific_options_are_rejected(tmp_path):
    # #21: system (node naming) and the ARCHER2/LUMI modes are gone. A
    # config that still sets them fails and says why, rather than running
    # without the behaviour it asks for, even when it sets them to "off".
    yaml_path = write_inputs(
        tmp_path, "",
        yaml_extra='system: "kestrel"\nnodes_down_in_blades: False\nhpe_restrictlong_sliding_reservations: ""\n',
    )
    with pytest.raises(ValueError) as error:
        config.get_config(yaml_path)
    message = str(error.value)
    assert "no longer read: hpe_restrictlong_sliding_reservations, nodes_down_in_blades (the ARCHER2/LUMI" in message
    assert "system (node names are read as standard SLURM hostlists" in message
