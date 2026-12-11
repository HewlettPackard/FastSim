"""Tests for config loading (scheduler/config.py)."""
from datetime import timedelta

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
