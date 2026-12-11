"""Tests for input cleaning (scheduler/data_reader.py), on synthetic inputs."""
from datetime import timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

from data_reader import SlurmDataReader

SLURM_CONF = """\
NodeName=DEFAULT Weight=3
NodeName=n[1-2] Features=gpu,big
NodeName=n[3-4] Feature=cpu Weight=7
NodeSet=gpus Feature=gpu
NodeSet=mixed Feature=cpu Nodes=n1
PartitionName=DEFAULT PriorityTier=5
PartitionName=gpu Nodes=gpus QOS=p_gpu \\
    PriorityJobFactor=2 MaxTime=1-0
PartitionName=all Nodes=ALL PriorityJobFactor=4 MaxTime=UNLIMITED # all nodes
PartitionName=mix Nodes=mixed,n2
PartitionName=other Nodes=n1
"""


def make_reader(tmp_path, slurm_conf=SLURM_CONF, **dumps):
    conf = tmp_path / "slurm.conf"
    conf.write_text(slurm_conf)
    sim_config = SimpleNamespace(
        slurm_conf=str(conf), node_events_dump=None, resv_dump_current=None,
        resv_dump_historic=None, job_dump=None, qos_dump=None,
        impromptu_reservation_names=[], system="default",
    )
    for name, path in dumps.items():
        setattr(sim_config, name, str(path))
    return SlurmDataReader(sim_config)


def test_nodes_and_partitions_from_slurm_conf(tmp_path):
    # DR9: Features=, NodeSet Feature= and Nodes=, Nodes=ALL, DEFAULT lines,
    # continuation lines, and a partition without QOS=.
    reader = make_reader(tmp_path)
    partition_data, nid_partitions, nid_weight = (
        reader.get_node_and_partition_data_from_slurm_conf(["gpu", "all", "mix"])
    )
    assert nid_weight == {"n1": 3, "n2": 3, "n3": 7, "n4": 7}
    assert partition_data == {
        "gpu": {"prio_tier": 5, "prio_jobfactor": 0.5, "qos_name": "p_gpu"},
        "all": {"prio_tier": 5, "prio_jobfactor": 1.0, "qos_name": None},
        "mix": {"prio_tier": 5, "prio_jobfactor": 0.25, "qos_name": None},
    }
    assert dict(nid_partitions) == {
        "n1": {"gpu", "all", "mix"},
        "n2": {"gpu", "all", "mix"},
        "n3": {"all", "mix"},
        "n4": {"all", "mix"},
    }


def test_partition_max_times(tmp_path):
    assert make_reader(tmp_path).get_partition_max_times() == {
        "gpu": timedelta(days=1), "all": None, "mix": None, "other": None,
    }


def test_open_node_event_lasts_until_the_dump(tmp_path):
    # DR4: sacctmgr prints TimeEnd "Unknown" for an event still open.
    events = tmp_path / "events.csv"
    events.write_text(
        "NodeName|TimeStart|TimeEnd|State|Reason\n"
        "n1|2024-01-01T00:00:00|2024-01-01T06:00:00|DOWN|ended before sim start\n"
        "n2|2024-01-02T00:00:00|Unknown|DRAIN|still open\n"
        "n3|2024-01-02T01:00:00|2024-01-02T02:00:00|DOWN*|in window\n"
    )
    reader = make_reader(tmp_path, node_events_dump=events)
    max_sim_t = pd.Timestamp("2024-01-05T00:00:00")
    df = reader.get_node_events(max_sim_t, "2024-01-02T00:00:00")
    assert list(df.NodeName) == ["n2", "n3"]
    assert list(df.TimeEnd) == [max_sim_t, pd.Timestamp("2024-01-02T02:00:00")]
    assert list(df.State) == ["DRAIN", "DOWN"]
    assert list(df.Duration) == [timedelta(days=3), timedelta(hours=1)]


def test_unlimited_time_limit_uses_partition_max_time(tmp_path):
    # DR8: as SLURM's backfill plans it, a job with no time limit runs to
    # its partition's MaxTime, or a year if the partition is unlimited.
    jobs = tmp_path / "jobs.csv"
    row = "|2024-01-02T00:00:00|2024-01-02T00:10:00|2024-01-02T01:00:00|COMPLETED|{}|u|a|1|1|{}\n"
    jobs.write_text(
        "JobID|Submit|Start|End|State|Partition|User|Account|ReqNodes|AllocNodes|Timelimit\n"
        + "1" + row.format("gpu", "UNLIMITED")
        + "2" + row.format("all", "Partition_Limit")
        + "3" + row.format("mix", "02:00:00")
    )
    reader = make_reader(tmp_path, job_dump=jobs)
    df = reader.get_cleaned_job_df(
        ["gpu", "all", "mix"], 600, "2024-01-01T00:00:00", "2024-01-03T00:00:00", initialize=True
    )
    assert dict(zip(df.JobID, df.Timelimit)) == {
        "1": timedelta(days=1), "2": timedelta(days=365), "3": timedelta(hours=2),
    }
