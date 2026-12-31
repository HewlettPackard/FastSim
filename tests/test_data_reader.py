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
        resv_dump_historic=None, job_dump=None, qos_dump=None, dump_time=None,
        impromptu_reservation_names=[],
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


def test_node_names_need_no_system_setting(tmp_path):
    # #21: node names in slurm.conf are read as SLURM hostlists whatever the
    # system. Names with several bracket groups (HPE Cray xnames) needed
    # system: kestrel before; without it they raised NotImplementedError.
    reader = make_reader(
        tmp_path,
        slurm_conf="NodeName=x[1-2]c0s[0,2]b0n0\nNodeName=gpu[01-02]\nPartitionName=p Nodes=ALL\n",
    )
    _, nid_partitions, _ = reader.get_node_and_partition_data_from_slurm_conf(["p"])
    assert sorted(nid_partitions) == [
        "gpu01", "gpu02", "x1c0s0b0n0", "x1c0s2b0n0", "x2c0s0b0n0", "x2c0s2b0n0",
    ]


def test_impromptu_reservations_match_names_or_patterns(tmp_path):
    # #21: "repair" in a name no longer makes a reservation impromptu by
    # itself; a site lists names or shell-style patterns in the config.
    resv = tmp_path / "resv.csv"
    resv.write_text(
        "RESV_NAME|START_TIME|END_TIME|NODELIST\n"
        + "".join(
            f"{name}|2024-01-02T01:00:00|2024-01-02T02:00:00|n[1-2]\n"
            for name in ("node-repair-1", "repair", "maint", "outage", "Outage")
        )
    )

    def impromptu(names):
        reader = make_reader(tmp_path, resv_dump_current=resv)
        reader.impromptu_reservation_names = names
        df_resv, _, _ = reader.get_reservations(
            pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-03")
        )
        return sorted(df_resv.loc[df_resv.IMPROMPTU, "RESV_NAME"].unique())

    assert impromptu([]) == []
    assert impromptu(["*repair*", "outage"]) == ["node-repair-1", "outage", "repair"]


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


def test_open_node_event_lasts_until_the_dump_time(tmp_path):
    # #22: the dump scripts write dump_time.txt; given as dump_time, it ends
    # events still open, in place of the trace's latest job end.
    events = tmp_path / "events.csv"
    events.write_text(
        "NodeName|TimeStart|TimeEnd|State|Reason\n"
        "n1|2024-01-02T00:00:00|Unknown|DRAIN|still open\n"
        "n2|2024-01-07T00:00:00|Unknown|DOWN|opened after the dump time\n"
    )
    dump_time = tmp_path / "dump_time.txt"
    dump_time.write_text("2024-01-06T12:00:00\n")
    reader = make_reader(tmp_path, node_events_dump=events, dump_time=dump_time)
    df = reader.get_node_events(pd.Timestamp("2024-01-05T00:00:00"), "2024-01-02T00:00:00")
    assert list(df.TimeEnd) == [pd.Timestamp("2024-01-06T12:00:00"), pd.Timestamp("2024-01-07T00:00:00")]


def test_a_malformed_dump_time_is_an_error(tmp_path):
    dump_time = tmp_path / "dump_time.txt"
    dump_time.write_text("Mon Jan  6 12:00:00 2024\n")
    reader = make_reader(tmp_path, dump_time=dump_time)
    with pytest.raises(ValueError, match="should hold one time as YYYY-MM-DDTHH:MM:SS"):
        reader.get_dump_time()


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


def test_a_job_running_at_sim_start_keeps_what_is_left_of_its_time_limit(tmp_path):
    # R9 (#28): SLURM sets a running job's end_time to start_time +
    # time_limit, so its limit runs from its real start, as its runtime does.
    jobs = tmp_path / "jobs.csv"
    row = "{}|{}|{}|{}|COMPLETED|all|u|a|1|1|{}\n"
    jobs.write_text(
        "JobID|Submit|Start|End|State|Partition|User|Account|ReqNodes|AllocNodes|Timelimit\n"
        # running at sim start: started 3 h before it, 5 h limit
        + row.format("run", "2024-01-01T20:00:00", "2024-01-01T21:00:00", "2024-01-02T01:00:00", "05:00:00")
        # running at sim start past its limit (1 h limit, 3 h run before)
        + row.format("over", "2024-01-01T20:00:00", "2024-01-01T21:00:00", "2024-01-02T00:30:00", "01:00:00")
        # queued at sim start, and submitted in the window
        + row.format("queued", "2024-01-01T20:00:00", "2024-01-02T02:00:00", "2024-01-02T03:00:00", "05:00:00")
        + row.format("win", "2024-01-02T01:00:00", "2024-01-02T02:00:00", "2024-01-02T03:00:00", "05:00:00")
    )
    reader = make_reader(tmp_path, job_dump=jobs)
    df = reader.get_cleaned_job_df(
        ["all"], 600, "2024-01-02T00:00:00", "2024-01-03T00:00:00", initialize=True
    ).set_index("JobID")
    assert df.Elapsed.to_dict() == {
        "run": timedelta(hours=1), "over": timedelta(minutes=30),
        "queued": timedelta(hours=1), "win": timedelta(hours=1),
    }
    # A limit that ran out before sim start stays negative: in SLURM the
    # job's end_time is in the past too.
    assert df.Timelimit.to_dict() == {
        "run": timedelta(hours=2), "over": timedelta(hours=-2),
        "queued": timedelta(hours=5), "win": timedelta(hours=5),
    }


def test_option_value_treats_every_missing_marker_as_none():
    # R6 (#17): NaN is truthy, so missing values must become None, not be
    # tested for truthiness.
    from data_reader import option_value
    for missing in (None, float("nan"), pd.NA, pd.NaT, 3):
        assert option_value(missing) is None
    assert option_value("") == ""
    assert option_value("maint") == "maint"


def read_option_trace(tmp_path, supplementary=None):
    # Array-task IDs keep the JobID column a string column: an all-integer
    # one crashes the supplementary merge (DR6, #19).
    jobs = tmp_path / "jobs.csv"
    row = "|2024-01-02T00:00:00|2024-01-02T00:10:00|2024-01-02T01:00:00|COMPLETED|all|u|a|1|1|01:00:00|{}\n"
    jobs.write_text(
        "JobID|Submit|Start|End|State|Partition|User|Account|ReqNodes|AllocNodes|Timelimit|SubmitLine\n"
        + "7_1" + row.format("sbatch --reservation=r1 job.sh")
        + "7_2" + row.format("sbatch job.sh")
        + "7_3" + row.format("sbatch --begin=now+1hour job.sh")
        + "7_4" + row.format("sbatch -d afterany:1 job.sh")
    )
    if supplementary is not None:
        resv = tmp_path / "resv.csv"
        resv.write_text(supplementary)
        supplementary = str(resv)
    reader = make_reader(tmp_path, job_dump=jobs)
    return reader.get_cleaned_job_df(
        ["all"], 600, "2024-01-01T00:00:00", "2024-01-03T00:00:00", initialize=True,
        supplementary_resv=supplementary,
    ).set_index("JobID")


def test_submit_line_options_are_a_string_or_none(tmp_path):
    # R6 (#17): under pandas 3 a column of strings and None is stored with
    # the string dtype, which turns None into NaN. NaN is truthy, so Job
    # took every missing --reservation for an unknown reservation name.
    df = read_option_trace(tmp_path)
    expected = {
        "ReservationArg": {"7_1": "r1", "7_2": None, "7_3": None, "7_4": None},
        "BeginArg": {"7_1": None, "7_2": None, "7_3": "now+1hour", "7_4": None},
        "DependencyArg": {"7_1": None, "7_2": None, "7_3": None, "7_4": "afterany:1"},
        "NodelistArg": dict.fromkeys(["7_1", "7_2", "7_3", "7_4"]),
        "ExcludeArg": dict.fromkeys(["7_1", "7_2", "7_3", "7_4"]),
    }
    for col, values in expected.items():
        assert df[col].dtype == object, col
        assert df[col].to_dict() == values, col


@pytest.mark.xfail(
    int(pd.__version__.split(".")[0]) >= 3, strict=True,
    reason="R6b (#49): the supplementary fill tests NaN for truthiness under pandas 3; "
           "fixing it changes the schedule, so it is a separate tier-2 change",
)
def test_supplementary_reservation_fills_a_missing_one(tmp_path):
    # The submit line wins (7_1); a job without one takes the supplementary
    # reservation (7_2); jobs not in the file have none.
    df = read_option_trace(tmp_path, "job_id|reservation\n7_1|other\n7_2|r2\n")
    assert df.ReservationArg.to_dict() == {"7_1": "r1", "7_2": "r2", "7_3": None, "7_4": None}
