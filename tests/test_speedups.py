"""Tests for the behaviour-preserving speed-ups (#24)."""
import datetime
import itertools
import random
from types import SimpleNamespace

import pandas as pd
import pytest

from aux_funcs import split_and_mask_events
from controller import Controller
from data_reader import SlurmDataReader
from job_queue import remove_job
from logging_setup import setup_run_logs
from priority_sorters import MFPrioritySorter
from sim_inputs import write_inputs

DAY = "2024-01-02T"
SLURM_CONF = "NodeName=n[1-4]\nPartitionName=p Nodes=ALL\n"


def row(jid, submit, start, end, nodes=1):
    """A job on 2024-01-02; times are HH:MM:SS."""
    return (
        f"{jid}|{DAY}{submit}|{DAY}{start}|{DAY}{end}|COMPLETED|p|u|a"
        f"|{nodes}|{nodes}|02:00:00|normal"
    )


def busy_controller(tmp_path):
    """
    A run that exercises every way a node's free flag changes: jobs start
    and end, a reservation starts and ends, and a node goes down (with a job
    on it) and comes back.
    """
    jobs = [
        row("1", "01:00:00", "01:00:00", "02:00:00", nodes=2),
        row("2", "01:05:00", "01:05:00", "01:50:00", nodes=1),
        row("3", "01:10:00", "02:10:00", "03:00:00", nodes=4),
        row("4", "01:20:00", "03:00:00", "03:30:00", nodes=1),
    ]
    dumps = {
        "resv_dump_current": (
            "RESV_NAME|START_TIME|END_TIME|NODELIST\n"
            f"r|{DAY}01:30:00|{DAY}02:00:00|n4\n"
        ),
        "node_events_dump": (
            "NodeName|TimeStart|TimeEnd|State|Reason\n"
            f"n1|{DAY}01:15:00|{DAY}01:45:00|DOWN|test\n"
        ),
    }
    config = write_inputs(tmp_path, jobs, slurm_conf=SLURM_CONF, dumps=dumps)
    output = tmp_path / "results.pkl"
    return Controller(config, str(output), run_logs=setup_run_logs(output))


def test_free_node_count_follows_every_change_of_a_nodes_free_flag(tmp_path):
    controller = busy_controller(tmp_path)
    nodes = controller.partitions.nodes
    seen = []
    step = controller._step

    def checked_step(*args):
        step(*args)
        actual = sum(1 for node in nodes if node.free)
        assert controller.partitions.free_node_count == actual
        seen.append(actual)

    controller._step = checked_step
    assert controller.partitions.free_node_count == len(nodes)
    controller.run_sim()
    # The run went through busy, partly free and all-free states.
    assert min(seen) == 0 and max(seen) == len(nodes) and len(set(seen)) > 2


def test_sreport_idle_nodes_are_the_free_nodes_not_planned(tmp_path):
    # The idle column was the size of a set rebuilt over every node each
    # step; it is now a count, and must give the same number.
    controller = busy_controller(tmp_path)
    expected = []
    step = controller._step

    def recording_step(*args):
        step(*args)
        planned = {node for node in controller.planned_nodes if node.free}
        idle = {node for node in controller.partitions.nodes
                if node.free and node not in planned}
        expected.append(len(idle))

    controller._step = recording_step
    controller.run_sim()
    lines = (tmp_path / "logs" / "sreport_results.log").read_text().splitlines()
    assert lines[0].endswith(",idle_nodes")
    assert [int(line.rsplit(",", 1)[1]) for line in lines[1:]] == expected


# P3: the sort key computes the priority terms inline, with the fairshare
# term once per association. It must give exactly what the factor functions
# give, for every set of enabled factors.
NOW = datetime.datetime(2024, 1, 10)


def reference_key(sorter, job):
    """The key sort() used before #24 (its submit is last_submit since #25)."""
    priority = sum([factor(job) for factor in sorter.priority_factors])
    if sorter.no_partition_priority_tiers:
        return (priority, sorter.time - job.last_submit, job.uniq_id)
    return (sorter._partition_priority_tier(job), priority, sorter.time - job.last_submit, job.uniq_id)


def fake_jobs(n, seed):
    rng = random.Random(seed)
    assocs = {f"a{i}": SimpleNamespace(fairshare_factor=rng.random()) for i in range(7)}
    partitions = [SimpleNamespace(priority_weight=rng.random(), priority_tier=rng.randint(1, 2),
                                  cpus_per_node=rng.choice([64, 104, 101.5]))
                  for _ in range(3)]
    qos = [SimpleNamespace(priority=rng.choice([0, 0.5, rng.random()])) for _ in range(3)]
    jobs = []
    for i in range(n):
        waited = datetime.timedelta(seconds=rng.choice([0, 30, rng.randint(0, 20 * 86400)]))
        jobs.append(SimpleNamespace(
            nodes=rng.choice([1, 2, 255, 256, 600]), assoc=rng.choice(sorted(assocs)),
            partition=rng.choice(partitions), qos=rng.choice(qos),
            reqtime=datetime.timedelta(minutes=rng.choice([0, 30, 2880])),
            launch_time=NOW - waited, last_submit=NOW - waited - datetime.timedelta(seconds=rng.randint(0, 99)),
            uniq_id=i, site_factor=rng.choice([0, 7, 1234567, rng.random()]),
        ))
    return SimpleNamespace(assocs=assocs), jobs


def test_sort_key_is_bit_for_bit_the_factor_functions():
    for enabled in itertools.product([0, 1], repeat=6):
        for tiers in (True, False):
            size, age, fairshare, partition, qos, site = enabled
            seed = sum(enabled) + 10 * tiers
            fairtree, jobs = fake_jobs(300, seed=seed)
            sorter = MFPrioritySorter(
                NOW, size * 5000, age * 1000, fairshare * 20000, datetime.timedelta(days=14),
                partition * 3000, qos * 10000, no_partition_priority_tiers=not tiers,
                fairtree=fairtree, node_count=2000, cluster_cpus=210000,
                site_factor=SimpleNamespace() if site else None,
                favor_small=bool(seed % 2), size_relative=bool(seed // 2 % 2),
            )
            sorter.time = NOW
            key = sorter._sort_key()
            for job in jobs:
                new, old = key(job), reference_key(sorter, job)
                assert new == old, (enabled, tiers)
                assert repr(new) == repr(old), (enabled, tiers)  # same types too

            queue = list(reversed(jobs))
            sorter.sort(queue, NOW)
            assert queue == sorted(jobs, key=lambda job: reference_key(sorter, job))


def test_remove_job_removes_that_job_and_keeps_the_order():
    # B9: backfill removes started jobs by identity, searching from the end.
    jobs = [SimpleNamespace(jid=str(i)) for i in range(6)]
    queue = list(jobs)
    remove_job(queue, jobs[4])
    remove_job(queue, jobs[0])
    assert queue == [jobs[1], jobs[2], jobs[3], jobs[5]]
    with pytest.raises(ValueError, match="job 4 is not in the list"):
        remove_job(queue, jobs[4])


def old_node_schedules(reader, nid, df_events, df_resv):
    """The per-node filters gather_node_data_from_events_resv_and_conf used before DR10."""
    down = [[r.TimeStart, r.TimeEnd, r.State, r.Reason]
            for _, r in df_events.loc[(df_events.Id == nid)].iterrows()]
    down = reader.merge_adjacent_down_events(down)
    down.sort(key=lambda schedule: schedule[0], reverse=True)
    full = [(r.START_TIME, r.END_TIME, r.RESV_NAME, r.IMPROMPTU)
            for _, r in df_resv.loc[(df_resv.NODELIST == nid)].iterrows()]
    full = split_and_mask_events(reader.merge_adjacent_reservations(full))
    return down, [r[:3] for r in full if not r[3]], [r[:3] for r in full if r[3]]


def test_node_schedules_are_what_the_per_node_filters_gave(tmp_path):
    # DR10: one pass over the events and reservations instead of a filter per
    # node. Rows for a node are out of order, adjacent and overlapping, and
    # one node has nothing.
    conf = tmp_path / "slurm.conf"
    conf.write_text(SLURM_CONF)
    reader = SlurmDataReader(SimpleNamespace(
        slurm_conf=str(conf), node_events_dump=None, resv_dump_current=None,
        resv_dump_historic=None, job_dump=None, qos_dump=None, dump_time=None,
        impromptu_reservation_names=[],
    ))
    t = pd.Timestamp("2024-01-02T00:00:00")
    hour = pd.Timedelta(hours=1)
    df_events = pd.DataFrame({
        "Id": ["n2", "n1", "n2", "n1", "n3"],
        "TimeStart": [t + 5 * hour, t + 2 * hour, t + 1 * hour, t + 1 * hour, t],
        "TimeEnd": [t + 6 * hour, t + 3 * hour, t + 5 * hour, t + 2 * hour, t + 2 * hour],
        "State": ["DOWN", "DOWN", "DOWN", "DRAIN", "DOWN"],
        "Reason": ["a", "b", "c", "d", "e"],
    })
    df_resv = pd.DataFrame({
        "RESV_NAME": ["r1", "r2", "maint", "r1", "r3"],
        "START_TIME": [t + 3 * hour, t, t + hour, t + 4 * hour, t + 2 * hour],
        "END_TIME": [t + 4 * hour, t + 2 * hour, t + 5 * hour, t + 6 * hour, t + 3 * hour],
        "NODELIST": ["n1", "n1", "n2", "n1", "n2"],
        "IMPROMPTU": [False, False, True, False, False],
    })
    nids = {"n1": {"p"}, "n2": {"p"}, "n3": {"p"}, "n4": {"p"}}
    nid_data = reader.gather_node_data_from_events_resv_and_conf(
        nids, {nid: 1 for nid in nids}, df_events, df_resv
    )
    for nid in nids:
        down, resv, impromptu = old_node_schedules(reader, nid, df_events, df_resv)
        assert repr(nid_data[nid]["down_schedule"]) == repr(down)
        assert repr(nid_data[nid]["resv_schedule"]) == repr(resv)
        assert repr(nid_data[nid]["impromptu_resv_schedule"]) == repr(impromptu)
    assert nid_data["n1"]["resv_schedule"] and nid_data["n2"]["impromptu_resv_schedule"]
