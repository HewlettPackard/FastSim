"""
The job size priority factor (R5, #32) is SLURM's: the job's nodes and CPUs
as shares of the whole cluster in slurm.conf, including nodes in partitions
the simulation leaves out (SLURM 24.05, priority_multifactor.c:2114-2182).
"""
import datetime
from types import SimpleNamespace

import pytest

import config
from controller import Controller
from data_reader import node_effective_cpus
from priority_sorters import MFPrioritySorter, job_size_factor
from sim_inputs import run_sim, write_inputs
from test_data_reader import make_reader

NOW = datetime.datetime(2024, 1, 10)

# Four simulated nodes with 4 CPUs, four GPU nodes with 8 CPUs that the sim
# leaves out (partition g is not considered), and one node in no partition.
CLUSTER_CONF = """\
PriorityWeightJobSize=1000
PriorityWeightAge=1000
PriorityMaxAge=1-0
NodeName=n[1-4] CPUs=4
NodeName=g[1-4] CPUs=8
NodeName=spare CPUs=16
PartitionName=p Nodes=n[1-4]
PartitionName=g Nodes=g[1-4]
"""


def test_node_cpus_follow_slurms_rules():
    assert node_effective_cpus({"cpus": "104"}) == 104
    assert node_effective_cpus({"procs": "12"}) == 12
    # CPUs= missing: Sockets x CoresPerSocket x ThreadsPerCore
    assert node_effective_cpus({"sockets": "2", "corespersocket": "8", "threadspercore": "2"}) == 32
    # Sockets missing: Boards x SocketsPerBoard, or Boards
    assert node_effective_cpus({"boards": "2", "socketsperboard": "2", "corespersocket": "4"}) == 16
    assert node_effective_cpus({"boards": "3", "corespersocket": "4"}) == 12
    assert node_effective_cpus({}) == 1
    # Sockets inferred from CPUs; CPUs= that fits no socket layout is reset
    assert node_effective_cpus({"cpus": "64", "corespersocket": "16", "threadspercore": "2"}) == 64
    assert node_effective_cpus({"cpus": "10", "sockets": "2", "corespersocket": "4"}) == 8
    # specialized cores take their threads away
    assert node_effective_cpus({"cpus": "128", "sockets": "2", "corespersocket": "32",
                                "threadspercore": "2", "corespeccount": "2"}) == 124


def test_cpu_spec_list_is_ignored_with_a_warning(capsys):
    assert node_effective_cpus({"cpus": "8", "corespeccount": "1", "cpuspeclist": "0-1"}, "n1") == 8
    assert "CpuSpecList is not modelled" in capsys.readouterr().out


def test_cluster_totals_count_every_node_in_slurm_conf(tmp_path):
    reader = make_reader(tmp_path, slurm_conf=(
        "NodeName=DEFAULT CPUs=4\n"
        "NodeName=n[1-3]\n"
        "NodeName=m1 Sockets=2 CoresPerSocket=4 ThreadsPerCore=2 CoreSpecCount=1\n"
        "PartitionName=p Nodes=n[1-2]\n"
    ))
    assert reader.get_node_cpus() == {"n1": 4, "n2": 4, "n3": 4, "m1": 14}


def test_controller_normalises_by_the_whole_cluster(tmp_path):
    # The sorter gets slurm.conf's totals (9 nodes, 64 CPUs), not the four
    # simulated nodes; the simulated partition has 4 CPUs per node.
    conf = write_inputs(tmp_path, ["1|2024-01-02T00:00:00|2024-01-02T00:00:00|2024-01-02T01:00:00"
                                   "|COMPLETED|p|u|a|1|1|01:00:00|normal"], slurm_conf=CLUSTER_CONF)
    controller = Controller(conf, "", run_logs=None)
    sorter = controller.queue.priority_sorter
    assert (sorter.node_count, sorter.cluster_cpus) == (9, 64)
    assert sorter.size_weight == 1000
    assert controller.partitions.partitions_by_name["p"].cpus_per_node == 4
    assert (sorter.favor_small, sorter.size_relative) == (False, False)


def sorter(**kwargs):
    return MFPrioritySorter(
        NOW, 221771700, 0, 0, datetime.timedelta(days=14), 0, 0, True,
        SimpleNamespace(assocs={}), 2452, 257936, **kwargs,
    )


def sized(nodes, cpus_per_node=104, minutes=60):
    return SimpleNamespace(nodes=nodes, partition=SimpleNamespace(cpus_per_node=cpus_per_node),
                           reqtime=datetime.timedelta(minutes=minutes))


def test_favor_large_is_the_share_of_nodes_and_cpus():
    s = sorter()
    for nodes in (1, 16, 256):
        expected = (nodes / 2452 + nodes * 104 / 257936) / 2 * 221771700
        assert s._size_priority(sized(nodes)) == pytest.approx(expected, rel=1e-12)
    assert round(s._size_priority(sized(1))) == 89932
    assert round(s._size_priority(sized(256))) == 23022561
    # No 256-node cap: twice the nodes, twice the factor
    assert s._size_priority(sized(512)) == pytest.approx(2 * s._size_priority(sized(256)))
    # clipped to 1 (all nodes at more CPUs than the cluster average)
    assert s._size_factor(sized(2452, cpus_per_node=200)) == 1.0


def test_favor_small():
    s = sorter(favor_small=True)
    assert s._size_factor(sized(1)) == pytest.approx(
        ((2452 - 1) / 2452 + (257936 - 104) / 257936) / 2)
    assert s._size_factor(sized(16)) < s._size_factor(sized(1))
    # min_nodes >= node_count gives 0 for the node part
    assert job_size_factor(10, 0, None, 10, 100, True, False) == 0
    assert job_size_factor(10, 50, None, 10, 100, True, False) == pytest.approx(0.25)


def test_small_relative_to_time():
    s = sorter(size_relative=True)
    # max(nodes x average CPUs per node, CPUs) / time limit in minutes / cluster CPUs
    assert s._size_factor(sized(4, minutes=120)) == pytest.approx(
        max(4 * 257936 / 2452, 4 * 104) / 120 / 257936)
    assert s._size_factor(sized(4, minutes=60)) == pytest.approx(2 * s._size_factor(sized(4, minutes=120)))
    # a partial minute counts as a whole one, as SLURM keeps limits in minutes
    assert s._size_factor(sized(4, minutes=59.5)) == s._size_factor(sized(4, minutes=60))
    small = sorter(size_relative=True, favor_small=True)
    assert small._size_factor(sized(4, minutes=120)) == pytest.approx(1 - s._size_factor(sized(4, minutes=120)))
    # a zero time limit: infinity in SLURM's C, clipped
    assert s._size_factor(sized(4, minutes=0)) == 1.0
    assert small._size_factor(sized(4, minutes=0)) == 0.0


def test_priority_flags_and_favor_small_are_read_from_slurm_conf(tmp_path):
    def conf(text):
        return Controller(write_inputs(tmp_path, ["1|2024-01-02T00:00:00|2024-01-02T00:00:00"
                                                  "|2024-01-02T01:00:00|COMPLETED|p|u|a|1|1|01:00:00|normal"],
                                       slurm_conf=CLUSTER_CONF + text), "", run_logs=None).queue.priority_sorter
    s = conf("PriorityFavorSmall=YES\nPriorityFlags=MAX_TRES,small_relative_to_time\n")
    assert (s.favor_small, s.size_relative) == (True, True)
    s = conf("PriorityFavorSmall=no\nPriorityFlags=MAX_TRES\n")
    assert (s.favor_small, s.size_relative) == (False, False)


def test_favor_small_must_be_a_boolean(tmp_path):
    (tmp_path / "slurm.conf").write_text("PriorityFavorSmall=maybe\n")
    (tmp_path / "sim.yaml").write_text(
        f'job_dump: "jobs.csv"\nslurm_conf: "{tmp_path}/slurm.conf"\nconsidered_partitions: ["p"]\n'
        "sim_start: '2024-01-01T00:00:00'\nsim_end: '2024-01-02T00:00:00'\n")
    with pytest.raises(ValueError, match="PriorityFavorSmall=maybe is not a boolean"):
        config.get_config(tmp_path / "sim.yaml")


def trace(nodes_a, nodes_b):
    """
    A 4-node blocker until 01:00, then job A (submitted 00:01) and job B
    (submitted 00:30), which can't run side by side on the four nodes.
    """
    return [
        "1|2024-01-02T00:00:00|2024-01-02T00:00:00|2024-01-02T01:00:00|COMPLETED|p|u|a|4|4|01:00:00|normal",
        f"A|2024-01-02T00:01:00|2024-01-02T01:00:00|2024-01-02T02:00:00|COMPLETED|p|u|a|{nodes_a}|{nodes_a}|01:00:00|normal",
        f"B|2024-01-02T00:30:00|2024-01-02T02:00:00|2024-01-02T03:00:00|COMPLETED|p|u|a|{nodes_b}|{nodes_b}|01:00:00|normal",
    ]


def test_a_larger_job_outranks_an_older_smaller_one(tmp_path):
    # B (3 nodes) waited 29 minutes less than A (2 nodes): about 20 points
    # of age. Its size gives it (3/9 + 12/64)/2 - (2/9 + 8/64)/2 = 0.087 x
    # 1000 = 87 more, so it starts first. Before #32 the size term was
    # 1000 // 4 x nodes/256 (2 points apart) and A started first.
    results = run_sim(tmp_path, CLUSTER_CONF, trace(2, 3))
    assert results.start["B"] < results.start["A"]


def test_favor_small_lets_the_smaller_job_start_first(tmp_path):
    results = run_sim(tmp_path, CLUSTER_CONF + "PriorityFavorSmall=YES\n", trace(3, 2))
    assert results.start["B"] < results.start["A"]
