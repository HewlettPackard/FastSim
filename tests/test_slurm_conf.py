"""Tests for reading slurm.conf (scheduler/slurm_conf.py)."""
from slurm_conf import options, read_slurm_conf


def test_read_slurm_conf(tmp_path):
    path = tmp_path / "slurm.conf"
    path.write_text(
        "# a comment line\n"
        "\n"
        "ClusterName=test  # trailing comment\n"
        "nodename=n[1-2] Weight=5 \\\n"
        "    Features=a,b\n"
        'Prolog="/path with space/prolog"\n'
        "Literal=a\\#b\n"
        "Include /etc/other.conf\n"
    )
    assert read_slurm_conf(path) == [
        [("ClusterName", "test")],
        [("nodename", "n[1-2]"), ("Weight", "5"), ("Features", "a,b")],
        [("Prolog", "/path with space/prolog")],
        [("Literal", "a#b")],
    ]


def test_options_are_case_insensitive_and_later_wins():
    assert options([("QOS", "a"), ("Nodes", "n1"), ("qos", "b")]) == {"qos": "b", "nodes": "n1"}
