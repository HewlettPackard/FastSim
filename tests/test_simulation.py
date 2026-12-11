"""End-to-end runs of the simulator on tiny synthetic inputs."""
from datetime import timedelta

from aux_funcs import job_history_to_df
from controller import Controller
from logging_setup import setup_run_logs
from sim_inputs import job, write_inputs


def run_sim(tmp_path, slurm_conf, jobs, qos_dump=None):
    """Run the simulator on synthetic inputs; return the results DataFrame."""
    config = write_inputs(tmp_path, jobs, slurm_conf=slurm_conf, qos_dump=qos_dump)
    output = tmp_path / "results.pkl"
    controller = Controller(config, str(output), run_logs=setup_run_logs(output))
    controller.run_sim()
    return job_history_to_df(controller.job_history).set_index("jid")


def test_partition_without_qos_enforces_the_jobs_qos_limits(tmp_path):
    # DR9: a partition with no QOS= has no partition QOS (SLURM), so the
    # job's own QOS limits apply. Before, it got QOS 'normal' instead.
    qos_dump = (
        "Name|Priority|GrpTRES|GrpJobs|GrpSubmit|MaxTRESPU|MaxJobsPU|MaxJobs|MaxSubmitPU|MaxSubmit\n"
        "normal|0||||||||\n"
        "one_per_user|0|||||1|||\n"
    )
    results = run_sim(
        tmp_path,
        "NodeName=n[1-4]\nPartitionName=p Nodes=ALL\n",
        [job("1", 1, "u", "one_per_user"), job("2", 2, "u", "one_per_user")],
        qos_dump=qos_dump,
    )
    assert list(results.partition_qos) == ["one_per_user", "one_per_user"]
    # Room for both on 4 nodes, but MaxJobsPU=1: job 2 waits for job 1 to end.
    assert results.loc["2", "start"] >= results.loc["1", "end"]
    assert results.loc["1", "end"] - results.loc["1", "start"] == timedelta(hours=1)
