"""Tiny synthetic simulator inputs shared by the end-to-end tests."""

JOB_HEADER = "JobID|Submit|Start|End|State|Partition|User|Account|ReqNodes|AllocNodes|Timelimit|QOS"

SLURM_CONF = "NodeName=n[1-4]\nPartitionName=p Nodes=ALL\n"


def write_inputs(tmp_path, jobs, slurm_conf=SLURM_CONF, qos_dump=None, header=JOB_HEADER):
    """Write a job trace, slurm.conf and config under tmp_path; return the config path."""
    (tmp_path / "slurm.conf").write_text(slurm_conf)
    (tmp_path / "jobs.csv").write_text("\n".join([header, *jobs]) + "\n")
    yaml = (
        f'job_dump: "{tmp_path}/jobs.csv"\n'
        f'slurm_conf: "{tmp_path}/slurm.conf"\n'
        'considered_partitions: ["p"]\n'
        "sim_start: '2024-01-02T00:00:00'\n"
        "sim_end: '2024-01-03T00:00:00'\n"
    )
    if qos_dump:
        (tmp_path / "qos.csv").write_text(qos_dump)
        yaml += f'qos_dump: "{tmp_path}/qos.csv"\n'
    (tmp_path / "sim.yaml").write_text(yaml)
    return str(tmp_path / "sim.yaml")


def job(jid, submit_minute, user="u", qos="normal"):
    """A 2-node, 1-hour job submitted at 00:<submit_minute> on 2024-01-02."""
    return (
        f"{jid}|2024-01-02T00:{submit_minute:02d}:00|2024-01-02T00:30:00|2024-01-02T01:30:00"
        f"|COMPLETED|p|{user}|a|2|2|02:00:00|{qos}"
    )
