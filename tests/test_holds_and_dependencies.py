"""End-to-end runs for job-queue holds, dependencies and limits (#18)."""
import pandas as pd

from sim_inputs import JOB_HEADER, SLURM_CONF, job, run_sim

HEADER = JOB_HEADER + "|JobName|SubmitLine"


def row(jid, submit, start, end, *, user="u", nodes=1, name="x", line="sbatch job.sh"):
    """A job on 2024-01-02; times are HH:MM. The runtime is end - start."""
    day = "2024-01-02T"
    return (
        f"{jid}|{day}{submit}:00|{day}{start}:00|{day}{end}:00|COMPLETED|p|{user}|a"
        f"|{nodes}|{nodes}|04:00:00|normal|{name}|{line}"
    )


def depends(option):
    return f"sbatch --dependency={option} job.sh"


def test_submit_holds_are_released_oldest_first(tmp_path):
    # Q1: with MaxSubmitPU=1, jobs 2-4 are held at submit. Each time a slot
    # frees up, the oldest held job is resubmitted. Before, the newest was.
    qos_dump = (
        "Name|Priority|GrpTRES|GrpJobs|GrpSubmit|MaxTRESPU|MaxJobsPU|MaxJobs|MaxSubmitPU|MaxSubmit\n"
        "normal|0|||||||1|\n"
    )
    results = run_sim(
        tmp_path, SLURM_CONF, [job(str(i), i) for i in range(1, 5)], qos_dump=qos_dump
    )
    starts = results.start.sort_values()
    assert list(starts.index) == ["1", "2", "3", "4"]


def test_and_dependency_waits_for_every_condition(tmp_path):
    # Q13: "afterok:2,afterok:1" needs both jobs. Before, only the last
    # condition was kept, so job 3 started when job 1 ended.
    results = run_sim(tmp_path, SLURM_CONF, [
        row("1", "00:01", "00:01", "01:00", name="a"),
        row("2", "00:01", "00:01", "03:00", name="b"),
        row("3", "00:02", "03:00", "04:00", line=depends("afterok:2,afterok:1")),
    ], header=HEADER)
    assert results.loc["3", "start"] >= results.loc["2", "end"]


def test_or_dependency_needs_any_one_condition(tmp_path):
    # Q13: "afterok:2?afterok:1" is satisfied by whichever job ends first
    # (job 2). Before, only the last condition was kept, so job 3 waited
    # for job 1, the long one.
    results = run_sim(tmp_path, SLURM_CONF, [
        row("1", "00:01", "00:01", "03:00", name="a"),
        row("2", "00:01", "00:01", "01:00", name="b"),
        row("3", "00:02", "01:00", "02:00", line=depends("afterok:2?afterok:1")),
    ], header=HEADER)
    assert results.loc["2", "end"] <= results.loc["3", "start"] < results.loc["1", "end"]


def test_singleton_waits_for_an_earlier_same_name_job_held_on_a_dependency(tmp_path):
    # Q9 and Q14. Job 2 ("x") waits on job 1; job 3 ("x", singleton) must
    # wait for job 2, which is pending (on a dependency) and submitted
    # earlier. Before, a singleton-only dependency crashed at load (Q14),
    # and jobs waiting on a dependency didn't count (Q9).
    results = run_sim(tmp_path, SLURM_CONF, [
        row("1", "00:01", "00:01", "01:00", name="y"),
        row("2", "00:02", "01:00", "02:00", name="x", line=depends("afterok:1")),
        row("3", "00:03", "02:00", "03:00", name="x", line=depends("singleton")),
    ], header=HEADER)
    assert results.loc["2", "start"] >= results.loc["1", "end"]
    assert results.loc["3", "start"] >= results.loc["2", "end"]


def test_pending_singletons_with_the_same_name_run_in_submit_order(tmp_path):
    # Q9: a pending job only blocks singletons submitted after it, as in
    # SLURM. Otherwise jobs 2 and 3 would block each other forever.
    results = run_sim(tmp_path, SLURM_CONF, [
        row("1", "00:01", "00:01", "01:00", name="x"),
        row("2", "00:02", "01:00", "02:00", name="x", line=depends("singleton")),
        row("3", "00:03", "02:00", "03:00", name="x", line=depends("singleton")),
    ], header=HEADER)
    assert results.loc["2", "start"] >= results.loc["1", "end"]
    assert results.loc["3", "start"] >= results.loc["2", "end"]


def test_a_job_rejected_at_submit_lifts_dependencies_on_it(tmp_path, capsys):
    # Q2: user z's association has MaxJobs=0, so job 1 is rejected at
    # submit. SLURM lifts a dependency on a job it has no record of; before,
    # job 2 waited forever and silently vanished from the results. Job 1 is
    # in the results with no start (#29).
    assocs_dump = (
        "User|Account|ParentName|Partition|Shares|MaxJobs|MaxSubmit\n"
        "|a|root||1||\n"
        "u|a|||1||\n"
        "z|a|||1|0|\n"
    )
    results = run_sim(tmp_path, SLURM_CONF, [
        row("1", "00:01", "00:01", "01:00", user="z", name="a"),
        row("2", "00:02", "01:00", "02:00", line=depends("afterok:1")),
    ], header=HEADER, assocs_dump=assocs_dump)
    assert list(results.index) == ["2", "1"]
    assert results.loc["1", "state"] == "REJECTED" and pd.isna(results.loc["1", "start"])
    assert "rejected at submit: zero association quota" in capsys.readouterr().out


def test_jobs_left_waiting_at_the_end_are_reported_and_recorded_with_no_start(tmp_path, capsys):
    # Q2: jobs 1 and 2 wait on each other (SLURM would refuse the cycle,
    # but it leaves jobs waiting at the end). The run goes on to sim_end
    # while they wait; they are logged and written with no start (#29).
    results = run_sim(tmp_path, SLURM_CONF, [
        row("1", "00:01", "00:01", "01:00", name="a", line=depends("afterok:2")),
        row("2", "00:02", "00:02", "01:00", name="b", line=depends("afterok:1")),
        row("3", "00:03", "00:03", "01:00", name="c"),
    ], header=HEADER)
    assert list(results.index) == ["3", "1", "2"]
    assert list(results.state) == ["COMPLETED", "DEPENDENCY", "DEPENDENCY"]
    assert results.loc[["1", "2"], "start"].isna().all()
    out = capsys.readouterr().out
    assert ("WARNING: 2 jobs had not started when the run ended at 2024-01-0" in out
            and "are in the results with no start:" in out)
    assert "2  waiting on a dependency: dependency not satisfied" in out
