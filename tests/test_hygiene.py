"""Tests for the small fixes in #23 (hygiene and docs drift)."""
import datetime

import pytest

from controller import Controller
from logging_setup import setup_run_logs
from sim_inputs import JOB_HEADER, job, write_inputs


def make_controller(tmp_path, jobs, header=JOB_HEADER):
    config = write_inputs(tmp_path, jobs, header=header)
    output = tmp_path / "results.pkl"
    return Controller(config, str(output), run_logs=setup_run_logs(output))


def test_max_steps_runs_exactly_that_many_steps(tmp_path):
    # L5: the check was `>`, so the run stopped after max_steps + 1 steps.
    controller = make_controller(tmp_path, [job(str(i), i) for i in range(1, 9)])
    controller.run_sim(max_steps=3)
    assert controller.step_cnt == 3


def test_a_queued_reservation_without_a_record_is_an_error(tmp_path):
    # I3: _clean_reservations clears names with no record, so this can't
    # happen from a trace; if it does, say so instead of a bare KeyError.
    controller = make_controller(tmp_path, [job("1", 1)])
    controller.queue.reservations = {"ghost": [object()]}
    with pytest.raises(KeyError, match="no record in the reservation dump"):
        controller._sched_reservations(None)


def test_status_prints_again_after_a_jump_of_a_whole_day(tmp_path, capsys):
    # The check compared the hour of day, so 24 hours later it stayed quiet.
    controller = make_controller(tmp_path, [job("1", 1)])
    controller.time = datetime.datetime(2024, 1, 2, 5, 10)
    controller._print_stats()
    capsys.readouterr()

    controller.time = datetime.datetime(2024, 1, 2, 5, 50)  # same hour: quiet
    controller._print_stats()
    assert "FastSim Status" not in capsys.readouterr().out

    controller.time = datetime.datetime(2024, 1, 3, 5, 10)  # a day later
    controller._print_stats()
    assert "FastSim Status" in capsys.readouterr().out


def test_missing_reservation_records_are_counted_in_the_log(tmp_path, capsys):
    # Q11: the message never filled in its first placeholder.
    make_controller(
        tmp_path,
        [
            job("1", 1) + "|sbatch --reservation=gone job.sh",
            job("2", 2) + "|sbatch --reservation=gone job.sh",
            job("3", 3) + "|sbatch job.sh",
        ],
        header=JOB_HEADER + "|SubmitLine",
    )
    out = capsys.readouterr().out
    assert "Missing reservation records for 1 reservations: ignoring the reservation of 2 jobs" in out


def test_job_ids_shared_by_several_jobs_are_reported(tmp_path, capsys):
    # Q11: duplicate Job IDs were resolved silently (a TODO).
    make_controller(tmp_path, [job("1", 1), job("1", 2), job("2", 3)])
    assert "WARNING: 1 Job IDs are shared by more than one job" in capsys.readouterr().out


def test_het_job_components_take_consecutive_job_ids(tmp_path, capsys):
    # DR7: component 5+1 is job 6, as slurmctld numbers it.
    make_controller(tmp_path, [job("5+0", 1), job("5+1", 1), job("7", 2)])
    out = capsys.readouterr().out
    assert "2 heterogeneous JobIDs converted" in out
    assert "share a Job ID" not in out


def test_a_het_component_id_that_matches_another_job_is_reported(tmp_path, capsys):
    # DR7: if slurmctld skipped an ID, the sum can name another job.
    make_controller(tmp_path, [job("5+0", 1), job("5+1", 1), job("6", 2)])
    assert "WARNING: 1 heterogeneous job components share a Job ID" in capsys.readouterr().out
