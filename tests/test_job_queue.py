"""Tests for job_queue.py."""
from types import SimpleNamespace

import pytest

from job_queue import Dependency, Queue


def queue_with_jobs(*jobs):
    """A Queue holding only `all_jobs`, enough for _clean_dependencies."""
    queue = Queue.__new__(Queue)
    queue.all_jobs = list(jobs)
    return queue


def trace_job(jid, dependency=None):
    return SimpleNamespace(
        jid=jid, dependency=dependency, reason="None", ignore_in_eval=False
    )


def test_or_dependency_on_job_array_raises_not_implemented():
    # Job 20 depends on job 11 OR on array job 10 (tasks 10_0, 10_1). The
    # array comes last because Dependency keeps only the last condition of a
    # list (finding Q13, #18).
    dependent = trace_job("20", Dependency("afterok:11?afterok:10", "u", "n"))
    queue = queue_with_jobs(trace_job("10_0"), trace_job("10_1"), trace_job("11"), dependent)
    with pytest.raises(NotImplementedError, match="job array 10"):
        queue._clean_dependencies()


def test_and_dependency_on_job_array_expands_to_all_tasks():
    dependent = trace_job("20", Dependency("afterok:10", "u", "n"))
    queue = queue_with_jobs(trace_job("10_0"), trace_job("10_1"), dependent)
    queue._clean_dependencies()
    assert dependent.dependency.conditions == ("afterany", {"10_0", "10_1"})
