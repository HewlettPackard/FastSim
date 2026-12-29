"""Tests for job_queue.py."""
import datetime
from types import SimpleNamespace

import pytest

from job_queue import QOS, AssocLimit, Dependency, JobState, Queue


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
    # Job 20 depends on job 11 OR on array job 10 (tasks 10_0, 10_1).
    dependent = trace_job("20", Dependency("afterok:11?afterok:10", "u", "n"))
    queue = queue_with_jobs(trace_job("10_0"), trace_job("10_1"), trace_job("11"), dependent)
    with pytest.raises(NotImplementedError, match="job array 10"):
        queue._clean_dependencies()


def test_and_dependency_on_job_array_expands_to_all_tasks():
    dependent = trace_job("20", Dependency("afterok:10", "u", "n"))
    queue = queue_with_jobs(trace_job("10_0"), trace_job("10_1"), dependent)
    queue._clean_dependencies()
    assert dependent.dependency.conditions == [("afterany", {"10_0", "10_1"})]


def test_dependency_keeps_every_condition():
    # Q13: each condition used to overwrite the one before. As in SLURM, a
    # single '?' makes the whole list an OR list.
    dependency = Dependency("afterok:1:2,after:3,singleton", "u", "n")
    assert dependency.conditions == [("afterany", {"1", "2"}), ("after", {"3"})]
    assert dependency.singleton and dependency.delimiter == ","

    dependency = Dependency("afterok:1,afternotok:2?afterany:3", "u", "n")
    assert dependency.conditions == [("afterany", {"1"}), ("afterany", {"2"}), ("afterany", {"3"})]
    assert dependency.delimiter == "?"


def test_or_dependency_on_a_job_missing_from_the_trace_is_satisfied():
    # SLURM lifts a dependency on a job it has no record of; in an OR list
    # that one part is enough. Job 99 is not in the trace.
    dependent = trace_job("20", Dependency("afterok:99?afterok:11", "u", "n"))
    queue = queue_with_jobs(trace_job("11"), dependent)
    queue._clean_dependencies()
    assert dependent.dependency.conditions_met
    assert dependent.dependency.can_release([], [])


@pytest.mark.parametrize("dependency", ["afterok:98:99", "afterok:98,after:99", "afterok:98?afterok:99"])
def test_a_dependency_with_no_job_left_in_the_trace_is_removed(dependency):
    # Q16: jobs 98 and 99 are not in the trace. SLURM lifts the dependency;
    # a job that really waited on it is left out of the evaluation.
    waited = trace_job("20", Dependency(dependency, "u", "n"))
    waited.reason = "Dependency"
    other = trace_job("21", Dependency(dependency, "u", "n"))
    queue = queue_with_jobs(trace_job("11"), waited, other)
    queue._clean_dependencies()
    assert waited.dependency is None and waited.ignore_in_eval
    assert other.dependency is None and not other.ignore_in_eval


def test_a_dependency_with_a_job_left_or_a_singleton_is_kept():
    kept = trace_job("20", Dependency("afterok:99,after:11", "u", "n"))
    singleton = trace_job("21", Dependency("afterok:99,singleton", "u", "n"))
    queue = queue_with_jobs(trace_job("11"), kept, singleton)
    queue._clean_dependencies()
    assert kept.dependency.conditions == [("afterany", set()), ("after", {"11"})]
    assert singleton.dependency.singleton and not singleton.ignore_in_eval


class Target:
    """A job a dependency waits on; only its state matters."""

    def __init__(self, state):
        self.state = state


def dependency_on(dep_type, state):
    """A Dependency of dep_type on one job in the given state."""
    dependency = Dependency(f"{dep_type}:1", "u", "n")
    dependency.conditions = [(dependency.conditions[0][0], {Target(state)})]
    return dependency


@pytest.mark.parametrize("dep_type, state, released", [
    # SLURM: afterany when the job has terminated, cancelled included (Q2)
    ("afterany", JobState.COMPLETED, True),
    ("afterany", JobState.CANCELLED, True),
    ("afterany", JobState.RUNNING, False),
    ("afterany", JobState.PRIORITY, False),
    # afterok/afternotok are treated as afterany (Q10)
    ("afterok", JobState.CANCELLED, True),
    # SLURM: after when the job is no longer pending
    ("after", JobState.RUNNING, True),
    ("after", JobState.CANCELLED, True),
    ("after", JobState.DEPENDENCY, False),
    # a job rejected at submit is gone, which lifts the dependency (Q2)
    ("afterany", JobState.REJECTED, True),
    ("after", JobState.REJECTED, True),
])
def test_dependency_release_follows_slurm(dep_type, state, released):
    assert dependency_on(dep_type, state).can_release([], []) is released


def counting_qos(**limits):
    """A QOS tracking only the given limits (QOS's argument names)."""
    args = dict(grp_nodes=None, grp_jobs=None, grp_submit=None, usr_nodes=None, usr_jobs=None,
                assoc_jobs=None, usr_submit=None, assoc_submit=None)
    args.update(limits)
    qos = QOS("q", 0, **args)
    qos.set_assoc_limits({("u", "p", "a"): AssocLimit(None, None)})
    return qos


QOS_JOB = SimpleNamespace(user="u", assoc=("u", "p", "a"), nodes=1)


@pytest.mark.parametrize("limit, counter, check", [
    ("grp_jobs", "job_quota_remaining", "hold_job"),
    ("usr_jobs", "usr_job_quota_remaining", "hold_job"),
    ("assoc_jobs", "assoc_job_quota_remaining", "hold_job"),
    ("grp_submit", "submit_quota_remaining", "hold_job_submit"),
    ("usr_submit", "usr_submit_quota_remaining", "hold_job_submit"),
    ("assoc_submit", "assoc_submit_quota_remaining", "hold_job_submit"),
])
def test_a_negative_job_count_quota_still_holds(limit, counter, check):
    # Q3: `not remaining` is False at -1, so the limit stopped holding.
    qos = counting_qos(**{limit: 1})
    if isinstance(getattr(qos, counter), dict):
        getattr(qos, counter)[QOS_JOB.user if "usr" in counter else QOS_JOB.assoc] = -1
    else:
        setattr(qos, counter, -1)
    assert getattr(qos, check)(QOS_JOB)


@pytest.mark.parametrize("check, counter", [
    ("hold_job", "assoc_job_quota_remaining"),
    ("hold_job_submit", "assoc_submit_quota_remaining"),
])
def test_a_negative_association_quota_still_holds(check, counter):
    # Q3, AssocLimit's own counters.
    limit = AssocLimit(1, 1)
    setattr(limit, counter, -1)
    assert getattr(limit, check)(limit.tracked_limits)


class FakeJob:
    """Just enough of a Job for Queue.step's release and cancel paths."""

    def __init__(self, jid, prio, reservation="", cancel=None, dependency=None):
        self.jid, self.prio, self.reservation = jid, prio, reservation
        self.cancel, self.dependency = cancel, dependency
        self.state = JobState.DEPENDENCY if dependency else JobState.PRIORITY

    def priority(self, time):
        self.state = JobState.PRIORITY
        return self

    def cancel_job(self):
        self.state = JobState.CANCELLED
        return self

    def __repr__(self):
        return self.jid


class PrioritySorter:
    """Sorts by prio (highest last, as the real sorter does)."""

    def sort(self, queue, time):
        queue.sort(key=lambda job: job.prio)


def queue_between_submissions(queue=(), reservation_queue=(), waiting=(), to_cancel=()):
    """A Queue with no jobs left to submit, so step takes its early-return path."""
    queue_obj = Queue.__new__(Queue)
    queue_obj.priority_sorter = PrioritySorter()
    queue_obj.all_jobs = []
    queue_obj.queue = list(queue)
    queue_obj.reservations = {"r": list(reservation_queue)}
    queue_obj.waiting_dependency = list(waiting)
    queue_obj.qos_submit_held = {}
    queue_obj.jobs_to_cancel = list(to_cancel)
    queue_obj.rejected = []
    return queue_obj


def released_dependency():
    return SimpleNamespace(can_release=lambda pending, running: True)


def test_a_release_and_a_cancellation_in_one_step_still_sort_the_queue():
    # Q5: the release and the cancellation leave the queue's length
    # unchanged, which used to skip the sort and leave job c, the lowest
    # priority, at the end of the list: the top of the queue.
    now = datetime.datetime(2024, 1, 2)
    a, b = FakeJob("a", 2), FakeJob("b", 3, cancel=now)
    c = FakeJob("c", 1, dependency=released_dependency())
    queue = queue_between_submissions(queue=[a, b], waiting=[c], to_cancel=[b])
    queue.step(now, [])
    assert queue.queue == [c, a]


def test_a_release_into_a_reservation_queue_sorts_it_between_submissions():
    # Q5: the early-return path never sorted reservation queues.
    now = datetime.datetime(2024, 1, 2)
    a = FakeJob("a", 2, reservation="r")
    c = FakeJob("c", 1, reservation="r", dependency=released_dependency())
    queue = queue_between_submissions(reservation_queue=[a], waiting=[c])
    queue.step(now, [])
    assert queue.reservations["r"] == [c, a]
