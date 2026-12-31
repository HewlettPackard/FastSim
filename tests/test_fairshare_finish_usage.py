"""
Usage charged when a job finishes (#31: F5).

SLURM 24.05 charges a finishing job's usage up to its real end, including
time run past its time limit: the job-end update (priority_p_job_end, which
calls _apply_new_usage with adjust_for_end set) stops at job_ptr->end_time,
which both end paths set to the real end first (job_mgr.c:6063 for a job
that completes, :9301 for a job killed at its limit). The periodic update has
no cap. So a job is charged for its whole run, wherever the periodic
calculations fall.

Each test charges one job and checks its user's and the root's usage.
"""
from datetime import timedelta
from types import SimpleNamespace

import pytest

from test_fairshare_ties import T0, fair_tree


def one_user_tree():
    return fair_tree([("a", "root", 1)], [("u", "a", 1)])


def job(start, runtime, timelimit, nodes=2):
    return SimpleNamespace(
        nodes=nodes, start=start, end=start + runtime, endlimit=start + timelimit,
        assoc=("u", "p", "a"),
    )


def charged(tree, seconds_by_part, nodes=2):
    """Usage SLURM charges for runs of the given lengths: nodes * t * decay**t each."""
    d = tree.decay_constant
    return sum(nodes * t * d ** t for t in seconds_by_part)


def usages(tree):
    return tree.assocs[("u", "p", "a")].usage, tree.root_node.usage


def test_job_past_its_limit_is_charged_to_its_real_end():
    # Starts 10 s after the last calculation, limit 60 s, runs 90 s: all 90 s
    # are charged, not only the 60 s up to the limit.
    tree = one_user_tree()
    j = job(T0 + timedelta(seconds=10), timedelta(seconds=90), timedelta(seconds=60))
    tree.job_finish_usage_update(j, j.end)
    user, root = usages(tree)
    assert user == pytest.approx(charged(tree, [90]))
    assert root == user


def test_job_within_its_limit_is_charged_as_before():
    tree = one_user_tree()
    j = job(T0, timedelta(seconds=50), timedelta(seconds=60))
    tree.job_finish_usage_update(j, j.end)
    user, root = usages(tree)
    assert user == pytest.approx(charged(tree, [50]))
    assert root == user


def test_periodic_calc_inside_the_overrun_then_finish_charges_the_whole_run():
    # Limit 60 s, runs 90 s, a periodic calculation at 75 s (past the
    # limit). The calculation charges 0-75 s (no cap), and the finish
    # charges the remaining 15 s: no gap and no double count.
    tree = one_user_tree()
    j = job(T0, timedelta(seconds=90), timedelta(seconds=60))
    tree.fairshare_calc([j], T0 + timedelta(seconds=75))
    tree.job_finish_usage_update(j, j.end)
    user, root = usages(tree)
    assert user == pytest.approx(charged(tree, [75, 15]))
    assert root == user
