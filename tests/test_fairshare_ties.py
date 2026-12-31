"""
Fair Tree ranking and ties (#31: R4 and F4).

The expected factors follow SLURM 24.05's _calc_tree_fs
(src/plugins/priority/multifactor/fair_tree.c):
- siblings sort by LevelFS, highest first, then users before accounts;
- a child ties only with its previous sibling, on exactly equal LevelFS (a
  user with no usage has LevelFS inf, and inf == inf);
- the first child of an account that tied with its previous sibling starts
  tied, so it shares the previous rank;
- tied users share a rank, and the next untied user's rank counts every user
  before it: factor = 1 - rank / (number of user associations).

Each test builds a small tree, charges usage, runs one fairshare calculation
and checks every user's factor.
"""
from datetime import datetime, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

from fairshare import FairTree

T0 = datetime(2024, 1, 2)
PARTITIONS = SimpleNamespace(partitions=["p"], partitions_by_name={"p": "p"})


def fair_tree(accounts, users):
    """accounts: (name, parent, shares); users: (user, account, shares), in dump order."""
    rows = [
        {"User": None, "Account": a, "ParentName": parent, "Partition": None, "Shares": shares}
        for a, parent, shares in accounts
    ] + [
        {"User": u, "Account": a, "ParentName": None, "Partition": None, "Shares": shares}
        for u, a, shares in users
    ]
    return FairTree(pd.DataFrame(rows), timedelta(minutes=5), timedelta(days=14), T0, set(), 0,
                    PARTITIONS)


def calc(tree, usage=None):
    """Charge usage {(user, account): node-seconds}, run one calculation, return the factors."""
    for (user, account), amount in (usage or {}).items():
        tree._update_usages(tree.assocs[(user, "p", account)], amount)
    tree.fairshare_calc([], T0)
    return {(u, a): node.fairshare_factor for (u, _, a), node in tree.assocs.items()}


def test_users_with_no_usage_tie():
    # R4: three idle users have LevelFS inf and tie at the top; the user
    # with usage comes after all three (rank 3 of 4).
    tree = fair_tree([("a", "root", 1)], [("u1", "a", 1), ("u2", "a", 1), ("u3", "a", 1),
                                          ("u4", "a", 1)])
    f = calc(tree, {("u4", "a"): 100.0})
    assert f[("u1", "a")] == f[("u2", "a")] == f[("u3", "a")] == 1.0
    assert f[("u4", "a")] == pytest.approx(1 - 3 / 4)


def test_no_tie_across_accounts_that_do_not_tie():
    # F4: account a has no usage (LevelFS inf), account b has usage (LevelFS
    # 0.5), so a and b don't tie. b's idle user b2 is first in b and untied:
    # it ranks after a's two users (rank 2), not tied with them, although
    # both have LevelFS inf.
    tree = fair_tree(
        [("a", "root", 1), ("b", "root", 1)],
        [("a1", "a", 1), ("a2", "a", 1), ("b1", "b", 1), ("b2", "b", 1)],
    )
    f = calc(tree, {("b1", "b"): 100.0})
    assert f[("a1", "a")] == f[("a2", "a")] == 1.0
    assert f[("b2", "b")] == pytest.approx(1 - 2 / 4)
    assert f[("b1", "b")] == pytest.approx(1 - 3 / 4)


def test_first_child_of_a_tied_account_shares_the_previous_rank():
    # Accounts a and b have equal shares and equal usage, so equal LevelFS:
    # they tie. b sorts first (name order among ties); its users have equal
    # usage and tie at rank 0. a starts tied (account_tied), so its first
    # user a1 shares rank 0 although its own LevelFS (2.0) differs from
    # b2's (1.0); a2 is untied and ranks after the three users before it.
    tree = fair_tree(
        [("a", "root", 1), ("b", "root", 1)],
        [("a1", "a", 1), ("a2", "a", 1), ("b1", "b", 1), ("b2", "b", 1)],
    )
    f = calc(tree, {("a1", "a"): 10.0, ("a2", "a"): 30.0, ("b1", "b"): 20.0, ("b2", "b"): 20.0})
    assert f[("b1", "b")] == f[("b2", "b")] == f[("a1", "a")] == 1.0
    assert f[("a2", "a")] == pytest.approx(1 - 3 / 4)


def test_users_sort_before_accounts_at_equal_levelfs():
    # Account p holds user pu and sub-account zsub with equal shares and
    # usage, so they tie. The user goes first (rank 0, although "zsub" sorts
    # first by name), and zsub's first user s1 is then tied with it.
    tree = fair_tree(
        [("p", "root", 1), ("zsub", "p", 1)],
        [("pu", "p", 1), ("s1", "zsub", 1), ("s2", "zsub", 1)],
    )
    f = calc(tree, {("pu", "p"): 10.0, ("s1", "zsub"): 2.0, ("s2", "zsub"): 8.0})
    assert f[("pu", "p")] == f[("s1", "zsub")] == 1.0
    assert f[("s2", "zsub")] == pytest.approx(1 - 2 / 3)


def test_ties_are_exact():
    # SLURM compares LevelFS with ==. u1's and u2's usage differ by 1e-13
    # of u2's, so their LevelFS differ by about that much, and they don't tie.
    tree = fair_tree([("a", "root", 1)], [("u1", "a", 1), ("u2", "a", 1), ("u3", "a", 1)])
    f = calc(tree, {("u1", "a"): 1.0, ("u2", "a"): 1.0 + 1e-13, ("u3", "a"): 5.0})
    assert f[("u1", "a")] == 1.0
    assert f[("u2", "a")] == pytest.approx(1 - 1 / 3)
    assert f[("u3", "a")] == pytest.approx(1 - 2 / 3)


def test_first_calculation_sorts_before_any_usage():
    # A user with no shares has LevelFS 0 and ranks last, even before any
    # usage is charged and although it comes first in the dump.
    tree = fair_tree([("a", "root", 1)], [("z", "a", 0), ("u1", "a", 1), ("u2", "a", 1)])
    f = calc(tree)
    assert f[("u1", "a")] == f[("u2", "a")] == 1.0
    assert f[("z", "a")] == pytest.approx(1 - 2 / 3)
