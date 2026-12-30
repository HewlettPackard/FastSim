#!/usr/bin/env python3
"""
Check that no node is held by two jobs at once in a FastSim results pickle.

Each job's nodes over time are rebuilt from its final `assigned_nodes` and
its `node_changes` (#25, OUT1): a node that went down under the job was
swapped for a free one, `(time, removed, added)`, or removed when the job
shrank, `(time, removed, None)`. The job holds each node from `start`, or
from the time it was swapped in, until `end`, or until it was removed.

Usage:
    python scripts/check_placement.py results.pkl
    python scripts/check_placement.py results.pkl --ignore-changes

--ignore-changes treats every job as holding its final `assigned_nodes` from
start to end, as a check had to before `node_changes` existed; swapped jobs
then show as overlaps.

Needs pandas only. Exits 0 if no node is held twice, 1 otherwise (listing
up to 10 overlaps), 2 if the results have no `node_changes` column.
"""
import argparse
import sys
from collections import defaultdict

import pandas as pd

EXAMPLES = 10


def node_intervals(start, end, assigned_nodes, node_changes):
    """
    Return [(node, held_from, held_to)] for every node the job held.

    The job's first nodes are its final nodes with the changes undone, last
    change first.
    """
    nodes = set(assigned_nodes)
    for _, removed, added in reversed(node_changes):
        if added is not None:
            nodes.discard(added)
        nodes.add(removed)

    held = {node: start for node in nodes}
    intervals = []
    for time, removed, added in node_changes:
        time = pd.Timestamp(time)
        intervals.append((removed, held.pop(removed), time))
        if added is not None:
            held[added] = time
    intervals.extend((node, held_from, end) for node, held_from in held.items())
    return intervals


def overlaps(df, ignore_changes=False):
    """Return [(node, jid, jid, overlap_start, overlap_end)], sorted."""
    by_node = defaultdict(list)
    for row in df.itertuples(index=False):
        if not row.assigned_nodes or pd.isnull(row.start):
            continue
        if ignore_changes:
            intervals = [(node, row.start, row.end) for node in row.assigned_nodes]
        else:
            intervals = node_intervals(row.start, row.end, row.assigned_nodes, row.node_changes)
        for node, held_from, held_to in intervals:
            by_node[node].append((pd.Timestamp(held_from), pd.Timestamp(held_to), str(row.jid)))

    found = []
    for node, intervals in by_node.items():
        intervals.sort()
        latest_end, latest_jid = None, None
        for held_from, held_to, jid in intervals:
            if latest_end is not None and held_from < latest_end:
                found.append((node, latest_jid, jid, held_from, min(held_to, latest_end)))
            if latest_end is None or held_to > latest_end:
                latest_end, latest_jid = held_to, jid
    return sorted(found)


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("results", help="results pickle")
    parser.add_argument("--ignore-changes", action="store_true",
                        help="use the final assigned_nodes for each job's whole run")
    args = parser.parse_args()

    df = pd.read_pickle(args.results)
    if "node_changes" not in df.columns:
        print("no node_changes column: these results predate #25")
        sys.exit(2)

    changes = df.node_changes.map(len)
    swaps = df.node_changes.map(lambda c: sum(added is not None for _, _, added in c))
    print(f"{len(df)} jobs; {int((changes > 0).sum())} with node changes "
          f"({int(swaps.sum())} swaps, {int(changes.sum() - swaps.sum())} shrinks)")

    found = overlaps(df, ignore_changes=args.ignore_changes)
    if not found:
        print("OK: no node is held by two jobs at once")
        sys.exit(0)
    print(f"OVERLAPS: {len(found)} (node, earlier job, later job, from, to)")
    for overlap in found[:EXAMPLES]:
        print("  ", *overlap)
    sys.exit(1)


if __name__ == "__main__":
    main()
