#!/usr/bin/env python3
"""
Report how a FastSim run's output differs from a baseline run's.

Every behaviour-changing fix measures its output delta with this report
against the baseline it was made on (dev/202612101234-codebase-audit.md,
Phase 5, "Standard delta report"). Deltas depend on the order fixes land
in, so a report is only meaningful with the baseline it names: give the
baseline pickle under a name that carries its commit
(e.g. results/baseline_6b77a21.pkl).

Rows are matched by `uniq_id`. Rows whose `jid` starts with `resub_` (the
rest of a job after a node failure) are counted apart from the original
jobs. The report has:
- rows: original, resub_* and all, on each side, and how many only the
  candidate has (added) or only the baseline has (removed);
- starts: of the matched rows, how many started at a different time,
  earlier or later, and the size of the moves (median, p95, max); how many
  started on one side only;
- wait (start - submit, hours): mean, median and p95 over the original
  jobs and over all rows that started;
- window metrics: the simulator side of post_process.window_summary per
  cohort (waits counted up to sim_end, jobs not started by sim_end,
  bounded slowdown);
- multi-rack placements: jobs whose first nodes span more than one rack
  (partition.node_rack, the rule the simulator's same-rack wait uses).

Usage:
    python scripts/delta_report.py BASELINE.pkl CANDIDATE.pkl \\
        --sim-start 2024-09-01T00:00:00 --sim-end 2024-09-04T00:00:00

Always exits 0: it reports, it doesn't check (scripts/compare_results.py
checks that two runs are identical).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scheduler"))
import post_process as pp  # noqa: E402
from partition import node_rack  # noqa: E402

ROW_SETS = ("original", "resub_*", "all")
WINDOW_COLUMNS = ("jobs", "not_started", "mean_wait_h", "median_wait_h", "mean_bsld_started")


def _by_uniq_id(df):
    if not df["uniq_id"].is_unique:
        raise ValueError("uniq_id is not unique in a results file")
    return df.set_index("uniq_id", drop=False)


def _row_set(df, name):
    resub = pp._is_resub(df["jid"])
    if name == "original":
        return df[~resub]
    if name == "resub_*":
        return df[resub]
    return df


def row_counts(base, cand):
    """Per row set: rows in each, rows only in the candidate (added) and only in the baseline (removed)."""
    rows = {}
    for name in ROW_SETS:
        b, c = _row_set(base, name), _row_set(cand, name)
        rows[name] = {
            "baseline": len(b),
            "candidate": len(c),
            "added": len(c.index.difference(b.index)),
            "removed": len(b.index.difference(c.index)),
        }
    return pd.DataFrame(rows).T


def start_changes(base, cand):
    """How the starts of the rows in both runs moved."""
    common = base.index.intersection(cand.index)
    b, c = base.loc[common, "start"], cand.loc[common, "start"]
    both = b.notna() & c.notna()
    shift = (c - b)[both]
    moved = shift[shift != pd.Timedelta(0)]
    size = moved.abs()
    return {
        "matched": len(common),
        "changed": len(moved),
        "earlier": int((moved < pd.Timedelta(0)).sum()),
        "later": int((moved > pd.Timedelta(0)).sum()),
        "median_move": size.median() if len(size) else pd.NaT,
        "p95_move": size.quantile(0.95) if len(size) else pd.NaT,
        "max_move": size.max() if len(size) else pd.NaT,
        "started_in_baseline_only": int((b.notna() & c.isna()).sum()),
        "started_in_candidate_only": int((b.isna() & c.notna()).sum()),
    }


def wait_stats(df):
    """Mean, median and p95 of start - submit in hours over the rows that started, per row set."""
    rows = {}
    for name in ("original", "all"):
        part = _row_set(df, name)
        wait = (part["start"] - part["submit"]).dropna().dt.total_seconds() / 3600
        rows[name] = {"rows": len(wait), "mean_h": wait.mean(), "median_h": wait.median(),
                      "p95_h": wait.quantile(0.95)}
    return pd.DataFrame(rows).T


def multi_rack(df):
    """(jobs whose first nodes span more than one rack, jobs on more than one node)."""
    spans, multi_node = 0, 0
    changes = df["node_changes"] if "node_changes" in df else pd.Series([None] * len(df), index=df.index)
    for nodes, node_changes, start in zip(df["assigned_nodes"], changes, df["start"]):
        if pd.isnull(start) or not isinstance(nodes, (list, tuple, set)) or not nodes:
            continue
        first = pp._first_nodes(nodes, node_changes or [])
        if len(first) > 1:
            multi_node += 1
            if len({node_rack(nid) for nid in first}) > 1:
                spans += 1
    return spans, multi_node


def window_metrics(df, sim_start, sim_end):
    """The simulator side of post_process.window_summary, one row per cohort."""
    summary = pp.window_summary(df.reset_index(drop=True), sim_start, sim_end)
    return summary.xs("sim", level="source")[list(WINDOW_COLUMNS)]


def _side_by_side(base, cand):
    """One row per (row set or cohort, metric): baseline, candidate and their difference."""
    b, c = base.stack(future_stack=True), cand.stack(future_stack=True)
    return pd.DataFrame({"baseline": b, "candidate": c, "delta": c - b})


def _duration(td):
    """A duration as H:MM:SS (hours past 24 not folded into days)."""
    if pd.isnull(td):
        return "-"
    seconds = round(pd.Timedelta(td).total_seconds())
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def _num(v):
    if pd.isnull(v):
        return "-"
    if float(v).is_integer():
        return f"{int(v)}"
    return f"{v:.3f}"


def report(base_path, cand_path, sim_start, sim_end):
    """The delta report as text."""
    base = _by_uniq_id(pd.read_pickle(base_path))
    cand = _by_uniq_id(pd.read_pickle(cand_path))
    sim_start, sim_end = pd.Timestamp(sim_start), pd.Timestamp(sim_end)
    out = [
        f"Baseline:  {base_path}",
        f"Candidate: {cand_path}",
        f"Window:    {sim_start} to {sim_end}",
        "",
        "Rows (matched by uniq_id)",
        row_counts(base, cand).to_string(),
        "",
    ]

    s = start_changes(base, cand)
    out += [
        "Starts",
        f"  matched rows: {s['matched']}",
        f"  started at a different time: {s['changed']} "
        f"({s['earlier']} earlier, {s['later']} later)",
        f"  size of the moves: median {_duration(s['median_move'])}, "
        f"p95 {_duration(s['p95_move'])}, max {_duration(s['max_move'])}",
        f"  started in the baseline only: {s['started_in_baseline_only']}, "
        f"in the candidate only: {s['started_in_candidate_only']}",
        "",
        "Wait (start - submit, hours, rows that started)",
        _side_by_side(wait_stats(base), wait_stats(cand)).to_string(float_format=_num, na_rep="-"),
        "",
        "Window metrics (simulator side of the end-of-run summary; waits counted up to sim_end, hours)",
        _side_by_side(window_metrics(base, sim_start, sim_end),
                      window_metrics(cand, sim_start, sim_end)).to_string(float_format=_num, na_rep="-"),
        "",
    ]

    (b_spans, b_multi), (c_spans, c_multi) = multi_rack(base), multi_rack(cand)
    out += [
        "Multi-rack placements (first nodes span more than one rack)",
        f"  baseline:  {b_spans} of {b_multi} multi-node jobs",
        f"  candidate: {c_spans} of {c_multi} multi-node jobs",
        f"  delta:     {c_spans - b_spans:+d}",
    ]
    return "\n".join(out)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("baseline", help="baseline results .pkl (name it by its commit)")
    p.add_argument("candidate", help="candidate results .pkl")
    p.add_argument("--sim-start", required=True, help="the runs' sim_start, ISO datetime")
    p.add_argument("--sim-end", required=True, help="the runs' sim_end, ISO datetime")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    print(report(args.baseline, args.candidate, args.sim_start, args.sim_end))
    return 0


if __name__ == "__main__":
    sys.exit(main())
