# MIT License
#
# Copyright (c) 2023-2025 Hewlett Packard Enterprise Development LP 
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""
Post-process a FastSim results pickle into the dataframes the figures use.

The results hold one row per job the simulator ran: every trace job, plus a
``resub_*`` job for the rest of the work of a job a node went down under
(``resub_<jid>`` for a one-node job that was ended, ``resub_<jid>_<node>``
for the node a multi-node job lost when it shrank). From them:

- ``true_jobs_df``: one row per trace job, with its trace times;
- ``sim_jobs_df``: one row per trace job, with its simulated times (its
  ``resub_*`` pieces folded in: end is its last piece's end);
- ``sim_segments_df``: one row per stretch of a simulated job (or piece)
  during which its node set did not change, for node use and power;
- ``compare_df``: one row per trace job, trace and simulated side by side;
- ``summary``: per cohort, for the trace and the sim, the number of jobs,
  how many had not started by ``sim_end``, and waits counted up to
  ``sim_end`` (``window_summary``; also printed at the end of a run);
- with ``--predicted-power``, the sim's predicted power over time, from its
  segments and the power plug-in's prediction file (#60).

Every frame has a ``cohort`` (#26, PP3):

- ``running_at_start``: running at ``sim_start``. The simulator starts them
  at ``sim_start``; post-processing restores their real submit and start.
  They have no wait in the window, so they are left out of wait metrics.
- ``queued_at_start``: queued at ``sim_start``. Their real submit is
  restored, so ``wait_time`` includes the wait before the window, which the
  trace and the sim share; ``window_wait_time`` counts from ``sim_start``.
- ``window``: submitted in the window.

``window_wait_time`` is the same rule for the trace and the sim (#29's
decision): ``min(start, sim_end) - max(submit, sim_start)``, in seconds, with
``started_by_end`` saying whether the job started by ``sim_end``. A job
with no start counts as not started.
"""

import ast
import argparse
from itertools import groupby
from pathlib import Path
from datetime import datetime

import pandas as pd

COHORTS = ("window", "queued_at_start", "running_at_start")

# data_reader.py builds the initial state by giving jobs running at sim_start
# a submit of sim_start - 1 s and jobs queued at sim_start one of
# sim_start + 5 s, keeping their real submit in submit_priority.
RUNNING_AT_START_SUBMIT = pd.Timedelta(seconds=-1)
QUEUED_AT_START_SUBMIT = pd.Timedelta(seconds=5)

# The config's default bd_threshold: the shortest runtime bounded slowdown
# divides by.
DEFAULT_BD_THRESHOLD = pd.Timedelta(minutes=60)


# ----------------------------
# Helpers
# ----------------------------
def _ensure_dt(df: pd.DataFrame, cols):
    for c in cols:
        if c in df.columns and not pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = pd.to_datetime(df[c], errors="coerce")


def _ensure_td(df: pd.DataFrame, cols):
    for c in cols:
        if c in df.columns and not pd.api.types.is_timedelta64_dtype(df[c]):
            df[c] = pd.to_timedelta(df[c], errors="coerce")


def _is_resub(jids: pd.Series) -> pd.Series:
    return jids.astype(str).str.startswith("resub_")


def root_jid(jid, roots):
    """
    Return the trace job a results row belongs to.

    A trace job's row is its own root. A ``resub_*`` job is named
    ``resub_<parent>`` or ``resub_<parent>_<node>``, and a parent can be a
    ``resub_*`` job itself, so the root is the longest ``_``-separated prefix
    of the name, without its ``resub_`` prefixes, that is one of ``roots``
    (the trace jobs' IDs). Matching against the jobs that exist, rather than
    parsing the name, keeps array suffixes (``123_7``) and node names apart.
    A name with no such prefix is returned without its ``resub_`` prefixes.
    """
    name = str(jid)
    if not name.startswith("resub_"):
        return name
    while name.startswith("resub_"):
        name = name[len("resub_"):]
    candidate = name
    while candidate not in roots and "_" in candidate:
        candidate = candidate.rsplit("_", 1)[0]
    return candidate if candidate in roots else name


def _first_nodes(assigned_nodes, node_changes):
    """A job's first nodes: its final nodes with its changes undone, last first."""
    nodes = set(assigned_nodes)
    for _, removed, added in reversed(node_changes):
        if added is not None:
            nodes.discard(added)
        nodes.add(removed)
    return nodes


def node_intervals(start, end, assigned_nodes, node_changes):
    """
    Return [(node, held_from, held_to)] for every node the job held.

    ``node_changes`` (#25) lists ``(time, removed, added)``: a swap, or a
    shrink when ``added`` is None. The job holds each node from ``start``, or
    from the time it was swapped in, until ``end``, or until it was removed.
    """
    held = {node: start for node in _first_nodes(assigned_nodes, node_changes)}
    intervals = []
    for time, removed, added in node_changes:
        time = pd.Timestamp(time)
        intervals.append((removed, held.pop(removed), time))
        if added is not None:
            held[added] = time
    intervals.extend((node, held_from, end) for node, held_from in held.items())
    return intervals


def node_stretches(start, end, assigned_nodes, node_changes):
    """
    Return [(from, to, nodes)]: the job's node set over time, one entry per
    stretch during which it did not change, ``nodes`` a sorted list.

    Changes at the same time are applied together. A job with no time
    between ``start`` and ``end`` has one stretch.
    """
    nodes = _first_nodes(assigned_nodes, node_changes)
    stretches = []
    since = start
    for time, changes in groupby(node_changes, key=lambda change: change[0]):
        time = pd.Timestamp(time)
        if time > since:
            stretches.append((since, time, sorted(nodes)))
            since = time
        for _, removed, added in changes:
            nodes.discard(removed)
            if added is not None:
                nodes.add(added)
    if end > since or not stretches:
        stretches.append((since, end, sorted(nodes)))
    return stretches


def window_wait(submit, start, cohort, sim_start, sim_end):
    """
    Return (wait in seconds, started by sim_end) for each job.

    The wait is ``min(start, sim_end) - max(submit, sim_start)``; a job with
    no start has waited until ``sim_end``. Jobs running at sim start have no
    wait in the window (NaN).
    """
    started = start.notna() & (start <= sim_end)
    until = start.where(started, sim_end)
    since = submit.where(submit >= sim_start, sim_start)
    wait = (until - since).dt.total_seconds()
    wait = wait.where(cohort != "running_at_start")
    return wait, started


# ----------------------------
# Preparation
# ----------------------------
def prepare_jobs_df(jobs_df: pd.DataFrame, sim_start: pd.Timestamp) -> pd.DataFrame:
    """
    Return a copy of the results with ``root_jid`` and ``cohort`` added, and
    the initial-state jobs' real times restored. ``root_jid`` is the results'
    ``trace_jid``, or for results without it, found from the names
    (``root_jid()``).

    Initial-state jobs are the trace jobs with a ``submit_priority`` (their
    real submit; data_reader.py sets it for them only). Their submit is
    sim_start - 1 s if running at sim start, sim_start + 5 s if queued, so a
    ``sim_start`` that does not fit the run raises ValueError. Their
    ``submit`` and ``true_submit`` become the real submit; jobs running at
    sim start also get their real ``start``, and ``runtime`` and ``reqtime``
    grow by the time they had run before sim start. A ``resub_*`` piece has its root's cohort.
    """
    df = jobs_df.copy()
    for col in ("node_timeline", "node_changes"):
        if col in df.columns:
            df[col] = df[col].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
        else:
            df[col] = [[] for _ in range(len(df))]
    _ensure_dt(df, ["true_submit", "true_job_start", "submit", "start", "end", "submit_priority"])
    _ensure_td(df, ["runtime", "reqtime"])

    resub = _is_resub(df["jid"])
    if "trace_jid" in df.columns:
        # The simulator records it (#60)
        df["root_jid"] = df["trace_jid"].astype(str)
    else:
        # Results from before #60: from the resub_* names
        roots = set(df.loc[~resub, "jid"].astype(str))
        df["root_jid"] = [root_jid(jid, roots) for jid in df["jid"]]

    if "submit_priority" in df.columns:
        initial = ~resub & df["submit_priority"].notna()
    else:
        initial = pd.Series(False, index=df.index)
    running = initial & (df["submit"] == sim_start + RUNNING_AT_START_SUBMIT)
    queued = initial & (df["submit"] == sim_start + QUEUED_AT_START_SUBMIT)
    stray = initial & ~running & ~queued
    if stray.any():
        raise ValueError(
            f"{int(stray.sum())} of the {int(initial.sum())} jobs in the initial state "
            f"have a submit that does not fit sim_start {sim_start} (expected "
            f"{sim_start + RUNNING_AT_START_SUBMIT} or {sim_start + QUEUED_AT_START_SUBMIT}): "
            "use the run's own sim_start"
        )

    cohort = pd.Series("window", index=df.index, dtype=object)
    cohort[running] = "running_at_start"
    cohort[queued] = "queued_at_start"
    root_cohort = dict(zip(df.loc[~resub, "root_jid"], cohort[~resub]))
    df["cohort"] = [c if not r else root_cohort.get(j, "window")
                    for c, r, j in zip(cohort, resub, df["root_jid"])]

    df.loc[initial, "true_submit"] = df.loc[initial, "submit_priority"]
    df.loc[initial, "submit"] = df.loc[initial, "submit_priority"]
    ran_before = sim_start - df.loc[running, "true_job_start"]
    df.loc[running, "runtime"] = df.loc[running, "runtime"] + ran_before
    # The simulator holds their remaining time limit (R9, #28)
    df.loc[running, "reqtime"] = df.loc[running, "reqtime"] + ran_before
    df.loc[running, "start"] = df.loc[running, "true_job_start"]
    return df


# ----------------------------
# Builders
# ----------------------------
_JOB_COLUMNS = [
    "jid", "root_jid", "cohort", "user", "account", "reqtime", "nodes",
    "submit", "start", "end", "runtime", "partition", "qos", "reservation",
    "node_power", "reason", "ignore_in_eval",
]


def _trace_jobs(df):
    """The trace jobs' rows, with ``nodes`` the count each started with (a
    shrink lowers the results' ``nodes``; ``node_timeline`` starts with the
    first count)."""
    df = df[~_is_resub(df["jid"])].copy()
    df["nodes"] = [timeline[0][1] if len(timeline) else nodes
                   for timeline, nodes in zip(df["node_timeline"], df["nodes"])]
    return df


def build_true_jobs_df(jobs_df: pd.DataFrame, sim_start, sim_end) -> pd.DataFrame:
    """
    One row per trace job, with its trace times and the node count it
    started with. ``jobs_df`` from ``prepare_jobs_df``.
    """
    df = _trace_jobs(jobs_df).rename(columns={"submit": "sim_submit", "start": "sim_job_start"})
    df = df.rename(columns={"true_submit": "submit", "true_job_start": "start"})
    df["end"] = df["start"] + df["runtime"]
    out = df[[c for c in _JOB_COLUMNS if c in df.columns]].copy()
    out["wait_time"] = (out["start"] - out["submit"]).dt.total_seconds()
    out["window_wait_time"], out["started_by_end"] = window_wait(
        out["submit"], out["start"], out["cohort"], sim_start, sim_end
    )
    out = out.sort_values("submit", kind="stable").set_index("submit")
    out["submit"] = out.index
    return out


def build_sim_jobs_df(jobs_df: pd.DataFrame, sim_start, sim_end) -> pd.DataFrame:
    """
    One row per trace job, with its simulated times. ``jobs_df`` from
    ``prepare_jobs_df``.

    ``start`` is the job's first start; ``end`` is the last end of the job
    and its ``resub_*`` pieces; ``nodes`` is the count it started with (a
    shrink lowers the results' ``nodes``); ``pieces`` counts the job and its
    pieces. ``runtime`` is ``end - start``; ``runtime_orig`` is the job's
    work as the results give it.
    """
    last_end = jobs_df.groupby("root_jid")["end"].max()
    pieces = jobs_df.groupby("root_jid").size()
    df = _trace_jobs(jobs_df)
    df["end"] = df["root_jid"].map(last_end)
    out = df[[c for c in _JOB_COLUMNS if c in df.columns]].copy()
    out["pieces"] = out["root_jid"].map(pieces)
    out["runtime_orig"] = out["runtime"]
    out["runtime"] = out["end"] - out["start"]
    out["wait_time"] = (out["start"] - out["submit"]).dt.total_seconds()
    out["window_wait_time"], out["started_by_end"] = window_wait(
        out["submit"], out["start"], out["cohort"], sim_start, sim_end
    )
    out = out.sort_values("submit", kind="stable").set_index("submit")
    out["submit"] = out.index
    return out


_SEGMENT_COLUMNS = [
    "root_jid", "jid", "piece", "segment", "cohort", "submit", "start", "end",
    "nodes", "assigned_nodes", "runtime", "user", "account", "partition", "qos",
    "reservation", "node_power",
]


def build_sim_segments_df(jobs_df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per stretch of each simulated job or ``resub_*`` piece during
    which its node set did not change (``node_stretches``), for node use and
    power over time. ``jobs_df`` from ``prepare_jobs_df``.

    ``piece`` is "job" or "resub"; ``segment`` numbers a trace job's
    stretches, its pieces' included, in start order; ``nodes`` is the
    stretch's node count. ``submit`` and ``runtime`` are the job's or
    piece's own (its submit and its work), on each of its stretches, so its
    first stretch also gives its time on the queue. Rows with no start are
    skipped.
    """
    rows = []
    for job in jobs_df.to_dict("records"):
        if pd.isnull(job["start"]):
            continue
        piece = "resub" if str(job["jid"]).startswith("resub_") else "job"
        for held_from, held_to, nodes in node_stretches(
            job["start"], job["end"], job["assigned_nodes"], job["node_changes"]
        ):
            rows.append({
                **{c: job.get(c) for c in _SEGMENT_COLUMNS},
                "piece": piece, "start": held_from, "end": held_to,
                "nodes": len(nodes), "assigned_nodes": nodes,
            })
    out = pd.DataFrame(rows, columns=_SEGMENT_COLUMNS)
    _ensure_dt(out, ["start", "end"])
    out = out.sort_values(["root_jid", "start", "jid"], kind="stable")
    out["segment"] = out.groupby("root_jid").cumcount()
    return out.sort_values(["start", "jid"], kind="stable").reset_index(drop=True)


def read_predicted_power(path) -> pd.Series:
    """
    Read a predicted-power pickle (the power plug-in's ``predicted_power``
    parameter: columns ``job_array_id`` and ``predicted_power``, W per node)
    into a Series of predicted power indexed by job ID as text.
    """
    df = pd.read_pickle(path)
    return pd.Series(df["predicted_power"].to_numpy(), index=df["job_array_id"].astype(str))


def build_predicted_power_df(sim_segments_df: pd.DataFrame, predicted_power: pd.Series):
    """
    The sim's predicted power over time (#60): at each segment start and end,
    the sum over running segments of the trace job's predicted power per node
    times the segment's node count, in MW (``predicted_power_usage``, as the
    power log had it before #60). One row per time it changes.

    Returns the frame and the number of trace jobs left out because they have
    no prediction (missing or NaN).
    """
    watts = sim_segments_df["root_jid"].astype(str).map(predicted_power)
    known = watts.notna()
    segments = sim_segments_df[known]
    mw = (watts[known] * segments["nodes"] / 1e6).to_numpy()
    events = pd.DataFrame({
        "time": pd.concat([segments["start"], segments["end"]], ignore_index=True),
        "delta": list(mw) + list(-mw),
    })
    # Events at the same time are summed first, so the series doesn't
    # depend on their order (as in plotting's power figures).
    series = events.groupby("time")["delta"].sum().cumsum()
    out = pd.DataFrame({"time": series.index, "predicted_power_usage": series.to_numpy()})
    missing = sim_segments_df.loc[~known, "root_jid"].nunique()
    return out, missing


def build_compare_df(true_jobs_df: pd.DataFrame, sim_jobs_df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per trace job: its trace and simulated times side by side.

    Waits are in seconds: ``true_wait_time`` and ``sim_wait_time`` from the
    (trace) submit, ``true_window_wait_time`` and ``sim_window_wait_time``
    counted up to sim_end (see ``window_wait``). The sim wait counts from
    ``submit``, the trace submit for every job, also one held at a QOS
    submit limit (#25; its release time is ``resubmit``).
    """
    true = true_jobs_df.reset_index(drop=True)[
        ["root_jid", "submit", "start", "end", "wait_time", "window_wait_time", "started_by_end"]
    ].rename(columns={
        "submit": "true_submit", "start": "true_job_start", "end": "true_job_end",
        "wait_time": "true_wait_time", "window_wait_time": "true_window_wait_time",
        "started_by_end": "true_started_by_end",
    })
    sim = sim_jobs_df.reset_index(drop=True).rename(columns={
        "wait_time": "sim_wait_time", "window_wait_time": "sim_window_wait_time",
        "started_by_end": "sim_started_by_end", "runtime": "sim_runtime",
        "runtime_orig": "runtime",
    })
    comp = sim.merge(true, on="root_jid", how="inner", validate="one_to_one")
    cols = [
        "jid", "cohort", "user", "account", "reqtime", "nodes", "true_submit",
        "true_job_start", "submit", "start", "end", "runtime", "partition",
        "reservation", "qos", "ignore_in_eval", "true_job_end", "true_wait_time",
        "sim_wait_time", "true_window_wait_time", "sim_window_wait_time",
        "true_started_by_end", "sim_started_by_end",
    ]
    comp = comp[[c for c in cols if c in comp.columns]]
    return comp.sort_values(["true_submit", "submit", "jid"], kind="stable").reset_index(drop=True)


# ----------------------------
# Summary
# ----------------------------
def _side_summary(df, runtime_col, bd_threshold):
    started = df["started_by_end"] & df["window_wait_time"].notna()
    runtime = df[runtime_col]
    response = pd.to_timedelta(df["window_wait_time"], unit="s") + runtime
    floor = runtime.where(runtime > bd_threshold, bd_threshold)
    slowdown = (response / floor).clip(lower=1)
    wait_h = df["window_wait_time"] / 3600
    return {
        "jobs": len(df),
        "not_started": int((~df["started_by_end"]).sum()),
        "mean_wait_h": wait_h.mean(),
        "median_wait_h": wait_h.median(),
        "mean_bsld_started": slowdown[started].mean(),
    }


def summarise(true_jobs_df, sim_jobs_df, bd_threshold=DEFAULT_BD_THRESHOLD) -> pd.DataFrame:
    """
    Per cohort, for the trace and the sim: number of jobs, how many had not
    started by sim_end, mean and median wait counted up to sim_end (hours),
    and mean bounded slowdown over the jobs that started by sim_end
    (``max((wait + runtime) / max(runtime, bd_threshold), 1)``, with the
    job's trace runtime). ``ignore_in_eval`` jobs are skipped. Jobs running
    at sim start have no wait in the window, so their waits are NaN.
    """
    rows = []
    for cohort in COHORTS:
        for source, df, runtime_col in (("trace", true_jobs_df, "runtime"),
                                        ("sim", sim_jobs_df, "runtime_orig")):
            part = df[(df["cohort"] == cohort) & ~df["ignore_in_eval"].astype(bool)]
            rows.append({"cohort": cohort, "source": source,
                         **_side_summary(part, runtime_col, bd_threshold)})
    return pd.DataFrame(rows).set_index(["cohort", "source"])


def window_summary(results_df, sim_start, sim_end, bd_threshold=DEFAULT_BD_THRESHOLD) -> pd.DataFrame:
    """``summarise`` for a results DataFrame as the simulator writes it."""
    sim_start, sim_end = pd.Timestamp(sim_start), pd.Timestamp(sim_end)
    if results_df.empty:
        empty = pd.DataFrame(columns=["cohort", "ignore_in_eval", "started_by_end",
                                      "window_wait_time", "runtime", "runtime_orig"])
        empty["runtime"] = empty["runtime_orig"] = pd.to_timedelta(empty["runtime"])
        return summarise(empty, empty, bd_threshold)
    jobs = prepare_jobs_df(results_df, sim_start)
    return summarise(build_true_jobs_df(jobs, sim_start, sim_end),
                     build_sim_jobs_df(jobs, sim_start, sim_end), bd_threshold)


def format_summary(summary: pd.DataFrame) -> str:
    """The summary as a text table (NaN shown as -)."""
    return (
        "Waits counted up to sim_end, in hours, for jobs submitted in the window "
        "(from submit) and queued at sim start (from sim_start); bounded slowdown "
        "over jobs started by sim_end; ignore_in_eval jobs skipped.\n"
        + summary.to_string(float_format=lambda v: f"{v:.2f}", na_rep="-")
    )


# ----------------------------
# Orchestrator
# ----------------------------
# By default outputs go in the repo's own processed_results/ (ignored by
# git), wherever the script is run from.
DEFAULT_OUT_ROOT = Path(__file__).resolve().parent.parent / "processed_results"


def run(
    sim_start: pd.Timestamp,
    sim_end: pd.Timestamp,
    results_fp: Path,
    out_root: Path | None = None,
    bd_threshold: pd.Timedelta = DEFAULT_BD_THRESHOLD,
    predicted_power_fp: Path | None = None,
) -> Path:
    """Post-process a results pickle; return the directory the outputs went to.

    The outputs go in a new ``<results stem>_<timestamp>`` directory under
    ``out_root`` (default: the repo's ``processed_results/``):
    ``jobs_df_processed.pkl`` (the results with ``root_jid``, ``cohort`` and
    the initial-state jobs' real times), ``true_jobs_df.pkl``,
    ``sim_jobs_df.pkl``, ``sim_segments_df.pkl``, ``compare_df.pkl`` and
    ``summary.csv``, and with ``predicted_power_fp``, ``sim_predicted_power.csv``
    (``build_predicted_power_df``). ``sim_start`` and ``sim_end`` must be the
    run's own.
    """
    sim_start, sim_end = pd.Timestamp(sim_start), pd.Timestamp(sim_end)
    jobs_df = prepare_jobs_df(pd.read_pickle(results_fp), sim_start)

    true_jobs_df = build_true_jobs_df(jobs_df, sim_start, sim_end)
    sim_jobs_df = build_sim_jobs_df(jobs_df, sim_start, sim_end)
    sim_segments_df = build_sim_segments_df(jobs_df)
    compare_df = build_compare_df(true_jobs_df, sim_jobs_df)
    summary = summarise(true_jobs_df, sim_jobs_df, bd_threshold)

    # --- Save to timestamped results dir
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(out_root or DEFAULT_OUT_ROOT) / f"{Path(results_fp).stem}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs_df.to_pickle(out_dir / "jobs_df_processed.pkl")
    true_jobs_df.to_pickle(out_dir / "true_jobs_df.pkl")
    sim_jobs_df.to_pickle(out_dir / "sim_jobs_df.pkl")
    sim_segments_df.to_pickle(out_dir / "sim_segments_df.pkl")
    compare_df.to_pickle(out_dir / "compare_df.pkl")
    summary.to_csv(out_dir / "summary.csv")
    if predicted_power_fp:
        predicted, missing = build_predicted_power_df(sim_segments_df, read_predicted_power(predicted_power_fp))
        predicted.to_csv(out_dir / "sim_predicted_power.csv", index=False)
        print(f"Predicted power over time: {missing} jobs without a predicted power left out")

    print(format_summary(summary))
    print(f"Saved dataframes to: {out_dir.resolve()}")
    return out_dir


# ----------------------------
# CLI
# ----------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Post-process simulation results")
    p.add_argument("--sim-start", required=True, help="the run's sim_start, ISO datetime, e.g. 2024-09-01T00:00:00")
    p.add_argument("--sim-end", required=True, help="the run's sim_end, ISO datetime, e.g. 2024-09-15T00:00:00")
    p.add_argument("--results-fp", required=True, help="Path to results .pkl (input)")
    p.add_argument(
        "--out-root",
        help="Directory to create the <results stem>_<timestamp> output directory in "
        "(default: processed_results/ in the repo, wherever this is run from)",
    )
    p.add_argument(
        "--bd-threshold", type=float, default=DEFAULT_BD_THRESHOLD.total_seconds() / 60,
        help="shortest runtime, in minutes, bounded slowdown divides by (the config's bd_threshold; default 60)",
    )
    p.add_argument(
        "--predicted-power",
        help="the power plug-in's predicted_power pickle; writes the sim's predicted power over time "
        "(sim_predicted_power.csv)",
    )
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    sim_start = pd.to_datetime(args.sim_start)
    sim_end = pd.to_datetime(args.sim_end)
    results_fp = Path(args.results_fp)

    if not results_fp.exists():
        raise FileNotFoundError(f"Input results file not found: {results_fp}")

    run(sim_start=sim_start, sim_end=sim_end, results_fp=results_fp, out_root=args.out_root,
        bd_threshold=pd.Timedelta(minutes=args.bd_threshold), predicted_power_fp=args.predicted_power)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
