"""
Power-aware site factor: a site-factor plug-in for FastSim (#20).

A site-factor plug-in adds a site-defined term to each job's multifactor
priority, without a weight, as SLURM's PrioritySiteFactorPlugin does (see
scheduler/site_factor.py for the interface). This one favours jobs by their
predicted power per node, depending on the time of day:

- before `boost_start`: favour high-power jobs;
- from `boost_start` to `boost_end` (the lead-in): blend towards low-power
  jobs, in proportion to how much of the job's predicted runtime falls in
  the penalty window from `boost_end` to midnight (raised to `alpha`);
- from `boost_end`: favour low-power jobs.

The preference is in [0, 1] and the site factor is `max_points` times it.
Power is normalised to [0, 1] over [p_min, p_max] (W per node, clamped).

The predictions are the plug-in's own input, as a SLURM site-factor plug-in
reads any outside data itself (#60): two pickles, each with a `job_array_id`
column (the trace's JobID, e.g. 1234567 or 1234567_3) and a `predicted_power`
(W per node) or `predicted_runtime` (s) column. A job is looked up by
`job.trace_jid`, so a job split off when a node goes down (resub_*) gets its
original job's predictions. Relative paths are read from the repo root, as
the plug-in path is.

Every job gets a value. If a job has no predicted power, the plug-in uses
the mean measured power per node of the jobs that ended in the last
`fallback_window_hours` (weighted by node-seconds), or `fallback_power`
before any job has ended. If it has no predicted runtime, it uses the job's
time limit. Both use only what is known at the time.

Config:

    PrioritySiteFactorPlugin: plugins/power_site_factor.py
    PrioritySiteFactorParameters:
      predicted_power: power_data/predicted_power.pkl
      predicted_runtime: power_data/predicted_runtime.pkl
      max_points: 764730000
      p_min: 0
      p_max: 800
      alpha: 2
      boost_start: 5
      boost_end: 15
      fallback_window_hours: 24   # optional (default 24)
      fallback_power: 600         # optional (default: the config's Pdefault)
"""
from collections import deque
from datetime import timedelta
import math
from pathlib import Path

import pandas as pd

from site_factor import REPO_ROOT

PREDICTIONS = ("predicted_power", "predicted_runtime")
REQUIRED = PREDICTIONS + ("max_points", "p_min", "p_max", "alpha", "boost_start", "boost_end")
OPTIONAL = ("fallback_window_hours", "fallback_power")


def create(parameters, config):
    return PowerSiteFactor(parameters, config)


def _number(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"power_site_factor: {name} must be a number, not {value!r}")
    return float(value)


def load_predictions(name, path):
    """
    Read a prediction pickle into {job ID as text: value}.

    IDs are matched as text: a trace read by pandas can hold both int and
    str JobIDs (#19, DR6).
    """
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"power_site_factor: {name}: no file at {path}")
    df = pd.read_pickle(path)
    missing = [column for column in ("job_array_id", name) if column not in df.columns]
    if missing:
        raise ValueError(f"power_site_factor: {name}: {path} has no {', '.join(missing)} column")
    ids = df["job_array_id"].astype(str)
    if ids.duplicated().any():
        raise ValueError(f"power_site_factor: {name}: {path} lists a job more than once")
    return dict(zip(ids, df[name].tolist()))


def _known(value):
    """True for a usable prediction: not missing (None or NaN)."""
    return value is not None and value == value


class PowerSiteFactor:
    def __init__(self, parameters, config):
        unknown = sorted(set(parameters) - set(REQUIRED) - set(OPTIONAL))
        if unknown:
            raise ValueError(f"power_site_factor: unknown parameters {', '.join(unknown)}")
        missing = [name for name in REQUIRED if name not in parameters]
        if missing:
            raise ValueError(f"power_site_factor: missing parameters {', '.join(missing)}")
        self.max_points = _number("max_points", parameters["max_points"])
        self.p_min = _number("p_min", parameters["p_min"])
        self.p_max = _number("p_max", parameters["p_max"])
        self.alpha = _number("alpha", parameters["alpha"])
        self.boost_start = _number("boost_start", parameters["boost_start"])
        self.boost_end = _number("boost_end", parameters["boost_end"])
        self.predicted_power = load_predictions("predicted_power", parameters["predicted_power"])
        self.predicted_runtime = load_predictions("predicted_runtime", parameters["predicted_runtime"])
        window_hours = _number("fallback_window_hours", parameters.get("fallback_window_hours", 24))
        self.default_power = _number("fallback_power", parameters.get("fallback_power", config.Pdefault))

        if self.p_max <= self.p_min:
            raise ValueError("power_site_factor: p_max must be greater than p_min")
        if not 0 <= self.boost_start <= self.boost_end <= 24:
            raise ValueError("power_site_factor: need 0 <= boost_start <= boost_end <= 24")
        if window_hours <= 0:
            raise ValueError("power_site_factor: fallback_window_hours must be positive")
        self.window = timedelta(hours=window_hours)

        self.recent = deque()
        """(end, node-seconds, energy per node) of jobs that ended in the window, oldest first."""
        self.fallback_power = self.default_power
        """The power per node used for a job without a prediction."""

    def set(self, job, now):
        return self._site_factor(job, now)

    def update(self, now, pending_jobs, ended_jobs):
        for job in ended_jobs:
            if job.start is None or job.end is None:
                continue
            node_seconds = job.nodes * (job.end - job.start).total_seconds()
            self.recent.append((job.end, node_seconds, node_seconds * job.true_node_power))
        # Jobs are given in the order they ended, so the oldest are first
        cutoff = now - self.window
        while self.recent and self.recent[0][0] < cutoff:
            self.recent.popleft()
        node_seconds = math.fsum(entry[1] for entry in self.recent)
        if node_seconds > 0:
            self.fallback_power = math.fsum(entry[2] for entry in self.recent) / node_seconds
        else:
            self.fallback_power = self.default_power

        for job in pending_jobs:
            job.site_factor = self._site_factor(job, now)

    def _site_factor(self, job, now):
        jid = str(job.trace_jid)
        power = self.predicted_power.get(jid)
        if not _known(power):
            power = self.fallback_power
        runtime = self.predicted_runtime.get(jid)
        if not _known(runtime):
            runtime = job.reqtime.total_seconds()

        norm_power = (power - self.p_min) / (self.p_max - self.p_min)
        norm_power = max(0.0, min(norm_power, 1.0))

        now_h = now.hour + now.minute / 60 + now.second / 3600
        run_h = runtime / 3600.0

        if now_h < self.boost_start:
            # Before the lead-in: favour high-power jobs
            pref = norm_power
        elif now_h < self.boost_end:
            # Lead-in: favour low-power jobs in proportion to how much of the
            # job would run in the penalty window (boost_end to midnight)
            if run_h <= 0.0:
                overlap_frac = 0.0
            else:
                overlap_h = max(0.0, min(now_h + run_h, 24.0) - self.boost_end)
                overlap_frac = overlap_h / run_h
            blend = overlap_frac ** self.alpha
            pref = blend * (1.0 - norm_power) + (1.0 - blend) * norm_power
        else:
            # In the penalty window: favour low-power jobs
            pref = 1.0 - norm_power

        return self.max_points * pref
