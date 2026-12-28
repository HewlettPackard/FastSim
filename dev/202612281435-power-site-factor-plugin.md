# Power-aware priority as a SLURM-style site-factor plug-in (#20)

- **Date:** 2026-12-28 14:35
- **Status:** Done. Runs without a plug-in are identical to the baseline.
  The new power baseline is deterministic (see Verification).
- **Scope:** Issue #20, audit finding C3
  (`dev/202612101234-codebase-audit.md`). The design is in the two comments
  on #20: the first proposal, then the revised and agreed one.

## Background: C3

The power-aware priority factor could not run at all:
- Setting `power_weight` raised at init, because `P_min`/`P_max` were never
  passed on (the YAML's `Pmin`/`Pmax` went nowhere).
- The six `--power_*` CLI flags were parsed and never read.
- slurm.conf's `PriorityWeightPower` was read into the config and never
  used. It is not a SLURM option, and stock SLURM rejects unknown keys.
- `configs/kestrel_conf.yaml`, the README's power-aware example, set no
  weight.

The #14 decision was that power-aware priority is research customisation,
so it belongs in a plug-in rather than in `scheduler/`. Power **accounting**
stays in core: `power_usage`, the energy totals, the power CSV, and loading
the `predicted_power`/`predicted_runtime` files.

## What was dead

Only `_power_priority`, the three-zone time-of-day rule, was ever wired in.
Everything else was unreachable:
- `_power_priority_re` was never called.
- The renewable-energy map (`re_fp`, `_initialize_re_map`,
  `_get_re_availability`) was used only by `_power_priority_re`.
- `power_beta` and `power_gamma` were read only by `_power_priority_re`.
- `power_model: "regression"` was not read anywhere.

Decision (#20, 2): remove all of it. It stays in git history and could come
back as a second plug-in. With it goes the RE-map unit test added in #17
(`tests/test_priority_sorters.py`).

## How SLURM does it

SLURM has a hook for a site-defined priority term: `PrioritySiteFactorPlugin`
(default `site_factor/none`). `PrioritySiteFactorParameters` is a free-form
string for the plug-in's own settings. From the 24.05 source:
- **At submit:** `priority_p_set` calls `site_factor_g_set(job_ptr)` before
  `_get_priority_internal`, so the job's first priority includes the value
  (`priority_multifactor.c`).
- **Once per `PriorityCalcPeriod`:** the decay thread calls
  `site_factor_g_update()`. Then, with Fair Tree, `fair_tree_decay`
  recomputes the fairshare factors and every pending job's priority
  (`decay_apply_weighted_factors` → `_get_priority_internal`).
- **No weight:** the value goes into the sum as
  `priority_site - NICE_OFFSET`, like `nice`. There is no
  `PriorityWeightSite`; the plug-in sets priority points directly, and its
  own parameters decide the scale.
- **Stored priorities:** schedulers sort by the stored `job_ptr->priority`,
  so between passes every factor is as of the last pass.

The maintainer's rule for #20 was to do what SLURM would do. FastSim
therefore mirrors this hook rather than inventing a weighted factor.

## Design

**Config** (YAML only; a slurm.conf `PrioritySiteFactorPlugin` names a C
plug-in, which FastSim can't load):

```yaml
PrioritySiteFactorPlugin: plugins/power_site_factor.py   # repo-relative or absolute
PrioritySiteFactorParameters: {...}                      # passed to the plug-in
```

A relative path is read from the repo root, not the working directory, as
for the default outputs (#13).

**Interface** (`scheduler/site_factor.py`). The file defines
`create(parameters, config)`, which checks the parameters and returns an
object with two methods:
- `set(job, now) -> float`: the job's site factor at submit.
- `update(now, pending_jobs, ended_jobs) -> None`: once per
  `PriorityCalcPeriod`. It may assign `job.site_factor` for pending jobs.
  `ended_jobs` are the jobs that ended since the last call, in end order.

The loader rejects:
- a missing file, or a file with no `create`;
- an object without `set`/`update`;
- non-mapping parameters, or parameters without a plug-in.

Only one plug-in can be loaded, as in SLURM.

**Core hooks:**
- `Queue._submit` wraps both `submit_job` calls (new jobs, and jobs
  released from a QOS submit hold), so every submission sets the site
  factor. Resubmitted node-failure splinters (`resub_*`) enter through
  `all_jobs` and are submitted the same way.
- `Controller._step`, at the `PriorityCalcPeriod` step right after
  `fairshare_calc`, calls `Queue.update_site_factors`. That passes the
  pending jobs (`pending_lists()`: main queue, reservation queues and
  dependency waiters, but not QOS submit-held jobs, which SLURM has no
  record of yet) and the `job_history` entries added since the last call.
  It then re-sorts the main and reservation queues.
- `MFPrioritySorter` adds `_site_priority` (`job.site_factor`, unweighted)
  as the last factor, only when a plug-in is loaded.

**Why `site_factor` exists only when a plug-in is loaded:**
`job_history_to_df` writes every job attribute as a column. An attribute
on every job would add a column and break byte-identity for runs without
a plug-in. With a plug-in, the results gain a `site_factor` column, the
last value each job had. Initial-state running jobs are never submitted,
so their entry is empty.

**Old options rejected.** If a YAML sets one of `PriorityWeightPower`,
`power_weight`, `power_alpha`/`beta`/`gamma`, `power_time_boost_start`/
`end`, `Pmin`, `Pmax`, `re_fp` or `power_model`, the config load raises an
error that points to `PrioritySiteFactorPlugin`. These keys were silently
ignored before, which is how C3 went unnoticed. A slurm.conf that sets
`PriorityWeightPower` gets a warning that it is not read. The
`PriorityWeightPower` default and the `--power_*` flags are gone.

### Alternatives considered

- **First proposal:** `priority_plugins:`, a list of plug-ins, each a
  `factor(job, now)` in [0, 1] times a core weight, evaluated at every
  sort. Rejected in review: SLURM's hook is unweighted, updates once per
  `PriorityCalcPeriod`, and allows one plug-in.
- **Re-setting every pending job via `set` after `update`:** simpler for
  plug-in authors, but not what SLURM does. `update` owns the refresh
  instead.
- **Reading the plug-in path from slurm.conf:** a site's slurm.conf names
  a C plug-in (`site_factor/...`), which FastSim can't run.

## The power plug-in (`plugins/power_site_factor.py`)

The rule is the old `_power_priority`, unchanged, with `max_points` in
place of `power_weight`:
- **Power** is normalised over [`p_min`, `p_max`] (W per node) and clamped.
- **Before `boost_start`:** pref = normalised power (favour high power).
- **From `boost_start` to `boost_end`:** blend by `f^alpha`, where f is the
  share of the predicted runtime that falls after `boost_end` (until
  midnight).
- **From `boost_end`:** pref = 1 − normalised power (favour low power).
- **Site factor** = `max_points` × pref.

The old degenerate guard (`P_max == P_min` → 0) is now a parameter error.

**Fallbacks** (decision #20, 3: the plug-in fills in missing inputs itself,
using only what is known at the time):
- **Power:** a job without a predicted power (None or NaN) gets the mean
  measured per-node power of jobs that ended in the last
  `fallback_window_hours` (default 24). The mean is weighted by
  node-seconds, so it is energy over node-time. It is computed from the
  `ended_jobs` that `update` receives, using `true_node_power` and the
  simulated start/end. Before any job has ended, or if none ran, the
  plug-in uses `fallback_power` (default: the config's `Pdefault`).
- **Runtime:** a job without a predicted runtime uses its time limit.

Before, a job without a prediction got NaN, so its sort key compared
false with everything and its place in the queue was arbitrary. In the
baseline window all 39,620 jobs have both predictions, so the fallbacks
aren't used there.

`create` also fails if `predicted_power` or `predicted_runtime` isn't
configured. Without them every job would fall back, and the factor would
no longer tell jobs apart by power.

**Parameters** (all numbers; unknown keys rejected):
- required: `max_points`, `p_min`, `p_max`, `alpha`, `boost_start`,
  `boost_end`;
- optional: `fallback_window_hours`, `fallback_power`.

The checks are `p_max > p_min`,
`0 <= boost_start <= boost_end <= 24` and a positive window.

## The cadence change (decision #20, 1)

The old factor was recomputed at every queue sort, using the sort's
current time. Following SLURM, the site factor is now set at submit and
refreshed every `PriorityCalcPeriod` (5 minutes by default; Kestrel's
slurm.conf doesn't set it). So the time-of-day zones take effect in
5-minute steps.

Not changed here: FastSim still recomputes the **built-in** factors (age,
fairshare, ...) at sort time, and sorts only when a queue changes (Q6).
SLURM recomputes all factors once per `PriorityCalcPeriod`. That is a core
fidelity change with its own measurement. It extends Q6, which is a
deferred divergence with no issue yet; whether to open one is raised with
the maintainer. The README's limitations now list it.

## Weight scale and the site's slurm.conf

`max_points` for the power baseline is 30,000,000, on the scale of the
site's `PriorityWeightAge` (about 31M). Kestrel's five weights add up to
about 765M points (fairshare 398M, job size 222M, QOS 76M, partition 38M,
age 31M).

The site's slurm.conf also sets `PriorityWeightPower=764730000`, exactly
that sum, with `PriorityWeightPower=0` commented out beneath it. So the
research setup seems to have meant a power weight equal to all other
weights together. It never took effect (C3). This is raised with the
maintainer: `max_points` is one number in the power baseline config, and
changing it means re-running that baseline.

## Configs

- `configs/kestrel_conf.yaml`: the old power keys are replaced by the
  plug-in section (the values above). `Pdefault` stays.
- `configs/default_conf.yaml`: a commented example of the plug-in section.
- Local, gitignored:
  - `configs/kestrel_baseline_conf.yaml` lost its old power keys. They
    were ignored, so its output is unchanged, and they would now be
    rejected.
  - `configs/kestrel_power_baseline_conf.yaml` is the baseline config
    plus the plug-in section. It is added to `.gitignore` alongside the
    baseline config.

## Tests

`tests/test_site_factor.py` has 19 tests:
- **Loader:** none configured; parameters without a plug-in; repo-relative
  path from a different working directory; a missing file, no `create`,
  or no `set`; the plug-in receives its parameters and the config.
- **Config:** the old YAML keys are rejected; slurm.conf
  `PriorityWeightPower` warns and is not read.
- **Power plug-in:** parameter checks; the rule in each zone and the
  clamp; the recent-mean power fallback (the window, never-started jobs,
  back to the default when the window empties); the runtime fallback.
- **End to end:** on a one-node cluster, a plug-in that favours job B
  makes B start before A (without it, A starts first, and there's no
  `site_factor` column). Run once with the value set at submit, and once
  with the value given only by `update`, which shows the periodic update
  re-sorts the queue.

`tests/sim_inputs.py`'s `write_inputs`/`run_sim` take `extra_yaml`.

## Verification

1. **No plug-in, byte-identical.** The branch was run on the baseline
   config (Kestrel, 2024-09-01 to 09-04) and compared with
   `results/baseline_d37ab71.pkl`. Result: `IDENTICAL`, 39,620 rows × 37
   columns.
2. **Power baseline,** `configs/kestrel_power_baseline_conf.yaml`, same
   window, `max_points` 30M:
   - **All original jobs present:** 39,589 rows. All 39,582 original jobs
     are there; only the node-failure resubmission rows differ
     (`resub_*`: 38 in the baseline, 7 here).
   - **38 columns:** the baseline's 37 plus `site_factor`. Its range is
     0.82M to 28.96M points, median 14.6M.
   - **Most starts move:** 36,625 of the 39,583 shared jobs start at a
     different time. For the original jobs, the mean wait goes from 5.140
     to 4.754 h and p95 from 34.54 to 34.13 h.
   - **High-power share of starts** (predicted > 500 W per node):

     | Start time | Baseline | Power plug-in |
     |---|---|---|
     | Before 05:00 | 31.3% | 37.7% |
     | 05:00–15:00 | 45.6% | 46.8% |
     | From 15:00 | 39.5% | 37.1% |

     That is the rule's intended direction.
   - **Deterministic:** a second run is identical to the first. It is
     kept as `results/baseline_power_<sha>.pkl`, the reference for later
     changes to the plug-in path.
3. **Tests:** `python -m pytest` gives 142 passed and 1 expected failure
   (#49).
4. **Data policy:** the diff and review page were grepped for site names
   and node-name patterns. Weights and results are in aggregate.
