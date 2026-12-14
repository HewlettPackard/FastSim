# pandas 3 fixes (#17): missing values, `ignore_in_eval`, datetime units, version pins

- **Date:** 2026-12-11 21:59
- **Status:** Done (tier 1); schedule columns identical to the baseline (see
  Verification). One more finding, R6b, changes the schedule and is held
  back for its own tier-2 PR.
- **Scope:** Findings R6, PL1 and Q11 (the `None` values) from
  `dev/202612101234-codebase-audit.md`, plus three found while fixing them:
  - **R6b:** the supplementary-reservation fill drops reservations under
    pandas 3. Not fixed here.
  - **PL1b:** the renewable-energy loader assumes nanoseconds. Fixed.
  - **R6c:** results pickles hold NaN instead of None in text columns under
    pandas 3. Fixed.

  Issue #17.

## Background

The code was written against pandas 2. `requirements.txt` pinned nothing,
and the local environment (and the baseline, `results/baseline_5808717.pkl`)
runs pandas 3.0.3 with numpy 2.5.1. pandas 3 changed two defaults the code
relied on:

1. **Text columns use a string dtype, and its missing value is NaN.** A
   column built from strings and `None` used to be `object` dtype holding
   `None`. Under pandas 3 the same column gets the `str` dtype, which
   stores `None` as NaN. NaN is a float and it is **truthy**, so any
   `if value:` test on a missing value now passes.
2. **Datetimes are not always nanoseconds.** pandas 3 parses strings to
   `datetime64[us]`, and results pickles written under pandas 3 hold
   `datetime64[us]`. Code that turns a datetime into an integer with
   `astype('int64')` and divides by 10⁹ gets a number 1000× too small.

To compare the two versions, a pandas 2.3.3 environment (numpy 2.5.5, other
packages the same) was set up in the session scratchpad. Master f68497c was
run on the baseline config under both.

## Reproduction (master f68497c)

Reader probe: `get_cleaned_job_df` on the baseline config, comparing the
submit-line option columns between the two versions:

| Column | pandas 2 | pandas 3 |
|---|---|---|
| `ReservationArg` | `object`: 80 strings, 39,502 `None` | `str`: 17 strings, 39,565 NaN |
| `DependencyArg` | `object`: 605 strings, rest `None` | `str`: 605 strings, rest NaN |
| `BeginArg`, `NodelistArg`, `ExcludeArg` | all `None` | all `None` (no job uses them, so the column stays `object`) |

The 63 missing reservations (80 − 17) are the R6b finding below. All 63 name
the same reservation.

Full runs, master under each version (aggregate, original jobs exclude
`resub_*`):

| | pandas 3 (the baseline) | pandas 2 |
|---|---|---|
| Output rows | 39,620 | 39,650 |
| `resub_*` rows | 38 | 68 |
| Rows with a reservation | 19 | 82 |
| `ignore_in_eval` | 39,603 `True`, 17 `None` | 718 `True`, 38,932 `None` |
| Mean / median / p95 wait, original jobs | 5.140 / 0.651 / 34.539 h | 5.065 / 0.634 / 34.537 h |
| Original jobs whose start differs | — | 31,436 of 39,582 |

So the schedule on master depends on the pandas version, not only the
`ignore_in_eval` column. The audit's R6 entry says "Scheduling is
unaffected", which is true of the `ignore_in_eval` path R6 describes but
missed the fill one step earlier.

## Findings and changes

### R6: `ignore_in_eval` set on almost every job (fixed)

Root cause as the audit traced it: `ReservationArg.where(notna, None)` puts
NaN back under pandas 3, and `_clean_reservations` takes the truthy NaN for
an unknown reservation name. It sets `ignore_in_eval = True` and blanks the
reservation, which was already effectively empty, so the schedule is not
affected.

Changes:
- `data_reader.option_value(value)` returns the value if it is a string,
  otherwise `None`.
- After the supplementary step, all five option columns
  (`SUBMIT_OPTION_COLUMNS`) are rebuilt as `object` Series of string or
  `None`. `dtype=object` is what stops pandas 3 from inferring the string
  dtype again.
- `_clean_reservations` treats anything but a non-empty string as "no
  reservation". This is defence in depth for `Job`s built outside the
  reader.

`BeginArg`, `NodelistArg` and `ExcludeArg` had the same latent problem. In
this trace no job uses those options, so the columns stay all-`None`
`object`. In a trace where one job did, every other job's value would become
NaN, and `ignore_in_eval` would be NaN (truthy) for all of them. The
normalisation covers all five columns.

### Q11 (part): `ignore_in_eval` holds `None` (fixed)

`Job.ignore_in_eval = reason in [...] or begin_arg or nodelist_arg or
exclude_arg` stores the last operand when nothing is true: `None` (pandas
2: 38,932 rows) or NaN. It is now wrapped in `bool(...)`. The rest of Q11
(unused `Dependency` fields, the `after` comment, silent duplicate JobIDs,
the broken `_clean_reservations` log format) stays with #23.

### R6c: results hold NaN, not None, in text columns under pandas 3 (fixed)

`job_history_to_df` builds the results with `pd.DataFrame(jobs)`. Under
pandas 3 every text column gets the `str` dtype, so `dependency` holds NaN
for jobs without one (39,014 rows), where pandas 2 writes `None`. The same
run therefore produced different values depending on the pandas version,
against the portability aim of #12. Columns pandas would store with a
string dtype are now rebuilt as `object` from the original values. pandas 2
already produced `object` columns, so its output is unchanged by this.
README's output table said `dependency` is "missing (`NaN`)"; it now says
`None`, and notes that text columns are objects under any version.

### PL1: wait-over-time figures empty under pandas 3 (fixed)

`compute_wait_event_df` converted datetimes with `astype('int64') // 10**9`.
Under pandas 3 the results are `datetime64[us]`, so every event landed in
January 1970. `_ymax_in_range` then found no point in the window, and the
waits were ~1000× too small. Figures 1–3 of `run_all_plots` (overall, by
partition, by QOS) drew nothing.

Changes:
- `compute_wait_event_df` now uses `s.dt.as_unit('s').astype('int64') /
  3600`: convert to seconds first, then take the integer.
- The way back (hours to datetimes, in `_ymax_in_range` and
  `plot_wait_time_over_time`) is a new helper, `_hours_to_datetime`, using
  `pd.to_datetime(hours * 3600, unit="s")` instead of `* 1e9`.

A first version used Timedelta floor division, `(s - epoch) //
Timedelta(1 s)`. Under pandas 2 with numpy 2.5 that raises numpy's "generic
timedelta unit" `DeprecationWarning`, so `as_unit` replaced it.

Checked on the post-processed baseline pickle (`post_process.py` run from a
scratch directory):

| | master | branch |
|---|---|---|
| Ground-truth curve: events / in window / window max | 401 / 0 / none | 13,096 / 11,589 / 1216.2 h |
| Simulated curve: events / in window / window max | 406 / 0 / none | 13,865 / 12,344 / 151.5 h |

The 1216.2 h maximum matches the audit's cast-to-ns check. Figure 1 rendered
from both was blank on master and draws both curves on the branch.

### PL1b: the renewable-energy loader assumes nanoseconds (fixed)

`MFPrioritySorter._initialize_re_map` did `astype(np.int64) // 10**9` on
`pd.to_datetime` of the CSV's time strings. Under pandas 3 the keys came out
1000× too small: neighbouring seconds collapsed onto one key, and every
lookup at a real sim time clamped to the last value. It now uses
`dt.as_unit("s").astype(np.int64)`. This is the power-aware path, which
cannot currently be enabled (C3, #20) and isn't in the baseline. A unit
test covers it.

### R6b: the supplementary-reservation fill drops reservations under pandas 3 (not fixed here)

The reservation fill, before the `where`:

```python
df_jobs["ReservationArg"] = df_jobs[["ReservationArg", "reservation"]].apply(
    lambda row: row.ReservationArg if row.ReservationArg else
                row.reservation if row.reservation else None, axis=1)
```

Under pandas 3 a job with no `--reservation` in its submit line has
`ReservationArg = NaN`. NaN is truthy, so the lambda returns NaN and never
looks at the supplementary reservation. In the baseline, 63 jobs lose their
reservation this way and run as ordinary jobs. Under pandas 2 they run in
their reservation.

Fixing it (a list comprehension using `option_value`) was tried here. Under
pandas 3 it reproduces pandas 2's schedule exactly: the fixed pandas 2 and
pandas 3 runs had identical values in every column. Measured against the
current baseline:

| | baseline (5808717, pandas 3) | R6b fixed (pandas 3) |
|---|---|---|
| Output rows | 39,620 | 39,650 |
| `resub_*` rows | 38 | 68 |
| Rows with a reservation | 19 | 82 |
| Mean / median / p95 wait, original jobs | 5.140 / 0.651 / 34.539 h | 5.065 / 0.634 / 34.537 h |
| Mean wait, all rows | 5.136 h | 5.057 h |
| Original jobs whose start changed | — | 31,436 of 39,582 |
| Jobs added / removed | — | 0 / 0 |

That breaks the tier-1 rule, so per the fix-phase rules the change is split
into its own tier-2 PR. Here the old code stays as it was, with a comment
pointing to this note, and a strict `xfail` test
(`test_supplementary_reservation_fills_a_missing_one`) passes under pandas 2
and is expected to fail under pandas 3 until R6b lands.

Why so many starts move: the 63 jobs go into a reservation instead of
competing for general nodes. That changes the free nodes and the backfill
plan for everything after, and 30 more `resub_*` rows appear. The `resub_*`
rows are node-down evictions and splits; reservation nodes go down too. Like
R8, DR1 and R1, it changes which jobs run in reservations, so by the
tier-2 ordering logic it belongs with the reservation group (#19 DR6 touches
the same merge; #40, #41) rather than early. Where it goes is a maintainer
decision.

## Judgment calls

- **R6b held back.** The rules require it. The alternative, landing it here
  as a "restore pandas 2 behaviour" fix, would make the baseline jump by
  31k starts inside a PR described as schedule-identical.
- **Pin pandas 3.x, numpy 2.5.x and Python 3.12+ (decided in review,
  2026-12-14).** The first version bounded numpy to 2.x and stated Python
  3.11+ (pandas 3's minimum); on review the maintainer asked for pandas 3,
  numpy 2.5.x and Python 3.12 or newer. `requirements.txt` now has
  `pandas>=3,<4` and `numpy>=2.5,<2.6`. numpy 2.5 declares
  `Requires-Python >=3.12`, so pip refuses an older Python; the README
  states 3.12. A pandas 3.x pin also follows from R6b: until it lands,
  master's schedule differs between pandas 2 and 3, and the baseline is
  pandas 3. Once R6b is in, both pandas majors give identical results
  (checked above), so a wider range would be possible if pandas 2 support
  were ever wanted. The other packages stay unbounded, per the issue.
- **R6c fixed here.** Strictly it is an output-representation change, but
  it is the same pandas 3 cause, the issue asks that the pickle not differ
  between versions, and the schedule is untouched.
- **PL1b fixed here.** It's the same unit bug as PL1 in a path the baseline
  doesn't run. One line plus a test, so it isn't left for #20's plug-in
  move.

## Tests

The suite went from 73 tests to 82, plus one `xfail`. All of them pass under
pandas 2.3.3 too (82; the `xfail` passes there). Each new test fails on
master under pandas 3:
- `test_data_reader.py`:
  - `test_option_value_treats_every_missing_marker_as_none`;
  - `test_submit_line_options_are_a_string_or_none` (master gives NaN in
    the `str` dtype);
  - `test_supplementary_reservation_fills_a_missing_one` (`xfail` on
    pandas 3, R6b). It uses array-task IDs, because an all-integer `JobID`
    column crashes the supplementary merge (DR6, #19).
- `test_simulation.py::test_ignore_in_eval_is_a_bool_set_only_where_it_applies`
  runs end to end with three jobs (plain, unknown `--reservation`,
  `--begin`) and expects `False`/`True`/`True` as a `bool` column.
  `sim_inputs.write_inputs` gained a `header` argument for the
  `SubmitLine` column.
- `test_aux_funcs.py::test_job_history_to_df_keeps_none_in_text_columns`
  (R6c).
- `test_plotting.py`: the wait events for `ns`, `us` and `s` datetimes are
  the same hand-computed curve, plus a round trip (PL1).
- `test_priority_sorters.py::test_renewable_energy_times_are_unix_seconds`
  (PL1b).

Under pandas 2 the suite shows `DeprecationWarning`s from pandas' own
`concat.py`. They are pre-existing: master shows them too.

## Verification

Baseline config, branch commit 8d64249, compared with
`scripts/compare_results.py`:

- **pandas 3 against `baseline_5808717.pkl`:** same 39,620 rows. 35 of 37
  columns are identical, including every schedule column (`submit`,
  `start`, `end`, `assigned_nodes`, `node_timeline`, `state`, and the
  rest). The two that differ:
  - `ignore_in_eval`: 38,885 `True` → `False` and 17 `None` → `False`; the
    718 that stay `True` all have `Reason` `ReqNodeNotAvail`, one of the
    listed reasons. No job in this window is ignored for an unknown
    reservation: the 17 submit-line reservations all exist.
  - `dependency`: 39,014 NaN → `None` (R6c).

  The column dtypes of text columns change from `str` to `object`, and
  `ignore_in_eval` from `object` to `bool`.
- **pandas 3.1.2 (what a fresh install of the new requirements resolves
  to, with numpy 2.5.5) against the pandas 3.0.3 run above:** identical,
  all rows and columns. The suite passes there too. pandas 3.1 warns
  (`Pandas4Warning`) that `inplace=` on `drop`, `sort_values` and
  `reset_index` will be removed in pandas 4; that existing usage
  (`data_reader.py`, `plotting.py`, `priority_sorters.py`) is harmless under
  the `<4` pin and is left for #23.
- **pandas 2 against master under pandas 2:** same 39,650 rows; only
  `ignore_in_eval` differs (38,932 `None` → `False`).
- The end-of-run summary is computed over `not ignore_in_eval` jobs, so
  R6's fix makes ~39k more jobs eligible. On a 3-day window it still prints
  nothing useful, because M1's ±2-day filter keeps 0 rows; that is #26.

## Follow-ups

- **R6b**: tier-2, needs a slot in the order (proposed: with the
  reservation group). Its fix is the comprehension tried here; remove the
  `xfail` and the comment when it lands, and consider widening the pandas
  pin then.
- `inplace=` usage flagged by pandas 3.1's `Pandas4Warning`: for #23
  (hygiene) or whenever pandas 4 support is wanted.
- DR6 (#19): an all-integer `JobID` column crashes the supplementary merge
  with "merge on int64 and str columns". It was met while writing the reader
  test, and is already recorded under DR6 as a type mismatch; the crash
  form is new detail.
