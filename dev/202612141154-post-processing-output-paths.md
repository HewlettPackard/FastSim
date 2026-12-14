# Post-processing and plotting output paths (#13), and the unused `sim_end` (PP4)

- **Date:** 2026-12-14 11:54
- **Status:** Done (tier 1). The simulator is untouched; the baseline run is
  identical (see Verification).
- **Scope:** Issue #13: `post_process.py` and `plotting.py` wrote outside
  the repo, and `plotting.py --fig-root` did nothing. Audit finding PP4
  (`dev/202612101234-codebase-audit.md`), added to #13 by comment: the
  output path, and `post_process.run`'s unused `sim_end`.

## Background

FastSim's convention is to run everything from the repo root: configs use
paths like `slurm_dump/...`, and `.gitignore` lists `/processed_results/`
and `/figures/` at the root. The two analysis tools did not follow it:

| Tool | Before | Problem |
|---|---|---|
| `post_process.py` | `run()` wrote to `../processed_results/<results stem>_<timestamp>/` | From the repo root this is the repo's parent directory. No option to change it. |
| `plotting.py` | `main()` wrote to `../figures/<results dir stem>/` | Same. `--fig-root` was parsed (default `../figures`) and then never used, so passing it had no effect. |
| `plotting.make_fig_dir` | default root `../figures` | Same pattern. The function is not called anywhere. |

This is the same pattern as the `../` log path fixed in #3, and was first
noted while verifying #8 (`dev/202612101031-portable-results-output.md`,
"Incidental finding").

The module docstring of `plotting.py` also said figures went to
`../figures/<timestamp>/`, and the `--fig-root` help said "timestamped
figures folder". Neither was true: the figure directory is named after the
results directory (which carries post-processing's timestamp).

PP4 (audit, phase 3c): `post_process.run(sim_start, sim_end, results_fp)`
takes `sim_end` and never uses it. Nothing limits the post-processed
dataframes to the simulated window.

## Changes

- **`post_process.py`:**
  - `DEFAULT_OUT_ROOT` is the repo's `processed_results/`, built from the
    script's own location (`Path(__file__).resolve().parent.parent`).
  - `run()` gains `out_root=None` (meaning `DEFAULT_OUT_ROOT`); the output
    directory is `out_root / "<results stem>_<timestamp>"`.
  - The CLI gains `--out-root` (default: the repo's `processed_results/`).
  - `run()` gains a docstring. It and the `--sim-end` help say that
    `sim_end` is accepted but not used.
- **`plotting.py`:**
  - `DEFAULT_FIG_ROOT` is the repo's `figures/`, built the same way, and is
    the default for both `make_fig_dir` and `--fig-root`.
  - `main()` uses `--fig-root`: figures go in
    `<fig-root>/<name of --results-dir>/`.
  - The argument parser moved into `parse_args(argv)`, and `main(argv=None)`
    takes an argument list, so tests can call it (as `post_process` already
    allowed).
  - The docstring and `--fig-root` help describe what actually happens.
- **README**, "Post-processing & Plotting": example commands, the output
  locations, both options, and what `--sim-start` and `--sim-end` do.

## Judgment calls

- **Defaults are fixed in the repo, not relative to the current directory**
  (Kevin's review, 2026-12-14). The first version of this PR followed the
  issue's wording ("relative to the repo-root CWD") and used
  `processed_results` and `figures` relative to wherever the tools were
  run. Kevin's review: "it makes sense for results to always be stored in
  the same place, not dependent on current directory." The defaults are now
  built from the script's own location, so they are always the repo's
  ignored `processed_results/` and `figures/`. An explicit `--out-root` or
  `--fig-root` is still an ordinary command-line path: a relative one is
  taken from the current directory. The default is resolved when `run()`,
  `main()` or `make_fig_dir()` is called (`None` means the default), which
  also lets tests point it at a temporary directory instead of the repo.
- **PP4: `sim_end` kept and documented, not dropped.** Decided with Kevin on
  2026-12-14. Adding a window filter changes the post-processed metrics,
  so it belongs to the metrics issues (#26, and #29 for window-truncated
  metrics), not to a path fix. Dropping the parameter would break existing
  command lines and `run()` calls, and #26/#29 would add it back. So
  `--sim-end` stays required (the same pair is passed to `plotting.py`,
  which uses both for the time axis), and the help, docstring and README
  say it is not used yet.
- **Figure directory uses the results directory's `name`, not `stem`.**
  `Path.stem` drops everything after the last dot. A results file
  `run.v2.pkl` is post-processed into `run.v2_<timestamp>/`, whose stem is
  `run`, so figures for different runs could land in the same `figures/run/`.
  `name` keeps the whole directory name. This is the line the fix changes
  anyway; for names without a dot the result is the same.
- **`make_fig_dir` kept.** It is unused, but the issue asked for its default
  to change and removing dead code is outside this fix.

## Verification

- **Tests:** `tests/test_output_paths.py`, 7 tests. All 7 fail on master's
  code (no default-root constants, `run()` has no `out_root`, the CLIs lack
  the options) and pass on the branch. No test writes into the repo: tests
  that use a default point it at a temporary directory first.
  - The default roots are the repo's `processed_results/` and `figures/`,
    and `.gitignore` lists both.
  - `post_process.run` with defaults, run from another directory, writes
    the four pickles to `<default root>/<stem>_<timestamp>/` and nothing to
    the current directory or its parent.
  - `run(..., out_root=...)` and the CLI's `--out-root` write there (a
    relative `--out-root` from the current directory), and nothing to the
    default location.
  - `plotting.main` with defaults, run from another directory, uses
    `<default root>/<results dir name>/`; with `--fig-root` it uses that
    root, and keeps a dotted directory name whole. Loading and drawing are
    stubbed, so these tests check only the path.
  - `make_fig_dir()` creates `<default root>/<timestamp>/`.
  - The post-processing tests run the simulator on two tiny jobs to get a
    real results pickle.
- **Full suite:** 89 passed, 1 xfailed (the strict #49 xfail).
- **End to end on the baseline:** `post_process.py` on
  `results/baseline_d37ab71.pkl` (3-day window) with `--out-root` in a
  scratch directory, then `plotting.py` on its output with `--fig-root` in
  a scratch directory: both finished, 47 figures were written, and nothing
  was created in the repo, its parent, or the default locations.
- **Defaults on the baseline:** both tools run again without the options,
  from a scratch directory outside the repo: the outputs went to the repo's
  `processed_results/` and `figures/` (47 figures; `git status` clean, both
  ignored), and nothing to the current directory or the repo's parent. The
  outputs were then deleted.
- **Simulator unchanged:** no simulator module imports `post_process` or
  `plotting`, and the
  baseline run on the branch (Kestrel config, 2024-09-01 to 09-04) is
  identical to `results/baseline_d37ab71.pkl`: same 39,620 rows, all 37
  columns equal (`scripts/compare_results.py` and `DataFrame.equals`).

## Follow-ups

- Window filtering of post-processed metrics (PP4's other half): #26, with
  window-truncated metrics in #29.
