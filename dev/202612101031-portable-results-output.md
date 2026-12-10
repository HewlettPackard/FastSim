# Portable Results Output: No Live Simulator Objects in Results Pickles

- **Date:** 2026-12-10 10:31
- **Status:** Complete (pending review in the PR for #8)
- **Scope:** Results serialization — `scheduler/aux_funcs.py`
  (`job_history_to_df`), `scheduler/job_queue.py` (`Dependency`), README
  "Output Format", `scripts/compare_results.py`

## Background

FastSim writes its job history as a pickled pandas DataFrame
(`main.py` final save and the periodic checkpoint in `controller.py`, both via
`aux_funcs.job_history_to_df`). Some columns held FastSim's own objects, so
unpickling a results file required `scheduler/` to be importable and could
break whenever those classes changed. This was noted in the determinism check
(`dev/202607062252-determinism-check.md`, "Incidental findings"), listed as a
deferred item in #2, and never picked up when the "jobs-data input" work
narrowed to trace-only input (#4). It was filed as #8.

## Findings

- **Only two fields carried live objects.** An audit of every `Job` attribute
  that `job_history_to_df` passes through found everything already a plain
  value or pandas timestamp except `state` (a `JobState` enum) and `dependency`
  (a `Dependency` object). `assoc` was already dropped and
  `qos`/`partition`/`partition_qos`/nodes/timestamps already flattened (#3).
- **No downstream consumer read them.** `post_process.py` doesn't use `state`
  and has `dependency` commented out (`post_process.py:289`); `plotting.py`
  reads only post-processed frames; ZMQ server mode sends its own JSON.
- **The old `dependency` output had lost its information.**
  `Dependency.can_release` removes each job from `conditions[1]` as its
  condition is met (`job_queue.py`, the `self.conditions[1].remove(job)` loop).
  By the end of a run the set is empty, so the pickled object recorded only the
  dependency type and singleton flag. On the 3-day verification window, all
  606 jobs with a dependency had an empty job set in the old output. Writing
  the submitted string preserves what the job actually depended on.
- **Pickle size did not shrink.** The proposal on #8 guessed that
  `Dependency` objects (holding `Job` references) bloated pickles. Measured:
  the new file is slightly *larger* (13,475,601 vs 13,237,790 bytes, +1.8%),
  presumably because dependency strings and node lists are now stored as real
  values; the emptied dependency sets carried little. The hypothesis was wrong.
- **pandas 3 infers string dtype.** `state` and `dependency` load as pandas
  `StringDtype` columns, so a missing dependency reads back as `NaN`, not
  `None`. The README documents it as "missing (`NaN`)".

## Decisions (agreed on #8)

| Field | Before | After |
|---|---|---|
| `state` | `JobState` enum | member name, e.g. `"COMPLETED"` |
| `dependency` | `Dependency` object | dependency string as submitted, e.g. `"afterok:811795"`; missing if none |
| `assigned_nodes` | `set` of node IDs | sorted `list` of node IDs |

- **`dependency` as the submitted SLURM string** rather than a structured
  `{type: [job IDs]}`: familiar to users and lossless. `Dependency.__init__`
  now keeps it as `self.raw`; no new `Job` attribute or column.
  `Dependency(raw, ...)` re-parses it if structure is needed.
- **`assigned_nodes` as a sorted list** removes per-process set-order
  differences (see Verification: runs are now byte-identical).
- **Type guard** at the end of `job_history_to_df`: any value that is not a
  builtin/NumPy/pandas/datetime scalar (or a list/tuple/dict of them) raises a
  `TypeError` naming the field and job. It runs after the per-job loop because
  that loop's `except Exception` would otherwise swallow it. This replaces a
  one-time audit with an enforced check: a future `Job` attribute holding an
  object fails at the first checkpoint or final save instead of silently
  re-coupling results to `scheduler/`.
- **Stay with pickle.** Parquet (for non-Python consumers) needs a `pyarrow`
  dependency and a schema for nested columns; deferred to #11 until there is a
  concrete need.
- **`compare_results.py` keeps its `sys.path` insertion and canonicalization**
  (only the comments changed). The proposal said to drop the `sys.path` hack,
  but existing baselines at every site are old-format pickles that need
  `scheduler/` to load; keeping it lets the tool read both formats. It costs
  nothing for new-format files.

## Verification

All runs: local baseline config (gitignored, per CONTRIBUTING.md §4), 3-day
Kestrel window 2024-09-01 → 2024-09-04; Python 3.12.2, pandas 3.0.3,
numpy 2.5.1. The `master` baseline ran from a separate git worktree at
`f0c66e8` so it could not pick up the branch's edits.

1. **`master` unchanged since July.** `compare_results.py` on the July
   `baseline_pre_feature.pkl` vs. a fresh `master` run: IDENTICAL, 39,620 jobs ×
   37 columns. (Confirms the baseline used below is current behavior.)
2. **Representation-only change.** A one-off script mapped old values to the
   new representation (enum → name, node set → sorted list) and compared
   dependencies structurally (old object's parsed conditions vs. re-parsing the
   new string with the same `Dependency` parser). All 36 non-dependency columns
   match. `dependency` differs in all 606 dependency rows only by the old
   emptied job sets (see Findings): type and singleton flag match in 606/606,
   and the old job set ⊆ submitted job set in 606/606.
3. **Byte-identical runs.** Two runs of the new code in separate processes
   produced byte-identical pickles (`cmp`: no differing bytes) and
   `compare_results.py` reports IDENTICAL. Before this change the determinism
   check needed canonicalization because set order varied per process.
4. **Loads without `scheduler/`.** In `python -I` from a directory outside the
   repo: the new file loads (39,620 × 37); the old file fails with
   `ModuleNotFoundError: No module named 'job_queue'`.
5. **Post-processing unaffected.** `post_process.run` on old vs. new output:
   `true_jobs_df`, `sim_jobs_df` and `compare_df` identical in every column;
   `jobs_df_processed` identical except the three re-represented columns.
6. **Guard did not fire** on the full run (every written value is plain).

## Compatibility

- New results load with pandas alone. Old results still need `scheduler/`
  importable, as before.
- `compare_results.py` comparing an **old** baseline to **new** output will
  report `state`, `dependency` and `assigned_nodes` as differing (different
  representations). Regenerate the baseline once from a commit that includes
  this change; old-vs-old and new-vs-new comparisons are unaffected.

## Incidental finding (not changed)

- `post_process.run` writes to `../processed_results` relative to the current
  working directory — the same pattern as the `../` log path fixed in #3. With
  the repo-root CWD convention this lands outside the repo. Worth a small fix.

## Next steps

- Regenerate local baselines after merge (see Compatibility).
- #11: optional Parquet output, if a non-Python consumer appears.
- Optionally fix the `post_process.py` output path (above).

## References

- Issue #8 (design discussion and agreement), #11 (Parquet), #2 (origin of the
  deferred item)
- `dev/202607062252-determinism-check.md` (original finding; comparison method)
- `scheduler/aux_funcs.py` (`job_history_to_df`, `_first_non_plain`),
  `scheduler/job_queue.py` (`Dependency.raw`, `can_release`)
- README "Output Format"
