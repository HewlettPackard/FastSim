# Remove system-specific code from `scheduler/` (#21)

- **Date:** 2026-12-28 16:01
- **Status:** Done (tier 1). Both Kestrel baselines are identical (see
  Verification).
- **Scope:** Issue #21: the S-list in `dev/202612101234-codebase-audit.md`
  (except the rack definition, #37, and the 256-node job-size literal,
  #32), C4, and the ARCHER2/LUMI configs. The rule is CONTRIBUTING §5: no
  system-specific code in `scheduler/`; generic (standard SLURM) first,
  then config, then a plug-in.

## Summary

| S-list item | Before | Now |
|---|---|---|
| Node-name parsing (`aux_funcs.py`) | `system: kestrel` selected a regex for HPE Cray xnames (`x…c…s…b…n…`); any other system got a parser that allowed one bracket group per name. | One generic SLURM hostlist parser, `expand_hostlist`, for every system. The `system` option is removed. |
| "repair" reservations (`data_reader.py`) | Any reservation with "repair" in its name was impromptu, on every system. | Entries of `impromptu_reservation_names` are names or shell-style patterns; the Kestrel configs list `"*repair*"`. |
| QOS `short` (`job_queue.py`) | Every job in a QOS named `short` without a reservation was put in reservation `shortqos` (ARCHER2). | Removed. A job has a reservation only if the trace gives it one. |
| User `00:00:00` (`data_reader.py`) | Jobs of user `00:00:00` were given to the other user of a two-user account (an ARCHER2 accounting error). | Removed. |
| HPE/LUMI modes (`data_reader.py`, `controller.py`) | `hpe_restrictlong_sliding_reservations` (sliding maintenance reservations, five variants) and `nodes_down_in_blades` (LUMI blade-down grouping). Most variants crashed (C4). | Removed, with their options. |
| ARCHER2/LUMI configs | 39 files in `configs/hpe_configs`, `hpelongres_tests`, `lumi`, `archer_experiments`. | Removed. |

Setting `system`, `nodes_down_in_blades` or
`hpe_restrictlong_sliding_reservations` in a YAML config is now an error
that names the option and what replaced it, as #20 did for the old power
options. That holds even for the "off" values (`""`, `False`), so a config
written for the old code fails loudly instead of running differently.

The removed code is recoverable from 815b9da, the last master commit that
has it.

## Hostlists: what SLURM does

SLURM parses every node list (slurm.conf `NodeName=`, `Nodes=`,
reservation node lists) with one parser, `src/common/hostlist.c` (tag
`slurm-24-05-3-1`). There is no per-system naming:

- a hostlist is comma-separated items, splitting only on commas outside
  brackets;
- an item is a name with any number of `[...]` groups; a group is a
  comma-separated list of numbers and `lo-hi` ranges;
- `_parse_single_range` sets the range's width to `strlen(lo)` and prints
  each value zero-padded to that width (`%0*lu` in `_push_range_list`), so
  `n[08-10]` is n08, n09, n10 and `n[8-10]` is n8, n9, n10;
- an invalid range (`hi < lo`, not a number) is an error.

`expand_hostlist` does the same. It replaces both the Kestrel regex and
the one-group parser, and the `expand_ranges` helper the regex used. The
old one-group parser also returned `-1` for the string `"dummy"`; nothing
produces that string, so that case is gone.

### Same names on Kestrel

A probe compared the old Kestrel parser with the generic one on every node
list the Kestrel inputs hold:

| Source | Lists | Different output |
|---|---|---|
| slurm.conf `NodeName=` | 5 | 0 |
| slurm.conf `Nodes=` items | 25 | 0 |
| current reservations (`sinfo`) | 13 | 0 |
| historic reservations (`sreport`) | 1,425 | 6 |

The six are two damaged node lists from the historic dump (each appears
on three rows). Each begins with entries that have lost their leading
`x`. The regex skipped those entries; the generic
parser turns them into 224 names that are not nodes. Reservation names
are matched to nodes by node name, so names that are not nodes are
ignored, as before. Both reservations are in December 2024, outside the
baseline window. No list differs in padding or order.

### Expansion order (finding NO1, not changed)

For a name with several groups, `expand_hostlist` varies the leftmost
group slowest, as the regex did (`itertools.product`). SLURM's
`_push_range_list` treats the last group as the range and recurses through
the groups before it from the right: the rightmost prefix group varies
slowest, the leftmost fastest, and the last group fastest of all. With two
groups the orders agree (`r[1-2]n[0,2]` is r1n0, r1n2, r2n0, r2n2 in
both). With three or more groups, counting single-value groups such as
`c[0]`, they differ:

| `a[1-2]b[1-2]c[1]` | 1st | 2nd | 3rd | 4th |
|---|---|---|---|---|
| `expand_hostlist` | a1b1c1 | a1b2c1 | a2b1c1 | a2b2c1 |
| SLURM | a1b1c1 | a2b1c1 | a1b2c1 | a2b2c1 |

Kestrel's slurm.conf writes xnames with five groups, so
`x[1-2]c[0]s[5,9]b[0]n[0]` is x1…s5, x1…s9, x2…s5, x2…s9 here, but
x1…s5, x2…s5, x1…s9, x2…s9 in SLURM.
(Checked with a scratch re-implementation of `_push_range_list`.) Order matters in SLURM because the node
table follows slurm.conf order ("nodes will be considered consecutive in
the order defined", slurm.conf(5)), and nodes of equal weight are chosen
in that order.

The sim doesn't use that order. `Partition` sorts its nodes by
`(weight, nid)`, and the nid is the node name, so nodes of equal weight are
chosen in string order (`…s10…` before `…s2…`), not slurm.conf order.
Matching SLURM means keeping the slurm.conf index per node and sorting by
`(weight, index)`, with the expansion order fixed at the same time. That
changes which nodes jobs get, so it is a tier-2 fidelity divergence, not
part of this PR. Recorded as NO1 (read: hostlist.c and slurm.conf(5); not
measured). Issue #57 (tier 2), opened in the #21 review (2026-12-28).

## Impromptu reservations

"Impromptu" is a simulator idea: a reservation an admin made at short
notice (a node repair, an outage), so the sim must not drain nodes ahead
of it, because the real machine had no warning. The dumps don't say when a
reservation was created, so the config lists them.

On Kestrel 259 reservation names contain "repair"; only one of them is
named in the config list. The other 258 were impromptu only through the
hard-coded check. A list of exact names can't cover them, so each entry is
now a name or a shell-style pattern (`fnmatch.fnmatchcase`: `*`, `?`,
`[...]`, case-sensitive like SLURM reservation names). The Kestrel configs
(committed and local) gain `"*repair*"`. No other entry in the Kestrel
list contains a pattern character, so the rest still match exactly as
before. `default_conf.yaml` shows the pattern.

## QOS `short` → reservation `shortqos`

On ARCHER2 the short QoS runs in a standing reservation named `shortqos`.
The sim reads each job's reservation from its `--reservation` submit
option, or from the supplementary file. ARCHER2's trace probably had no
submit lines (sacct's `SubmitLine` is recent), so the rule inferred the
reservation from the QOS.

SLURM never puts a job in a reservation because of its QOS: the job asks
for one, on its command line or through a site's `job_submit` script.
The generic way to give the sim that information is the trace (submit
line or the supplementary file). On any other system with a QOS named
`short`, the rule put those jobs in a reservation that probably doesn't
exist. Kestrel has no QOS `short` (0 in the QOS dump, 0 jobs). Removed
(agreed with Kevin 2026-12-28); a config map was not added, because it
would copy one site's submit script, not SLURM.

## User `00:00:00`

The ARCHER2 accounting dump had jobs whose user was `00:00:00`; the reader
gave them to the other user when the account had exactly two. It is a fix
for one site's dump, which belongs in dump cleaning. Kestrel has none (0
jobs). Removed.

## HPE/LUMI modes (C4)

The modes reconstructed site operations that the dumps did not record:

- `hpe_restrictlong_sliding_reservations`: an ARCHER2 maintenance
  reservation (`HPE_RestrictLongJobs`) that an admin script kept moving
  (the code's comment: "a maintenance script running in a screen
  session"). Variants: `dynamic`, `dynamic+const`, `dynamic+%extra`
  (estimated from down events), a file of times and node IDs, several
  files, and `<mode>-<hours>`. Code: `handle_hpe_specific_features` in
  `data_reader.py` (about 360 lines, including a `shortqos` node swap),
  the `HPE_RestrictLongJobs` collection in
  `gather_node_data_from_events_resv_and_conf`, and in `controller.py`
  the sliding-reservation setup, `handle_hpe_specific_reservations` (run
  every step) and the inspector's `NodesHPE_RestrictLongJobs` line.
- `nodes_down_in_blades`: LUMI placed the four nodes of a blade down when
  one went down. It assumed integer node IDs in blocks of four.

C4 found most variants crash (integer arithmetic on string node IDs, a
misplaced parenthesis in `set(...)`, paths split on `-`), and `dynamic`
ran without doing its skip. A plug-in was considered and rejected (agreed
with Kevin 2026-12-28): SLURM has no plug-in that generates reservations.
In SLURM these are reservations and node states that admins or scripts
created, and the generic way to give them to the sim is as data, in the
reservation and event dumps. If a site needs such a reconstruction again,
it belongs in a preprocessing script that writes dump rows, not in
`scheduler/`. The modes had no tests, their inputs were files on another
site's file system, and they could not be fixed without data to check
them against.

With both options off (Kestrel), every path was skipped:
`handle_hpe_specific_features` did nothing and the sliding-reservation
list was empty, so `handle_hpe_specific_reservations` returned at once.
Removing them changes nothing in the baseline.

`get_nodes_partitions` no longer takes the two options and returns four
values instead of five.

## ARCHER2/LUMI configs

All 39 configs in `configs/hpe_configs` (15), `hpelongres_tests` (9),
`lumi` (8) and `archer_experiments/maxage` (7) were removed (agreed with
Kevin 2026-12-28, instead of keeping them marked deprecated):

- none loads today: each lacks `sim_start`/`sim_end`, and the
  `hpelongres_tests` ones also lack `slurm_conf` and
  `considered_partitions`;
- all point at personal paths on another site's file system (the D-list,
  CONTRIBUTING §5);
- 22 of them set the removed options and would fail on that too.

#22's D-list cleanup said `configs/hpe_configs/` goes in #21; the other
three folders are the same kind of file, so they went with it.
`default_conf.yaml`, `kestrel_conf.yaml` and `trace_only_conf.yaml` lose
`system` and the HPE options.

## Not changed here

- The rack definition (first five characters of a node name; MS1): #37.
- The 256-node job-size literal (R5): #32.
- `scripts/slurm_dump.sh`'s site-specific `slurm.conf` path: #22 (SC1).
- The LUMI comment on zero association limits in `job_queue.py`: Q17, #52.
- `scripts/check_invariants.py` keeps its own hostlist expansion: it is
  self-contained by design and doesn't import `scheduler/`.
- A comment in `priority_sorters.py` called `no_partition_priority_tiers`
  "relevant for HPE ARCHER2"; PriorityTier is standard SLURM, so the
  comment now says what the flag means.

## Tests

| Test | What it checks | On master |
|---|---|---|
| `test_aux_funcs.py::test_expand_hostlist` (8 cases) | single names, ranges, lists, padding to the lower bound's width, suffixes, several groups | can't import (`expand_hostlist` is new); the old default parser raised on several groups |
| `test_aux_funcs.py::test_expand_hostlist_reads_hpe_cray_names_as_the_kestrel_parser_did` | xnames give the names and order the Kestrel regex gave | as above |
| `test_aux_funcs.py::test_expand_hostlist_rejects_invalid_hostlists` (5 cases) | `hi < lo`, non-numbers, unbalanced brackets | as above |
| `test_data_reader.py::test_node_names_need_no_system_setting` | slurm.conf xnames and padded names without `system` | fails (`NotImplementedError`) |
| `test_data_reader.py::test_impromptu_reservations_match_names_or_patterns` | no list → none impromptu; `"*repair*"` and an exact name | fails (`"repair"` was impromptu with an empty list) |
| `test_config.py::test_system_specific_options_are_rejected` | the three options fail with their reasons, even when off | fails (no error) |
| `test_reservations.py::test_a_qos_does_not_put_a_job_in_a_reservation` | a QOS `short` job with a `shortqos` reservation present runs outside it | fails (`reservation == "shortqos"`) |

`test_site_factor.py::test_the_old_power_options_are_rejected` matches
the new error text (options grouped by reason). The `test_data_reader.py`
reader fixture no longer sets `system`.

## Verification

| Check | Result |
|---|---|
| No plug-in, `configs/kestrel_baseline_conf.yaml` (local; gains `"*repair*"`, loses `system` and the HPE options), Kestrel 2024-09-01 to 09-04 | byte-identical to `results/baseline_d37ab71.pkl`: 39,620 rows × 37 columns (`scripts/compare_results.py`) |
| Power plug-in, `configs/kestrel_power_baseline_conf.yaml` (local; same edits), same window | byte-identical to `results/baseline_power_815b9da.pkl`: 39,724 rows × 38 columns |
| Old parser vs new on every Kestrel node list | as in the table above: 0 differences except the two damaged historic lists |
| `python -m pytest` | 160 passed, 1 expected failure (#49) |
| New tests on master's code | the 4 behaviour tests fail for the reason they test; the hostlist tests can't import `expand_hostlist` |
| Data-policy grep on the branch diff, this note and the review page | clean; examples use synthetic node names |

Both runs used `.venv/bin/python` (pandas 3) from the branch working
tree; the baselines are master's (d37ab71 and 815b9da), unchanged since.
