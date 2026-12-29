# Dump scripts and data policy (#22)

- **Date:** 2026-12-28 22:00
- **Status:** Done (tier 1). Both Kestrel baselines are identical, and the
  anonymised Kestrel dump gives the same schedule (see Verification).
- **Scope:** Issue #22: SC1, SC2, DR3 (dump side), the D-list, the
  hard-coded dates and the site `slurm.conf` path, and recording the dump
  time (added to #22 in the #15 review). Findings are in
  `dev/202612101234-codebase-audit.md`.

## Summary

| Finding | Before | Now |
|---|---|---|
| SC1 | `slurm_dump.sh` ran `sreport ... -n`, so the historic-reservation file had no header and `data_reader` couldn't read it. Dates were edited inside the script; `slurm.conf` was copied from one site's path; `GrpSubmit` was listed twice. | `--start`/`--end` (default: the last 90 days), `--outdir`, `--slurm-conf`; the sreport header is written by the script; `GrpSubmit` once; `slurm.conf` is found the way SLURM finds it. |
| SC2 | `slurm_dump_anon.sh` replaced only User and Account. Submit lines, job names, reservation names, event reasons and users, the cluster name and all of `slurm.conf` went out as they were. Its association dump had no `Shares`. A job whose user had no association got an empty user. It needed bash 4, ran one subprocess per line, had no sreport dump, and fixed its event dates in the script. | A wrapper: `slurm_dump.sh` into a private temporary directory, then `scripts/anonymise_dump.py`, then the raw dump is deleted. The anonymiser replaces every identifying field (below). |
| DR3 | `withDeleted` without a flag: deleted associations can't be told apart. | `withDeleted` plus `Flags`, which SLURM 24.05 sets to `Deleted` for them. Nothing reads `Flags` yet (#43). |
| Dump time | Open node events (`TimeEnd` `Unknown`) ended at the trace's latest job end, a stand-in (#15). | The scripts write `dump_time.txt`; the new optional `dump_time` key reads it. Without it, the stand-in is used as before. |
| D-list | `configs/kestrel_conf.yaml` listed 33 internal reservation names (one a project name, one with a comment signed with initials); `default_conf.yaml` listed three. | Both list `"*repair*"`, with a comment to list a site's own. The full list stays in the local, gitignored baseline configs. |
| Site path | One site's `slurm.conf` path, hard-coded in three scripts. | Gone: `$SLURM_CONF`, then `scontrol show config`, then `/etc/slurm/slurm.conf`, in `scripts/dump_common.sh`. |

New findings from this work: SC3 (`slurm_dump.sh` association dumps lost
their shares) and SC4 (`CANCELLED by <uid>`) are fixed here; SC5
(`Fairshare=parent`), DR13 (records split over lines) and DR14 (a job
whose association isn't in the dump crashes) are recorded, not fixed. The
F2 count needs a correction. All are below.

## The full dump (`slurm_dump.sh`)

The options match `slurm_dump_user.sh`. `slurm.conf` is found as SLURM's
commands find it: `$SLURM_CONF` if set, else the `SLURM_CONF` line of
`scontrol show config` (the path the commands were built with or, in
configless mode, the cached copy), else `/etc/slurm/slurm.conf`. The
lookup is in `scripts/dump_common.sh`, sourced by `slurm_dump.sh`,
`slurm_dump_user.sh` and `check_dump_access.sh`, so the three can't drift.
A missing `slurm.conf` is an error before anything is written.

The script now stops at the first failing command (`set -euo pipefail`)
and refuses an existing output directory, so a dump is never half old and
half new. It still writes `DIR.tar.gz`; `--no-tar` skips it.

sreport has no option that drops its title lines but keeps the header:
`-n` drops both. So the script writes `Name|Nodes|Start|End|` itself, as
`slurm_dump_user.sh` already did. The Kestrel dump in use has a header
with `Id` and `TotalTime` too, so it came from another command; the reader
uses only the four columns.

## Anonymisation (`scripts/anonymise_dump.py`)

`python scripts/anonymise_dump.py IN_DIR OUT_DIR [--impromptu PATTERN]...
[--supplementary-resv FILE]`. `slurm_dump_anon.sh` takes the window options
of `slurm_dump.sh` plus `--impromptu` and `--python`, dumps into a
`mktemp -d` directory made with `umask 077`, and deletes it on exit
whether the run succeeds or fails.

**What is replaced.**

| Field | Files | Stand-in |
|---|---|---|
| user | jobs `User`, assocs `User`, events `User`, supplementary `user` (dropped there) | `user0001`, … |
| account | jobs `Account`, assocs `Account` and `ParentName` | `acct0001`, …; `root` stays `root` |
| reservation | sinfo `RESV_NAME`, sreport `Name`, `--reservation` in `SubmitLine`, supplementary `reservation` | `resv0001`, …, or `resv0001_impromptu` |
| job name | jobs `JobName` | `job0001`, … |
| node-event reason | events `Reason` | `reason0001`, … |
| canceller | jobs `State` `CANCELLED by <uid>` | `CANCELLED by 0001`, … (SC4) |
| cluster | events and sreport `Cluster` | `cluster` |
| submit line | jobs `SubmitLine` | rebuilt (below) |
| `slurm.conf` | | filtered (below) |

Each name maps to the same stand-in in every file. Stand-ins are numbered
in the sorted order of the names they replace, with a fixed width, so they
sort the same way. The simulator breaks some ties by name (fairshare
siblings, F4), so this keeps the anonymised schedule the same as the
original.

**Impromptu reservations.** The config marks reservations as impromptu by
name (`impromptu_reservation_names`), and anonymised names can't match the
site's patterns. So the anonymiser takes the same patterns (`--impromptu`,
matched with `fnmatchcase` as the reader does) and gives matching
reservations the suffix `_impromptu`. A config for the shared dump then
lists `"*_impromptu"`. The suffix comes after the number, so the order is
kept.

**Submit lines.** `SubmitLine` is rebuilt from only the options FastSim
reads: `--dependency`, `--reservation`, `--begin`, `--nodelist` and
`--exclude`, each written `--long=value`. The command is kept if it is
`sbatch`, `salloc` or `srun` and becomes `sbatch` otherwise (a wrapper's
path would name a home directory; `get_sbatch_cli_arg` reads an unknown
command as `sbatch` anyway). The option list is now one dict,
`aux_funcs.SUBMIT_LINE_OPTIONS`, used by both `data_reader.py` and the
anonymiser, so a new option the reader parses is kept automatically. A test
checks that every rebuilt line gives `get_sbatch_cli_arg` the same value for
each option (reservations renamed).

**`slurm.conf`.** It keeps the `NodeName`, `NodeSet` and `PartitionName`
lines with only the options `data_reader.py` reads
(`slurm_conf.definition_options`, new), `SchedulerParameters`, and the
top-level options `config.py` reads (the keys of `config.defaults`). Each
is written as one `Key=Value` line. Hosts (`SlurmctldHost`, `NodeAddr`,
`NodeHostname`), paths, credentials (`AccountingStoragePass`), comments and
everything else are dropped. The plan said `AllowAccounts`/`DenyAccounts`
would be renamed; they are dropped instead, because nothing reads them. A
test checks that the reader gets the same nodes, partitions and parameters
from the raw and the cleaned file. A removed option such as
`PriorityWeightPower` is dropped too, so the anonymised run doesn't print
the "not read" warning.

**What is kept.** Node names (decision (c): they show the machine's
layout, not people, and the sim needs their order and rack prefix),
partition and QOS names, job IDs, times, states, limits, shares and the
`Deleted` flag. Job `Reason` is kept: in the Kestrel trace it holds only
SLURM's pending-reason codes (e.g. `Dependency`, `QOSMaxJobsPerUserLimit`)
and `None`.

**Strict by default.** Each table lists how each column is treated. A
column it doesn't list is an error, because the anonymiser can't know
whether it is safe (a trace from a job-history database may carry e.g.
`WorkDir`). A file it doesn't recognise is left out and listed in the
report. (The plan made that an error; a `.DS_Store` in the local Kestrel
dump showed that only adds friction, since unknown files are never
written.) The supplementary reservations file, a site file, is named with
`--supplementary-resv`; only `job_id`, `array_pos` and `reservation` are
kept, the columns the reader uses.

**Split records.** sacct prints a field as it is, so a newline in a job
name or submit line splits the record over several lines. The anonymiser
joins lines until a record has the header's number of fields; a record
that overshoots (a `|` inside a field) is dropped and counted. See DR13.

**Python, not bash.** The anonymiser is Python so it can use FastSim's own
parsers (`get_sbatch_cli_arg`, `read_slurm_conf`, `config.defaults`) rather
than copies of them. The plan said "standard library only"; importing those
modules needs FastSim's environment (`requirements.txt`: pandas, PyYAML),
so the wrapper takes `--python`. On the 1 GB Kestrel trace it takes 39 s.

## DR3: deleted associations

`sacctmgr show association withDeleted` lists deleted associations with
no visible mark unless `Flags` is asked for. In SLURM 24.05
(`slurm-24-05-3-1`), `as_mysql_assoc.c:2367` sets `ASSOC_FLAG_DELETED` on a
row whose `deleted` column is set, `association_functions.c:603` prints
`Flags` with `slurmdb_assoc_flags_2_str`, and that maps the flag to
`Deleted` (`slurmdb_defs.c:1911`). So `slurm_dump.sh` asks for
`format=...,Flags`.

Leaving deleted associations out instead was rejected: a job in the window
whose association was deleted before the dump would have no association,
and that crashes the simulator (DR14). Which associations to count is the
model side, #43.

**Correction to F2.** The Kestrel association dump has the header
`Account|User|ParentName|Partition|Shares`, which is what
`slurm_dump_user.sh` writes from `sshare -aP`. sshare shows only existing
associations, so its 4,314 user associations include no deleted ones. F2's
large count is real associations without jobs in the window, not deleted
ones. #43 should read F2 that way.

## Dump time

The scripts write `dump_time.txt` (local time, `YYYY-MM-DDTHH:MM:SS`, like
the dumps) when the dump starts. The optional config key `dump_time` points
to it; `SlurmDataReader.get_dump_time` reads it, and `get_node_events` ends
open events there (no earlier than their start). Without the key the
trace's latest job end stands in, as since #15. A file that doesn't hold
one such time is an error naming the file.

The time is taken before the queries, so it is early by however long the
queries take: an event still open at query time is ended slightly early,
never late. Jobs with `End = Unknown` are still dropped (R8, #29); #29 can use the
same time.

## New findings

| ID | Finding | Status |
|---|---|---|
| SC3 | `sacctmgr ... format=...,Shares` prints the header `Share` (`sacctmgr/common.c:744`), and the fairshare loader looked for `Shares`. So every association dump made by `slurm_dump.sh` lost its real shares (warning, then 1 for all). The Kestrel dump came from sshare, which writes `Shares`, so the baseline wasn't affected. | Fixed: `_load_tree_slurm` renames `Share` to `Shares`. |
| SC4 | sacct's `State` is `CANCELLED by <uid>` for a job someone cancelled, with that person's numeric user ID (570,388 Kestrel rows, 635 IDs). The plan kept `State` as it is. The reader only checks for `CANCELLED`. | Fixed: the anonymiser numbers the IDs. |
| SC5 | sacctmgr prints `parent` in `Share` for an association with `Fairshare=parent` (`association_functions.c:598`); the loader would take that text as its shares. `slurm_dump_user.sh`'s awk turns it into 1. SLURM gives such an association its parent's fairshare. | Recorded for #43. |
| DR13 | `data_reader` reads the trace with `pd.read_csv`, which ends a row at every newline. A record split over lines becomes fragments that fail its filters (no `Timelimit` or no `Start`), so the job is dropped (job 102 in the tests). Kestrel has 76 such records, all before 2024-08-15, so the baseline window is unaffected. The anonymiser joins them, so an anonymised dump can hold jobs the raw one loses (a test shows this). | Recorded; the reader could join lines the same way. For #29, which already changes which trace jobs are read. |
| DR14 | A job whose association isn't in the association dump raises `KeyError` at submit (`job_queue.py:295`, `self.assoc_limits[new_job.assoc]`). Found while writing the tests. | Recorded for #43 (which associations the tree holds). |

## Testing the scripts

The scripts call `sacct`, `sacctmgr`, `sinfo`, `sreport`, `scontrol` and
`sshare`, which exist only on a cluster. `tests/test_dump_scripts.py` puts
fake versions first on `PATH`. Each logs its arguments to `$FAKE_LOG` and
prints a small made-up site's data (`$FAKE_DATA`) in the form the real
command prints it: pipe-separated with a trailing `|`, sinfo's aligned
columns, sreport without a header, `scontrol show config`'s
`SLURM_CONF = ...` line. The site's names (users, accounts, reservations,
hosts, paths, a password) are listed in `SECRETS`, and the anonymisation
tests check that none survives in any output file.

Two practical points:

- The fakes are written once per test session. On macOS the first run of a
  newly written executable takes about 2.5 s (the system checks it); with
  fakes written per test, the module took 55 s, and now it takes 6 s.
- The scripts must run on bash 3.2 (macOS) as well as on clusters: no
  `declare -A`, and `${ARR[@]+"${ARR[@]}"}` for arrays that may be empty
  under `set -u`.

## Not changed here

- The reservation flags/users/accounts dump (R1 Option A) is #40; the
  anonymiser will need rules for those columns then.
- Node names are not anonymised (decision (c)). Renaming them would need
  hostlist compression and keeping their order and rack prefix; a separate
  issue if wanted.
- DR13, DR14 and SC5 (above).
- The `TODO` above the submit-line parsing in `data_reader.py` ("should be
  handled by changing the slurm_dump.sh script to get these directly from
  sacct") stays: sacct has no fields for these options (the SubmitLine is
  the only record of them).

## Tests

| Test | Checks |
|---|---|
| `test_slurm_dump_writes_every_file` | every file; the sreport header (SC1); `dump_time.txt`; `slurm.conf` copied as is |
| `test_slurm_dump_passes_the_window_and_asks_for_deleted_flags` | the window reaches sacct, sreport and the events query; `withDeleted` and `Flags` (DR3); `GrpSubmit` once |
| `test_slurm_dump_tars_by_default_and_refuses_an_existing_outdir` | tar; no overwrite |
| `test_slurm_dump_finds_slurm_conf_as_slurm_does` (3 cases) | `--slurm-conf`, `$SLURM_CONF`, `scontrol show config` |
| `test_slurm_dump_without_a_slurm_conf_is_an_error` | error, nothing written |
| `test_the_dump_runs_in_the_simulator` | the raw dump loads and runs; open events end at the dump time; the split job is dropped (DR13) |
| `test_sacctmgr_share_header_gives_real_shares` | SC3: accounts get 40 and 60 shares (1 and 1 without the fix) |
| `test_no_name_survives` | no `SECRETS` entry in any anonymised file |
| `test_names_map_the_same_everywhere_and_keep_their_order` | stand-ins consistent across files and sorted like the names; `Share` and `Deleted` kept; `root` kept |
| `test_submit_lines_keep_only_the_options_fastsim_reads`, `test_rebuilt_submit_lines_parse_the_same` (6 cases) | rebuilt submit lines |
| `test_impromptu_reservations_are_marked` | `_impromptu` suffix |
| `test_slurm_conf_keeps_only_what_fastsim_reads` | the cleaned file; the reader's nodes, partitions and parameters are the same |
| `test_the_anonymised_dump_schedules_the_same` | same starts, ends, nodes, submits, partitions and QOS from raw and anonymised dumps; reservation renamed |
| `test_a_job_split_over_lines_runs_from_the_anonymised_dump` | DR13 |
| `test_a_split_record_is_joined_and_a_broken_one_dropped` | joining and the dropped count |
| `test_the_user_id_that_cancelled_a_job_is_replaced` | SC4 |
| `test_unknown_files_are_left_out_and_unknown_columns_refused` | strictness |
| `test_a_supplementary_reservations_file_keeps_only_what_the_reader_reads` | the supplementary file |
| `test_slurm_dump_anon_leaves_no_raw_dump`, `test_slurm_dump_anon_deletes_the_raw_dump_when_it_fails` | the wrapper, end to end |
| `test_slurm_dump_user_finds_slurm_conf_and_records_the_dump_time`, `test_check_dump_access_reports_the_slurm_conf_scontrol_gives` | the other two scripts |
| `test_open_node_event_lasts_until_the_dump_time`, `test_a_malformed_dump_time_is_an_error` (`test_data_reader.py`) | `dump_time` |

## Verification

| Check | Result |
|---|---|
| No plug-in, `configs/kestrel_baseline_conf.yaml` (local, unchanged), Kestrel 2024-09-01 to 09-04 | byte-identical to `results/baseline_d37ab71.pkl`: 39,620 rows × 37 columns (`scripts/compare_results.py`) |
| Power plug-in, `configs/kestrel_power_baseline_conf.yaml` (local, unchanged), same window | byte-identical to `results/baseline_power_815b9da.pkl`: 39,724 rows × 38 columns |
| Kestrel dump anonymised (`--impromptu` with the local config's list, `"*repair*"` and 33 names; `--supplementary-resv`), both configs run on it with `impromptu_reservation_names: ["*_impromptu"]` | same rows and columns as both baselines. Only `user`, `account`, `name` and `reservation` differ (the last in 19 and 18 rows), each one-to-one with the original values |
| Anonymiser report on the Kestrel dump | 1,717 users, 605 accounts, 417 reservations (330 impromptu), 481,213 job names, 15,221 event reasons, 635 cancelling user IDs replaced; 0 records dropped; 1 file left out (`.DS_Store`) |
| Leak check on the anonymised Kestrel dump | every renamed column holds only stand-ins, and every `SubmitLine` only the five options; every real user, account, reservation and cluster name, and the controller hosts, searched as a token in every file: hits only where a partition or QOS name equals a user or reservation name (partition and QOS names are kept) |
| `python -m pytest` | 192 passed, 1 expected failure (#49) |
| Data-policy grep on the branch diff, this note and the review page | clean |

All runs used `.venv/bin/python` (pandas 3) from the branch working tree.
The anonymised dump and its runs stayed in the session scratchpad and were
deleted afterwards.
