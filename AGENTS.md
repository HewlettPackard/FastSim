# AGENTS.md

Guidance for AI agents working on FastSim.

**FastSim** is a lightweight, discrete-event SLURM scheduling simulator that
replays historical workload traces (sacct/sacctmgr dumps) against a simplified
model of SLURM's scheduling behavior, for scheduling-strategy research
(including power-aware prioritization).

## Architecture

Data flow: YAML config → `SlurmDataReader` (cleans dumps) → `Controller`
(builds world state, runs event-driven loop) → job-history pickle
(pandas DataFrame) → post-processing/plots.

All source lives in `scheduler/`:

- `main.py` — CLI entry point. Offline mode (run to completion, pickle
  results) and ZMQ strict-lockstep server mode (`--serve`, for Digital Twin
  integration).
- `controller.py` — the engine. `Controller.run_sim` jumps time
  event-to-event (job submit/finish, node events, reservations, scheduler/
  backfill/fairshare intervals); `_step` runs the per-event pipeline:
  finish jobs → node events → reservations → queue step → fairshare →
  reservation scheduling → main scheduling → backfill.
- `config.py` — config loading. Precedence: YAML > `slurm.conf` > built-in
  defaults. Returns an immutable namedtuple.
- `data_reader.py` — loads/cleans the SLURM dump CSVs and `slurm.conf`. Only
  the job trace and `slurm.conf` are required; assocs (identical-shares
  fairshare tree), QOS (equal priority, no limits), node events (none), and
  reservations (none) are synthesized when their dumps are absent.
- `job_queue.py` — `Queue`, `Job`, `QOS`/`AssocLimit` (limits and holds),
  `Dependency` (after/afterok/singleton).
- `partition.py` — `Partitions`/`Partition`/`Node`; free-block tracking
  (`{reservation: {(start, end): set(nodes)}}`) is the node-availability model.
- `fairshare.py` — fairshare association tree with usage decay.
- `priority_sorters.py` — multi-factor priority (age/size/fairshare/
  partition/QOS) plus an optional site factor from a plug-in.
- `site_factor.py` — loads the site-factor plug-in (SLURM's
  `PrioritySiteFactorPlugin`); plug-ins live in `plugins/` (the
  power-aware factor is `plugins/power_site_factor.py`).
- `post_process.py`, `plotting.py` — analysis and figures.
- `interactive_shell.py` — Ctrl-C pause-time inspector of live sim state.
- `aux_funcs.py` — parsing utilities (SLURM hostlists, submit lines).

Other directories: `configs/` (YAML configs; `default_conf.yaml` is the
documented template, `kestrel_conf.yaml` the live power-aware example),
`scripts/` (SLURM dump collection and anonymisation), `tests/` (pytest, synthetic inputs),
`docs/` (paper + diagram).

Run: `python scheduler/main.py <config.yaml> --output results.pkl`
Tests: `python -m pytest` (install `requirements-dev.txt`).

Determinism matters: identical inputs must produce identical job histories
(tie-breaking uses stable unique IDs). Refactors are verified by comparing
results against a baseline run.

## Development Notes Convention

Development notes live in `dev/` and are named with a datetime tag:
`YYYYMMDDHHMM-descriptor.md` (e.g., `202603101739-project-inception.md`).

### Notes vs. issues

Issues track what we're doing and whether it's done; dev notes record what we
learned and why we decided it. Dev notes live in the repo, so the full
development record is searchable locally by anyone with a clone.

- **Issue** — a work item that gets closed: what/why plus a subtask
  checklist, decisions needing input or sign-off, blockers, status, bug
  reports and requests. Keep it high-level. Test: does it get closed, or
  does someone need to be notified?
- **Dev note** — the lab notebook: investigations and findings (including
  dead ends), design reasoning and rejected alternatives, verification
  records (what was run, config/environment, results), non-obvious "how it
  works" knowledge, and anything worth finding again later, issue or not.
  Test: will someone grep for this to learn why or how?
- **Both** — substantial work usually gets an issue for the plan and a dev
  note for the full story. Cross-reference them: the note cites the issue
  number; the issue or PR names the note's file.
- **Dev notes ship with the work.** Write the note while doing the work and
  commit it in the same PR as the change it documents; don't open a separate
  issue or PR just for a dev note.
- Both are public: describe results in aggregate and never include user or
  account names or internal reservation names (CONTRIBUTING.md §5).

When the user says "add this to development notes", "make a dev note", or
similar:

1. Get the current time by running `date '+%Y%m%d%H%M'` — do NOT guess or
   invent timestamps
2. Create a new file in `dev/` with that datetime tag and a descriptive slug
3. The note should provide **comprehensive detail** — not a summary, but a
   thorough record that gives full context to anyone reading it later
4. Include relevant background, rationale, technical details, decisions made,
   alternatives considered, and next steps
5. Reference related dev notes, code, or external resources where applicable
6. Use the standard header format: title, date, status, scope

## Rules

- Follow [CONTRIBUTING.md](CONTRIBUTING.md) — workflow (issue → branch →
  signed-off commits → PR → squash-merge), quality gate, and code standards.
- **Never add Claude to commit tags.** No `Co-Authored-By: Claude` or
  "Generated with Claude" trailers in commit messages or PR descriptions.
- Commits require DCO sign-off: `git commit -s`.
- Never commit real site data (dumps, user/account names, results) — see
  CONTRIBUTING.md §5.
- **No system-specific code in `scheduler/`** (CONTRIBUTING.md §5): no
  branches on a system name, site node naming, reservation names or vendor
  modes. Prefer generic (standard SLURM syntax) > configuration > plug-in.
