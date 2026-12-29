#!/usr/bin/env python3
"""
Anonymise a FastSim dump directory so it can be shared.

Usage:
    python scripts/anonymise_dump.py IN_DIR OUT_DIR [--impromptu PATTERN]...
                                     [--supplementary-resv FILE]

IN_DIR is a dump as slurm_dump.sh or slurm_dump_user.sh writes it. OUT_DIR
(which must not exist) gets the same files with every name that identifies
a person, an account, a reservation or the site replaced:

- users -> user0001, ...; accounts -> acct0001, ... (root stays root);
  reservations -> resv0001, ...; job names -> job0001, ...; node-event
  reasons -> reason0001, ...; the user ID in a job state "CANCELLED by
  <uid>" -> a number from 0001; the cluster name -> cluster. Each name maps to
  the same stand-in in every file, and stand-ins sort in the same order as
  the names they replace, so name-ordered tie-breaks run the same way.
- A reservation whose name matches an --impromptu pattern (shell-style, as
  in the config's impromptu_reservation_names) gets the suffix
  "_impromptu" (e.g. resv0007_impromptu), so a shared config can list
  "*_impromptu".
- SubmitLine is rebuilt from only the options FastSim reads
  (aux_funcs.SUBMIT_LINE_OPTIONS), e.g. "sbatch --dependency=afterok:12
  --reservation=resv0003"; scripts, paths, accounts and everything else on
  the line are dropped.
- slurm.conf keeps only the options FastSim reads: the NodeName, NodeSet
  and PartitionName lines with the options in slurm_conf.definition_options,
  SchedulerParameters, and the top-level options config.py reads. Hosts,
  paths, credentials and comments are dropped.

Kept as they are: node names, partition and QOS names, job IDs, times,
states, limits and shares.

The anonymiser only writes what it knows to be clean: a file it doesn't
recognise is left out (and listed in its report; name a supplementary
reservations file with --supplementary-resv), and a column it doesn't know
is an error. A record split over
several lines (a newline inside a job name or submit line, which sacct
prints as is) is joined back together; a record that still has the wrong
number of fields is dropped and counted.

It uses FastSim's own parsers, so run it with FastSim's Python environment
(requirements.txt).
"""

import argparse
import os
import re
import sys
from fnmatch import fnmatchcase
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scheduler"))

from aux_funcs import SUBMIT_LINE_OPTIONS, get_sbatch_cli_arg  # noqa: E402
from config import defaults  # noqa: E402
from slurm_conf import definition_options, read_slurm_conf  # noqa: E402

# The dumps are read and written as ISO-8859-1, as data_reader.py reads the
# job trace: every byte maps to one character, so nothing is lost.
ENCODING = "ISO-8859-1"


class NameMap:
    """
    Stand-ins for one kind of name. Names are added first; `freeze` then
    numbers them in sorted order, so the stand-ins sort like the names.
    """

    def __init__(self, prefix, keep=()):
        self.prefix = prefix
        self.keep = set(keep)
        self.names = set()
        self.mapping = None

    def add(self, name):
        if name and name not in self.keep:
            self.names.add(name)

    def freeze(self, suffix=lambda name: ""):
        width = max(4, len(str(len(self.names))))
        self.mapping = {
            name: f"{self.prefix}{number:0{width}d}{suffix(name)}"
            for number, name in enumerate(sorted(self.names), start=1)
        }

    def __getitem__(self, name):
        if not name or name in self.keep:
            return name
        return self.mapping[name]


class Maps:
    def __init__(self, impromptu_patterns):
        self.impromptu_patterns = impromptu_patterns
        self.user = NameMap("user")
        self.account = NameMap("acct", keep=("root",))
        self.reservation = NameMap("resv")
        self.job_name = NameMap("job")
        self.reason = NameMap("reason")
        self.uid = NameMap("")

    def freeze(self):
        for name_map in (self.user, self.account, self.job_name, self.reason, self.uid):
            name_map.freeze()
        self.reservation.freeze(
            lambda name: "_impromptu"
            if any(fnmatchcase(name, pattern) for pattern in self.impromptu_patterns)
            else ""
        )


# sacct prints a job cancelled by someone as "CANCELLED by <uid>", with the
# canceller's numeric user ID; data_reader.py only checks for "CANCELLED".
_CANCELLED_BY = re.compile(r"(CANCELLED by )(\d+)")


def _reservations(value):
    """The reservation names in a --reservation value (a comma-separated list)."""
    return value.split(",") if value else []


def _submit_line_reservations(line):
    return _reservations(get_sbatch_cli_arg(line, *SUBMIT_LINE_OPTIONS["ReservationArg"]))


def rebuild_submit_line(line, maps):
    """
    Rewrite a submit line with only the options FastSim reads, so that
    get_sbatch_cli_arg gives the same value for each (reservations renamed).
    """
    words = line.split()
    if not words:
        return ""
    command = words[0].rsplit("/", 1)[-1]
    if command not in ("salloc", "sbatch", "srun"):
        command = "sbatch"  # get_sbatch_cli_arg reads unknown commands as sbatch
    rebuilt = [command]
    for column, (long, short) in SUBMIT_LINE_OPTIONS.items():
        value = get_sbatch_cli_arg(line, long=long, short=short)
        if value is None:
            continue
        if column == "ReservationArg":
            value = ",".join(maps.reservation[name] for name in _reservations(value))
        rebuilt.append(f"{long}={value}")
    return " ".join(rebuilt)


# How each dump treats its columns: "keep" as is, or rename with a NameMap
# ("user", "account", ...), or "drop". A column not listed is an error.
# The trailing "" is the empty field after the last "|" of sacct -p output.
_JOB_COLUMNS = {
    "User": "user", "Account": "account", "JobName": "job_name", "SubmitLine": "submit_line",
    "State": "state",
    **dict.fromkeys((
        "AllocNodes", "ConsumedEnergyRaw", "Elapsed", "End", "ExitCode", "Flags", "JobID",
        "Partition", "QOS", "Reason", "ReqNodes", "Start", "Submit", "Timelimit", "",
    ), "keep"),
}
_ASSOC_COLUMNS = {
    "User": "user", "Account": "account", "ParentName": "account",
    # sacctmgr prints Shares as "Share"; the sshare-based dump writes "Shares"
    **dict.fromkeys(("Partition", "Share", "Shares", "MaxJobs", "MaxSubmit", "Flags", ""), "keep"),
}
_QOS_COLUMNS = dict.fromkeys((
    "Name", "Priority", "GrpTRES", "GrpJobs", "GrpSubmit", "MaxTRESPU", "MaxJobsPU",
    "MaxJobsPA", "MaxSubmitPU", "MaxSubmitPA", "MaxSubmit", "MaxJobs", "",
), "keep")
_EVENT_COLUMNS = {
    "Cluster": "cluster", "Reason": "reason", "User": "user",
    **dict.fromkeys(("NodeName", "TimeStart", "TimeEnd", "State", ""), "keep"),
}
_SINFO_COLUMNS = {
    "RESV_NAME": "reservation",
    **dict.fromkeys(("STATE", "START_TIME", "END_TIME", "DURATION", "NODELIST", ""), "keep"),
}
_SREPORT_COLUMNS = {
    "Name": "reservation", "Cluster": "cluster",
    **dict.fromkeys(("Id", "Nodes", "Start", "End", "TotalTime", ""), "keep"),
}
# data_reader.read_supplementary_reservations reads job_id, array_pos and
# reservation; the rest is dropped.
_SUPPLEMENTARY_COLUMNS = {
    "reservation": "reservation",
    **dict.fromkeys(("job_id", "array_pos"), "keep"),
    **dict.fromkeys(("submit_time", "user", "account", "partition", ""), "drop"),
}

TABLES = {
    "sacct_jobs.csv": _JOB_COLUMNS,
    "sacctmgr_assocs.csv": _ASSOC_COLUMNS,
    "sacctmgr_qos.csv": _QOS_COLUMNS,
    "sacctmgr_events.csv": _EVENT_COLUMNS,
    "sinfo_resv.csv": _SINFO_COLUMNS,
    "sreport_resv.csv": _SREPORT_COLUMNS,
}
COPIED = ("dump_time.txt",)


def read_table(path):
    """
    Yield the header and then each record of a "|"-separated dump as a list
    of fields. Lines are joined until a record has the header's number of
    fields; `dropped` (the generator's return value) counts records that
    overshoot it.
    """
    with open(path, encoding=ENCODING, newline="") as f:
        header = f.readline().rstrip("\n").split("|")
        yield header
        width, pending, dropped = len(header), None, 0
        for line in f:
            line = line.rstrip("\n")
            pending = line if pending is None else pending + "\n" + line
            fields = pending.split("|")
            if len(fields) < width:
                continue
            if len(fields) == width:
                yield fields
            else:
                dropped += 1
            pending = None
        if pending is not None:
            dropped += 1
    return dropped


def check_columns(path, header, rules):
    unknown = [column for column in header if column not in rules]
    if unknown:
        raise SystemExit(
            f"{path}: columns {unknown} are not known to be safe to share. Remove them, "
            "or add them to anonymise_dump.py with how to treat them."
        )


def collect_names(path, rules, maps):
    """First pass: add every name in the table to its map."""
    records = read_table(path)
    header = next(records)
    check_columns(path, header, rules)
    for fields in records:
        for column, value in zip(header, fields):
            rule = rules[column]
            if rule in ("user", "account", "reservation", "job_name", "reason"):
                getattr(maps, rule).add(value)
            elif rule == "submit_line":
                for name in _submit_line_reservations(value):
                    maps.reservation.add(name)
            elif rule == "state":
                for match in _CANCELLED_BY.finditer(value):
                    maps.uid.add(match.group(2))


def write_table(path, out_path, rules, maps):
    """Second pass: write the table with every name replaced."""
    records = read_table(path)
    header = next(records)
    columns = [i for i, column in enumerate(header) if rules[column] != "drop"]
    with open(out_path, "w", encoding=ENCODING, newline="") as out:
        out.write("|".join(header[i] for i in columns) + "\n")
        while True:
            try:
                fields = next(records)
            except StopIteration as done:
                return done.value
            row = []
            for i in columns:
                rule, value = rules[header[i]], fields[i]
                if rule == "keep":
                    value = value.replace("\n", " ")
                elif rule == "submit_line":
                    value = rebuild_submit_line(value, maps)
                elif rule == "state":
                    value = _CANCELLED_BY.sub(lambda m: m.group(1) + maps.uid[m.group(2)], value)
                elif rule == "cluster":
                    value = "cluster" if value else ""
                else:
                    value = getattr(maps, rule)[value]
                row.append(value)
            out.write("|".join(row) + "\n")


def _conf_value(value):
    return f'"{value}"' if any(c.isspace() for c in value) else value


def clean_slurm_conf(path, out_path):
    """Write the parts of slurm.conf FastSim reads, one Key=Value line each."""
    top_level = {key.lower() for key in defaults} | {"schedulerparameters"}
    lines = []
    for pairs in read_slurm_conf(path):
        kind = pairs[0][0].lower()
        if kind in definition_options:
            kept = [pairs[0]] + [
                (key, value) for key, value in pairs[1:] if key.lower() in definition_options[kind]
            ]
            lines.append(kept)
        else:
            lines.extend([(key, value)] for key, value in pairs if key.lower() in top_level)
    with open(out_path, "w", encoding=ENCODING) as out:
        for pairs in lines:
            out.write(" ".join(f"{key}={_conf_value(value)}" for key, value in pairs) + "\n")


def anonymise(in_dir, out_dir, impromptu_patterns=(), supplementary_resv=None):
    """Anonymise the dump in in_dir into out_dir; return counts for the report."""
    in_dir, out_dir = Path(in_dir), Path(out_dir)
    tables = dict(TABLES)
    if supplementary_resv:
        tables[supplementary_resv] = _SUPPLEMENTARY_COLUMNS
    known = set(tables) | set(COPIED) | {"slurm.conf"}
    present = sorted(os.listdir(in_dir))
    # Files it doesn't know are not written: it can't tell what they hold.
    left_out = [name for name in present if name not in known or not (in_dir / name).is_file()]

    maps = Maps(impromptu_patterns)
    tables = {name: rules for name, rules in tables.items() if name in present}
    for name, rules in tables.items():
        collect_names(in_dir / name, rules, maps)
    maps.freeze()

    out_dir.mkdir(parents=True, exist_ok=False)
    dropped = {}
    for name, rules in tables.items():
        dropped[name] = write_table(in_dir / name, out_dir / name, rules, maps)
    if "slurm.conf" in present:
        clean_slurm_conf(in_dir / "slurm.conf", out_dir / "slurm.conf")
    for name in COPIED:
        if name in present:
            (out_dir / name).write_bytes((in_dir / name).read_bytes())

    return {
        "users": len(maps.user.names),
        "accounts": len(maps.account.names),
        "reservations": len(maps.reservation.names),
        "impromptu reservations": sum(v.endswith("_impromptu") for v in maps.reservation.mapping.values()),
        "job names": len(maps.job_name.names),
        "event reasons": len(maps.reason.names),
        "cancelling user IDs": len(maps.uid.names),
        "dropped records": {name: count for name, count in dropped.items() if count},
        "files left out": left_out,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Anonymise a FastSim dump directory for sharing (see the module docstring)."
    )
    parser.add_argument("in_dir", help="the dump to anonymise")
    parser.add_argument("out_dir", help="where to write the anonymised dump (must not exist)")
    parser.add_argument(
        "--impromptu", action="append", default=[], metavar="PATTERN",
        help='mark reservations whose name matches PATTERN (e.g. "*repair*") as impromptu; repeatable',
    )
    parser.add_argument(
        "--supplementary-resv", metavar="FILE",
        help="file name, in IN_DIR, of a supplementary reservations file (config supplementary_resv)",
    )
    args = parser.parse_args(argv)
    counts = anonymise(args.in_dir, args.out_dir, args.impromptu, args.supplementary_resv)
    print(f"Anonymised {args.in_dir} into {args.out_dir}:")
    for what, count in counts.items():
        print(f"  {what}: {count}")


if __name__ == "__main__":
    main()
