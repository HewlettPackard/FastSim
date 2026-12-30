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

from datetime import date, datetime, timedelta

import re # Needed for parsing hostlists
import itertools # Needed for parsing hostlists

import numpy as np
import pandas as pd


_PLAIN_SCALARS = (
    type(None), str, bool, int, float, complex,
    datetime, date, timedelta, np.generic, pd.Timestamp, pd.Timedelta,
)


def _first_non_plain(value):
    """
    Return the first value in `value` (searching inside lists/tuples/dicts)
    that is not a builtin, NumPy, pandas or datetime scalar, or None if all
    values are plain.
    """
    if isinstance(value, _PLAIN_SCALARS) or value is pd.NaT:
        return None
    if isinstance(value, (list, tuple)):
        items = value
    elif isinstance(value, dict):
        items = itertools.chain(value.keys(), value.values())
    else:
        return value
    for item in items:
        bad = _first_non_plain(item)
        if bad is not None:
            return bad
    return None


def job_history_to_df(job_history):
    """
    Convert a list of finished Job objects to a plain DataFrame for saving.

    Every value written is a builtin, NumPy, pandas or datetime value (or a
    list/tuple/dict of them), so a results file loads without `scheduler/`
    importable. Object-valued fields are converted: qos/partition to names,
    state to its JobState name, dependency to the dependency string as
    submitted, assigned_nodes to a sorted list of node IDs, and timeline,
    node-change and wait-history timestamps to strings; the assoc reference is dropped. A TypeError is
    raised if any other field would carry a live object.

    Used by both the periodic checkpoint and the final save so the two cannot
    drift.
    """
    jobs = []
    for job in job_history:
        # No per-job exception handling: a job that can't be converted must
        # stop the save, not silently go missing from the results.
        job_dict = {}
        for key, value in job.__dict__.items():
            if key == 'assoc':
                continue
            elif key in ['qos', 'partition', 'partition_qos']:
                job_dict[key] = value.name
            elif key == 'state':
                job_dict[key] = value.name
            elif key == 'dependency':
                job_dict[key] = None if value is None else value.raw
            elif key == 'assigned_nodes':
                job_dict[key] = sorted(node.nid for node in value)
            elif key == 'node_timeline':
                job_dict[key] = [(str(ts), cnt) for ts, cnt in value]
            elif key == 'wait_history':
                job_dict[key] = [(str(ts), reason) for ts, reason in value]
            elif key == 'node_changes':
                job_dict[key] = [(str(ts), removed, added) for ts, removed, added in value]
            else:
                job_dict[key] = value
        jobs.append(job_dict)

    # Guard: fail loudly rather than write a results file that needs the
    # simulator's classes to load (e.g. a new Job attribute holding an object).
    for job_dict in jobs:
        for key, value in job_dict.items():
            bad = _first_non_plain(value)
            if bad is not None:
                raise TypeError(
                    f"job_history_to_df: field '{key}' of job {job_dict.get('jid')} holds a "
                    f"{type(bad).__module__}.{type(bad).__qualname__}; convert it to a plain "
                    "value in job_history_to_df so results stay loadable without scheduler/."
                )

    df = pd.DataFrame(jobs)
    # pandas 3 stores a column of strings with its string dtype, which turns
    # None into NaN. Keep such columns as Python objects, so a results file
    # holds the same values whichever pandas major wrote it (#17).
    for col in df.columns:
        if df[col].dtype != object and pd.api.types.is_string_dtype(df[col].dtype):
            df[col] = pd.Series([job.get(col) for job in jobs], index=df.index, dtype=object)
    return df

def print_and_log(logger, message, sep: str | None = None, *, also_print: bool = True):
    """
    Log a message and optionally print it.

    - If sep is provided, `message` is treated as an iterable of parts and joined with sep.
    - Avoids trailing separators.
    - Safe if logger is None (print-only).
    """
    if sep is not None:
        # message is expected to be a sequence/iterable of parts
        msg = sep.join(str(x) for x in message)
    else:
        msg = str(message)

    if also_print:
        print(msg)

    if logger is not None:
        try:
            logger.info(msg)
        except Exception:
            # If a weird logger is passed, fail gracefully
            pass


def _split_outside_brackets(text):
    """Split on the commas that are not inside [...]."""
    items, depth, start = [], 0, 0
    for i, char in enumerate(text):
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
        elif char == "," and depth == 0:
            items.append(text[start:i])
            start = i + 1
    items.append(text[start:])
    return [item.strip() for item in items if item.strip()]


def _expand_range_list(body, hostlist):
    """
    Expand the inside of one bracket group, e.g. "01-03,7", to its values.
    As in SLURM's _parse_single_range (src/common/hostlist.c), each value is
    zero-padded to the width of the range's lower bound: "01-03" gives 01,
    02, 03 and "8-10" gives 8, 9, 10.
    """
    values = []
    for part in body.split(","):
        lo, _, hi = part.strip().partition("-")
        if not lo.isdigit() or (hi and not hi.isdigit()) or (hi and int(hi) < int(lo)):
            raise ValueError(f"Invalid range '{part}' in hostlist '{hostlist}'")
        width = len(lo)
        values.extend(f"{n:0{width}d}" for n in range(int(lo), int(hi or lo) + 1))
    return values


def expand_hostlist(hostlist):
    """
    Expand a SLURM hostlist to the list of node names it names, as SLURM's
    hostlist parser does: comma-separated items, each a name with any number
    of [...] range groups, e.g. "n[01-03],r[1-2]n[0,2]".

    A name with several groups is expanded with its leftmost group varying
    slowest, as the parser this replaced did. SLURM varies the rightmost
    prefix group slowest; the order affects nothing while the simulator
    orders nodes by name (see dev/ note for #21).
    """
    names = []
    for item in _split_outside_brackets(hostlist):
        # "x[1-2]c0s[5,9]" -> "x", "[1-2]", "c0s", "[5,9]"
        pieces = [piece for piece in re.split(r"(\[[^\[\]]*\])", item) if piece]
        choices = []
        for piece in pieces:
            if piece.startswith("["):
                choices.append(_expand_range_list(piece[1:-1], hostlist))
            elif "[" in piece or "]" in piece:
                raise ValueError(f"Unbalanced brackets in hostlist '{hostlist}'")
            else:
                choices.append([piece])
        names.extend("".join(combo) for combo in itertools.product(*choices))
    return names


# Options of salloc, sbatch and srun that never take their argument as a
# separate word: they take none, or an optional one written as `--opt=value`
# (long) or `-kvalue` (short). Every other option takes a required argument,
# written as `--opt value`, `--opt=value`, `-o value` or `-ovalue`. From the
# has_arg of each option in common_options[] of src/common/slurm_opt.c
# (SchedMD slurm-24.05.3).
_CLI_OPTIONS = {
    "salloc": {
        "long": {
            "bell", "contiguous", "exclusive", "get-user-env", "help", "hold",
            "immediate", "kill-command", "nice", "no-bell", "no-kill", "no-shell",
            "overcommit", "oversubscribe", "quiet", "reboot", "resv-ports",
            "spread-job", "stepmgr", "usage", "use-min-nodes", "verbose", "version",
            "x11",
        },
        "short_no_arg": "?HOQVhsv",
        "short_optional_arg": "IKk",
    },
    "sbatch": {
        "long": {
            "contiguous", "exclusive", "get-user-env", "help", "hold", "ignore-pbs",
            "nice", "no-kill", "no-requeue", "overcommit", "oversubscribe",
            "parsable", "propagate", "quiet", "reboot", "requeue", "resv-ports",
            "spread-job", "stepmgr", "test-only", "usage", "use-min-nodes",
            "verbose", "version", "wait",
        },
        "short_no_arg": "?HOQVWhsv",
        "short_optional_arg": "k",
    },
    "srun": {
        "long": {
            "bcast", "compress", "contiguous", "debugger-test", "disable-status",
            "exact", "exclusive", "external-launcher", "help", "hold", "immediate",
            "interactive", "kill-on-bad-exit", "label", "multi-prog", "nice",
            "no-allocate", "no-kill", "overcommit", "overlap", "oversubscribe",
            "preserve-env", "propagate", "pty", "quiet", "quit-on-interrupt",
            "reboot", "resv-ports", "send-libs", "spread-job", "stepmgr",
            "test-only", "unbuffered", "usage", "use-min-nodes", "verbose",
            "version", "whole", "x11",
        },
        "short_no_arg": "?EHOQVXZhlsuv",
        "short_optional_arg": "IKk",
    },
}


def get_sbatch_cli_arg(submit_line, long="", short=""):
    """
    Get the value of an option from a job's submit line (sacct SubmitLine).

    Input:
     - submit_line (str): the command line, e.g. 'sbatch -N 1 -w n1 job.sh'
     - long (str): the option's long name, e.g. '--nodelist'
     - short (str): the option's short name, e.g. '-w'

    Returns the option's value as a string, or None if it isn't given (or
    the submit line is missing). Options are read the way salloc, sbatch and
    srun read them (getopt_long with "+"): scanning stops at `--` or at the
    first word that is neither an option nor an option's argument, which is
    the script or command; its own arguments are not options. If an option is
    given more than once, the last value wins. Abbreviated long options
    (e.g. `--res` for `--reservation`) are not recognized.

    Example: get_sbatch_cli_arg('sbatch --exclusive -N 1 -w n1 job.sh -w x',
    '--nodelist', '-w') returns 'n1'.
    """
    if not isinstance(submit_line, str):
        return None
    words = submit_line.split()
    if not words:
        return None
    options = _CLI_OPTIONS.get(words[0].rsplit("/", 1)[-1], _CLI_OPTIONS["sbatch"])
    target_arg = None

    i = 1
    while i < len(words):
        word = words[i]
        if word == "--" or not word.startswith("-") or word == "-":
            break
        if word.startswith("--"):
            name, has_value, value = word[2:].partition("=")
            if not has_value:
                if name in options["long"]:
                    value = None
                else:  # required argument, in the next word
                    i += 1
                    value = words[i] if i < len(words) else None
            if long and name == long[2:]:
                target_arg = value
        else:
            # A cluster of short options, e.g. -vN2 (= -v -N 2)
            for j, char in enumerate(word[1:], start=1):
                if char in options["short_no_arg"]:
                    continue
                value = word[j + 1:]
                if char not in options["short_optional_arg"] and not value:
                    i += 1
                    value = words[i] if i < len(words) else None
                if short and char == short[1:]:
                    target_arg = value or None
                break
        i += 1

    return target_arg


# The submit-line options the simulator reads, as {job column: (long, short)}.
# data_reader.py adds each as a column of the job table; anonymise_dump.py
# keeps only these when it rewrites a SubmitLine for sharing.
SUBMIT_LINE_OPTIONS = {
    # Defer the start of the job until its dependencies are satisfied.
    "DependencyArg": ("--dependency", "-d"),
    # Allocate the job's resources from the named reservation.
    "ReservationArg": ("--reservation", ""),
    # Submit now, but defer the job's allocation until the given time.
    "BeginArg": ("--begin", "-b"),
    # Request specific hosts (the job may get more to meet its node count).
    "NodelistArg": ("--nodelist", "-w"),
    # Exclude hosts from the job's allocation.
    "ExcludeArg": ("--exclude", "-x"),
}


UNLIMITED_TIME_STRINGS = {"UNLIMITED", "INFINITE", "-1", "PARTITION_LIMIT"}


def slurm_time_to_seconds(t_str):
    """
    Convert a SLURM time string to seconds, or None for an unlimited value.

    Accepts the forms SLURM reads and prints (time_str2secs in
    src/common/parse_time.c, SchedMD slurm-24.05.3): "minutes",
    "minutes:seconds", "hours:minutes:seconds", "days-hours",
    "days-hours:minutes" and "days-hours:minutes:seconds". Seconds may have
    a fraction (sacct prints "MM:SS.sss" for short elapsed times).
    "UNLIMITED", "INFINITE" and "-1" mean no limit, as does sacct's
    "Partition_Limit" (no limit set on the job). Raises ValueError for any
    other form.

    Example: "2-00:30:00" -> 174600
    """
    text = str(t_str).strip()
    if text.upper() in UNLIMITED_TIME_STRINGS:
        return None
    try:
        days = 0
        if "-" in text:
            days, text = text.split("-", 1)
            days = int(days)
            # days-hours[:minutes[:seconds]]
            fields = (text.split(":") if text else []) + ["0"] * 3
            hours, minutes, seconds = fields[0], fields[1], fields[2]
            if text.count(":") > 2:
                raise ValueError
        else:
            fields = text.split(":")
            if len(fields) == 3:
                hours, minutes, seconds = fields
            elif len(fields) == 2:
                hours, (minutes, seconds) = 0, fields
            elif len(fields) == 1:
                hours, minutes, seconds = 0, fields[0], 0
            else:
                raise ValueError
        seconds = float(seconds) if "." in str(seconds) else int(seconds)
        return days * 86400 + int(hours) * 3600 + int(minutes) * 60 + seconds
    except ValueError:
        raise ValueError(f"Not a SLURM time string: {t_str!r}") from None


def timelimit_str_to_timedelta(t_str):
    """
    Convert a Timelimit string to a timedelta, or None if unlimited.

    See slurm_time_to_seconds for the accepted forms.

    Example input: 2-00:00:00
    Example output: timedelta(2, 0, 0, 0)
    """
    seconds = slurm_time_to_seconds(t_str)
    return None if seconds is None else timedelta(seconds=seconds)


def expand_array_job_id(job_id):
    """
    Expand a job array's JobID as sacct prints it into one JobID per task.

    sacct prints an array whose pending tasks were never split out as one
    row, e.g. "123_[1-3,7,10-14:2%4]": comma-separated task IDs and
    inclusive ranges, each range with an optional `:step`, and an optional
    `%limit` on concurrent tasks (ignored here). Any other JobID is returned
    unchanged, as a single-item list.

    Example: "123_[1-3,7]" -> ["123_1", "123_2", "123_3", "123_7"]
    """
    prefix, bracket, spec = job_id.partition("_[")
    if not bracket:
        return [job_id]
    spec = spec.rstrip("]").split("%")[0]
    task_ids = []
    for entry in spec.split(","):
        bounds, _, step = entry.partition(":")
        first, _, last = bounds.partition("-")
        task_ids.extend(range(int(first), int(last or first) + 1, int(step or 1)))
    return [f"{prefix}_{task_id}" for task_id in task_ids]


def convert_to_raw(df, cols):
    """
    Convert a string with a metric prefix character (K, M, G, T) to an integer value.
    """
    df[cols] = df[cols].astype(str)
    df[cols] = df[cols].replace(
        { "K" : "e+03", "M" : "e+06", "G" : "e+09", "T" : "e+12" }, regex=True
    ).astype(float).astype(int)
    return df
    

def split_and_mask_events(events):
    """
    Split overlapping events, so that the most recently started event is considered.
    This is helpful when there are overlapping reservations on a node, which can occur
    in instances where a node goes down while in a reservation, and an administrator
    puts it in a 'repair' reservation while the issue is diagnosed.

    Expects events of the form (start, end, name, impromptu)

    impromptu is a boolean declaring this event as either impromptu (True) or known-in-advance (False)
    """
    # Sort events based on their start time
    events.sort(key=lambda x: x[0])

    # Initialize the list to store the final processed events
    processed_events = []

    for event in events:
        start, end, name, impromptu = event

        # Create a temporary list to hold the new event segments
        new_segments = []

        for prev_start, prev_end, prev_name, prev_impromptu in processed_events:
            if prev_start < end and start < prev_end:
                # Overlap case: split the previous event
                if start > prev_start:
                    new_segments.append((prev_start, start, prev_name, prev_impromptu))
                if end < prev_end:
                    new_segments.append((end, prev_end, prev_name, prev_impromptu))
            else:
                # No overlap, keep the previous event segment
                new_segments.append((prev_start, prev_end, prev_name, prev_impromptu))

        # Add the current event as its own segment
        new_segments.append((start, end, name, impromptu))

        # Update the processed events list with the new segments
        processed_events = new_segments

    processed_events = sorted(processed_events, key=lambda x: x[0], reverse=True)

    return processed_events


def mark_skip(job, now, reason):
    if job.last_skip == reason:                # avoid spamming
        return
    job.last_skip = reason
    job.wait_history.append((now, reason))