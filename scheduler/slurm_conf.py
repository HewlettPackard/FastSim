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

"""
Read slurm.conf the way SLURM does, for config.py and data_reader.py.

A slurm.conf line is a series of whitespace-separated `Key=Value` pairs.
Keys are case-insensitive. `#` starts a comment anywhere on a line (`\\#` is
a literal `#`), and a line ending in a backslash continues on the next line.
Values may be double-quoted to hold spaces.
"""

import re

_PAIR = re.compile(r'([^\s=]+)=("[^"]*"|\S*)')
_COMMENT = re.compile(r'(?<!\\)#')


def read_slurm_conf(path):
    """
    Return the slurm.conf at `path` as a list of lines, each a list of
    `(key, value)` pairs in the order written. Keys keep the case they were
    written in (match them with `.lower()`); quotes around values are removed.
    Lines with no `Key=Value` pair (blank lines, comments, `Include`) are
    skipped.
    """
    lines, continued = [], ""
    with open(path) as f:
        for raw in f:
            line = _COMMENT.split(raw.rstrip("\n"), maxsplit=1)[0].replace("\\#", "#")
            if line.rstrip().endswith("\\"):
                continued += line.rstrip()[:-1] + " "
                continue
            line, continued = continued + line, ""
            pairs = [(key, value.strip('"')) for key, value in _PAIR.findall(line)]
            if pairs:
                lines.append(pairs)
    return lines


def options(pairs):
    """Return a line's pairs as a dict keyed by lowercase key (later wins)."""
    return {key.lower(): value for key, value in pairs}


# The options data_reader.py reads from each kind of definition line, in
# lowercase. anonymise_dump.py keeps only these (and the top-level options
# config.py reads) when it cleans a slurm.conf for sharing, so add an option
# here when the reader starts to use it.
definition_options = {
    "nodename": (
        "feature", "features", "weight",
        # CPUs per node, for the job size factor's cluster totals (#32)
        "cpus", "procs", "boards", "sockets", "socketsperboard", "corespersocket",
        "threadspercore", "corespeccount", "cpuspeclist",
    ),
    "nodeset": ("feature", "nodes"),
    "partitionname": ("maxtime", "nodes", "priorityjobfactor", "prioritytier", "qos"),
}
