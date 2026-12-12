"""Tests for the parsing and output utilities in aux_funcs.py."""
from types import SimpleNamespace

import pytest

from aux_funcs import job_history_to_df


def test_job_history_to_df_fails_instead_of_dropping_a_job():
    good = SimpleNamespace(jid="1", qos=SimpleNamespace(name="normal"))
    bad = SimpleNamespace(jid="2", qos=None)  # no .name: can't be converted
    assert list(job_history_to_df([good]).jid) == ["1"]
    with pytest.raises(AttributeError):
        job_history_to_df([good, bad])


def test_job_history_to_df_keeps_none_in_text_columns():
    # #17: pandas 3 would store these columns with its string dtype, which
    # turns None into NaN, so the same run gave different values under
    # pandas 2 and 3.
    jobs = [
        SimpleNamespace(jid="1", name="a", dependency=None, ignore_in_eval=False),
        SimpleNamespace(jid="2", name=None, dependency=SimpleNamespace(raw="afterany:1"), ignore_in_eval=True),
    ]
    df = job_history_to_df(jobs)
    assert df.name.dtype == object and df.dependency.dtype == object
    assert df.name.tolist() == ["a", None]
    assert df.dependency.tolist() == [None, "afterany:1"]
    assert df.ignore_in_eval.dtype == bool


# --- SLURM time strings (DR8) ---

from datetime import timedelta  # noqa: E402

from aux_funcs import (  # noqa: E402
    expand_array_job_id, get_sbatch_cli_arg, slurm_time_to_seconds,
    timelimit_str_to_timedelta,
)


@pytest.mark.parametrize("text, seconds", [
    ("30", 30 * 60),                     # minutes
    ("05:30", 5 * 60 + 30),              # minutes:seconds
    ("01:02.500", 62.5),                 # sacct MM:SS.sss
    ("04:00:00", 4 * 3600),              # hours:minutes:seconds
    ("2-0", 2 * 86400),                  # days-hours
    ("2-03", 2 * 86400 + 3 * 3600),
    ("1-02:30", 86400 + 2 * 3600 + 30 * 60),       # days-hours:minutes
    ("1-02:30:15", 86400 + 2 * 3600 + 30 * 60 + 15),
])
def test_slurm_time_to_seconds(text, seconds):
    assert slurm_time_to_seconds(text) == seconds


@pytest.mark.parametrize("text", ["UNLIMITED", "unlimited", "INFINITE", "-1", "Partition_Limit"])
def test_slurm_time_unlimited_is_none(text):
    assert slurm_time_to_seconds(text) is None
    assert timelimit_str_to_timedelta(text) is None


@pytest.mark.parametrize("text", ["", "abc", "1:2:3:4", "1-2:3:4:5"])
def test_slurm_time_rejects_other_forms(text):
    with pytest.raises(ValueError):
        slurm_time_to_seconds(text)


def test_timelimit_str_to_timedelta():
    assert timelimit_str_to_timedelta("2-00:00:00") == timedelta(days=2)


# --- Submit-line options (DR8) ---

@pytest.mark.parametrize("line, expected", [
    (float("nan"), None),                                   # sacct NaN
    ("", None),
    ("sbatch -w n1 job.sh", "n1"),
    ("sbatch --nodelist n1 job.sh", "n1"),
    ("sbatch --nodelist=n1 job.sh", "n1"),
    ("sbatch -wn1 job.sh", "n1"),                           # attached value
    ("sbatch -vw n1 job.sh", "n1"),                         # -v takes no argument
    ("sbatch -N 2 -w n1 job.sh", "n1"),
    ("sbatch -w n1 -w n2 job.sh", "n2"),                    # last one wins
    # A boolean flag is followed by the script; the script's own -w is not sbatch's
    ("sbatch --exclusive job.sh -w x", None),
    ("sbatch --parsable job.sh --nodelist=x", None),
    ("sbatch -H job.sh -w x", None),
    ("sbatch --exclusive=user job.sh -w x", None),          # optional arg with =
    ("sbatch -- job.sh -w x", None),
    ("sbatch job.sh -w x", None),
    ("srun --pty -w n1 bash", "n1"),                        # --pty: srun flag
    ("salloc -N1 srun -w n1 bash", None),                   # srun's option, not salloc's
])
def test_get_sbatch_cli_arg_nodelist(line, expected):
    assert get_sbatch_cli_arg(line, long="--nodelist", short="-w") == expected


def test_get_sbatch_cli_arg_value_starting_with_dash():
    # A required argument is taken as is, even if it starts with "-"
    assert get_sbatch_cli_arg("sbatch --begin -1 -w n1 job.sh", long="--begin", short="-b") == "-1"
    assert get_sbatch_cli_arg("sbatch --begin -1 -w n1 job.sh", long="--nodelist", short="-w") == "n1"


# --- Job array IDs (DR8) ---

@pytest.mark.parametrize("job_id, expected", [
    ("123", ["123"]),
    ("123_4", ["123_4"]),
    ("123_[5]", ["123_5"]),
    ("123_[1-3]", ["123_1", "123_2", "123_3"]),             # inclusive
    ("123_[1-3,7]", ["123_1", "123_2", "123_3", "123_7"]),
    ("123_[0-6:3]", ["123_0", "123_3", "123_6"]),           # step
    ("123_[1-2%1]", ["123_1", "123_2"]),                    # %limit ignored
])
def test_expand_array_job_id(job_id, expected):
    assert expand_array_job_id(job_id) == expected
