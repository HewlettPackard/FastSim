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
