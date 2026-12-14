"""Tests for scheduler/priority_sorters.py."""
from types import SimpleNamespace

import pandas as pd

from priority_sorters import MFPrioritySorter


def test_renewable_energy_times_are_unix_seconds(tmp_path):
    # #17 (same cause as PL1): pandas 3 parses these strings to
    # datetime64[us], and the loader assumed nanoseconds, so every time came
    # out 1000x too small and each lookup clamped to the last value.
    re_fp = tmp_path / "re.csv"
    re_fp.write_text("time,re_availability\n2024-09-01 00:00:01,0.25\n2024-09-01 00:00:00,0.5\n")
    sorter = SimpleNamespace()
    MFPrioritySorter._initialize_re_map(sorter, str(re_fp))
    t0 = int(pd.Timestamp("2024-09-01").timestamp())
    assert sorter.re_map == {t0: 0.5, t0 + 1: 0.25}
    assert (sorter.re_min_time, sorter.re_max_time) == (t0, t0 + 1)
    assert MFPrioritySorter._get_re_availability(sorter, t0) == 0.5
