"""
The backfill map keeps its blocks in time order (#34, B8).

Each backfill test used to sort the reservation's whole map (about 900 blocks
on the Kestrel baselines) to walk the first few dozen. SLURM keeps node_space
in time order instead: a list of time slots linked in order, which each job's
test walks from the start and `_add_reservation` splits in place
(backfill.c). `BackfillBlocks` does the same for the sim's map, so these tests
check that its order always matches `sorted(items())` and that it behaves as
the `defaultdict(set)` it replaces.
"""
import random
from collections import defaultdict

import pytest

from controller import BackfillBlocks, Controller
from sim_inputs import run_sim


def in_step(blocks):
    return blocks.in_order == sorted(blocks.items())


def test_blocks_given_at_the_start_are_put_in_order():
    blocks = BackfillBlocks({(600, 900): {"b"}, (0, 300): {"a"}, (0, 100): {"c"}})
    assert [interval for interval, _ in blocks.in_order] == [(0, 100), (0, 300), (600, 900)]
    assert in_step(blocks)


def test_a_missing_block_is_created_empty_and_in_order():
    blocks = BackfillBlocks({(0, 300): {"a"}, (600, 900): {"b"}})
    blocks[(300, 600)].add("c")
    assert blocks[(300, 600)] == {"c"}
    assert [interval for interval, _ in blocks.in_order] == [(0, 300), (300, 600), (600, 900)]
    # The ordered pair holds the same set, so changes to it show in both
    blocks[(0, 300)].discard("a")
    assert blocks.in_order[0] == ((0, 300), set())
    assert in_step(blocks)


def test_pop_and_del_take_the_block_out_of_the_order():
    blocks = BackfillBlocks({(0, 300): {"a"}, (300, 600): {"b"}, (600, 900): {"c"}})
    assert blocks.pop((300, 600)) == {"b"}
    del blocks[(0, 300)]
    assert list(blocks) == [(600, 900)]
    assert in_step(blocks)
    # A missing block isn't created by pop or del
    with pytest.raises(KeyError):
        blocks.pop((0, 300))
    with pytest.raises(KeyError):
        del blocks[(0, 300)]
    assert in_step(blocks)


def test_other_changes_to_the_keys_raise():
    blocks = BackfillBlocks({(0, 300): {"a"}})
    for change in (lambda: blocks.update({(1, 2): set()}),
                   lambda: blocks.setdefault((1, 2), set()),
                   blocks.popitem, blocks.clear):
        with pytest.raises(NotImplementedError):
            change()
    with pytest.raises(NotImplementedError):
        blocks |= {(1, 2): set()}
    assert in_step(blocks)


def test_it_behaves_as_a_defaultdict_of_sets_under_random_changes():
    # The map is changed the ways backfill changes it: nodes added to a
    # block (created if missing), nodes removed, empty blocks popped
    rng = random.Random(34)
    reference = defaultdict(set)
    blocks = BackfillBlocks()
    for _ in range(5000):
        start = rng.randrange(0, 20) * 60
        interval = (start, start + rng.choice((60, 600, 6000)))
        node = rng.randrange(10)
        if rng.random() < 0.6:
            reference[interval].add(node)
            blocks[interval].add(node)
        elif interval in reference:
            reference[interval].discard(node)
            blocks[interval].discard(node)
            if not reference[interval]:
                reference.pop(interval)
                blocks.pop(interval)
        assert dict(blocks) == dict(reference)
        assert in_step(blocks)


def test_the_map_stays_in_order_through_backfill_cycles(tmp_path, monkeypatch):
    # Plans, starts, B10's sync and B6's move all change the map during a
    # cycle; check the order before and after every lock hold
    holds = changed = 0
    get_backfill_jobs = Controller._get_backfill_jobs

    def checked(self, n_try):
        nonlocal holds, changed
        holds += 1
        assert all(in_step(blocks) for blocks in self.bf_free_blocks.values())
        before = {resv: list(blocks) for resv, blocks in self.bf_free_blocks.items()}
        result = get_backfill_jobs(self, n_try)
        assert all(in_step(blocks) for blocks in self.bf_free_blocks.values())
        changed += before != {resv: list(blocks) for resv, blocks in self.bf_free_blocks.items()}
        return result

    monkeypatch.setattr(Controller, "_get_backfill_jobs", checked)
    day = "2024-01-02T"
    rows = [
        # A long wide job blocks the queue's top; shorter jobs backfill
        # around it and a job ending early frees its nodes mid-cycle
        f"1|{day}00:00:00|{day}00:00:00|{day}00:01:00|COMPLETED|p|u|a|2|2|00:20:00|normal",
        f"2|{day}00:00:00|{day}00:00:00|{day}03:00:00|COMPLETED|p|u|a|1|1|03:00:00|normal",
        f"3|{day}00:00:10|{day}00:30:00|{day}01:30:00|COMPLETED|p|u|a|4|4|01:00:00|normal",
        f"4|{day}00:00:20|{day}00:10:00|{day}00:20:00|COMPLETED|p|u|a|1|1|00:30:00|normal",
        f"5|{day}00:00:30|{day}00:10:00|{day}00:40:00|COMPLETED|p|u|a|2|2|00:45:00|normal",
        f"6|{day}00:00:40|{day}00:10:00|{day}00:15:00|COMPLETED|p|u|a|1|1|00:10:00|normal",
    ]
    conf = ("PriorityWeightAge=1000\nPriorityMaxAge=1-0\n"
            "NodeName=n[1-4]\nPartitionName=p Nodes=ALL\n")
    yaml = ("bf_interval: 90\nbf_max_time: 600\nbf_yield_sleep: 58000000\n"
            "approx_bf_try_per_sec: 0.5\nbf_resolution: 60\nbf_window: 180\n"
            "max_switch_wait: 0\nbf_continue: true\n")
    results = run_sim(tmp_path, conf, rows, extra_yaml=yaml)
    # Blocks were added or removed in many holds (52 of 99 when written)
    assert holds > 0 and changed > 10
    assert results["start"].notna().all()
