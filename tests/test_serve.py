"""Serve mode (--serve): the slice buffer, the simulator thread and the CLI server."""
import json
import signal
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pandas as pd
import pytest
import zmq

from controller import Controller
from main import PublishingController, SliceBuffer, install_pause_handler, start_simulation
from sim_inputs import job, write_inputs

MAIN = Path(__file__).resolve().parents[1] / "scheduler" / "main.py"
JOBS = [job("1", 1), job("2", 2)]  # both run 00:30-01:30 on 4 nodes


def consume(slices, step=600):
    """Act as a client: GET every step seconds until the buffer reports the end."""
    seen = {}
    t = 0
    while True:
        try:
            seen[t] = slices.get(t)
        except RuntimeError as e:
            return seen, str(e)
        slices.ack(t)
        t += step


# --- C1 and I1: the controller as a library -----------------------------------

def test_controller_runs_without_run_logs(tmp_path):
    # C1: run_logs=None crashed with AttributeError at the first hourly
    # status print. The run covers 01:00, so it reaches that print.
    controller = Controller(write_inputs(tmp_path, JOBS), "", run_logs=None)
    controller.run_sim()
    assert sorted(j.jid for j in controller.job_history) == ["1", "2"]
    assert controller.time.hour >= 1
    assert list(tmp_path.glob("*.pkl")) == []  # no results path, no checkpoint


def test_controller_leaves_sigint_alone(tmp_path):
    # I1: constructing a Controller used to replace the SIGINT handler.
    before = signal.getsignal(signal.SIGINT)
    Controller(write_inputs(tmp_path, JOBS), "", run_logs=None)
    assert signal.getsignal(signal.SIGINT) is before


def test_pause_handler_pauses_then_aborts(tmp_path):
    # Offline mode installs it from main.py. The second Ctrl-C used to
    # raise NameError (controller.py never imported sys).
    controller = Controller(write_inputs(tmp_path, JOBS), "", run_logs=None)
    before = signal.getsignal(signal.SIGINT)
    try:
        install_pause_handler(controller)
        handler = signal.getsignal(signal.SIGINT)
        handler(signal.SIGINT, None)
        assert controller.paused
        with pytest.raises(SystemExit) as exc:
            handler(signal.SIGINT, None)
        assert exc.value.code == 1
    finally:
        signal.signal(signal.SIGINT, before)


# --- The slice buffer ----------------------------------------------------------

def test_get_beyond_the_buffer_is_refused_not_a_hang():
    # The producer stops at last_acked_t + capacity, so such a t would never
    # be published; get() used to wait for it forever.
    slices = SliceBuffer(capacity_seconds=10)
    with pytest.raises(RuntimeError, match="beyond the buffer: at most t=8"):
        slices.get(9)


def test_closed_buffer_reports_the_error_not_a_normal_end():
    slices = SliceBuffer()
    assert slices.publish(0, ["1"])
    slices.close(error="AttributeError: boom")
    slices.close()  # a later plain close keeps the error
    with pytest.raises(RuntimeError, match=r"simulation failed after t=0: AttributeError: boom"):
        slices.get(1)
    assert slices.get(0) == ["1"]  # what was published is still served
    assert not slices.publish(1, [])  # tells the producer to stop


def test_closed_buffer_without_error_is_a_normal_end():
    slices = SliceBuffer()
    slices.publish(0, [])
    slices.close()
    with pytest.raises(RuntimeError, match="simulation finished; latest available t=0"):
        slices.get(1)


# --- The simulator thread --------------------------------------------------------

def test_serve_session_runs_to_the_end_and_saves(tmp_path):
    output = tmp_path / "results.pkl"
    slices = SliceBuffer()
    controller = PublishingController(write_inputs(tmp_path, JOBS), str(output), slice_buffer=slices)
    thread = start_simulation(controller, slices, str(output))
    seen, end = consume(slices)
    thread.join(timeout=60)
    assert not thread.is_alive()
    assert end.startswith("simulation finished")
    assert slices.error is None
    # t counts seconds from init_time (00:00 here). The 4 idle nodes start
    # both 1-hour jobs within minutes of submission, so both run at 00:30.
    assert sorted(seen[1800]) == ["1", "2"]
    assert seen[0] == [] and slices.get(slices.max_published_t) == []
    assert sorted(pd.read_pickle(output).jid) == ["1", "2"]


def test_slices_change_at_the_step_that_changes_the_running_set(tmp_path):
    # Each second between two steps used to get the running set *after* the
    # later step, so starts and finishes showed up to a step gap early.
    steps = []

    class Recording(PublishingController):
        def _step(self, *args):
            before = sorted(j.jid for j in self.running_jobs)
            t = int((self.time - self._epoch).total_seconds())
            super()._step(*args)
            steps.append((t, before, sorted(j.jid for j in self.running_jobs)))

    slices = SliceBuffer()
    controller = Recording(write_inputs(tmp_path, JOBS), "", slice_buffer=slices)
    thread = start_simulation(controller, slices)
    seen, _ = consume(slices, step=1)
    thread.join(timeout=60)
    changes = [(t, before, after) for t, before, after in steps if before != after]
    assert len(changes) == 4  # two starts, two finishes
    for t, before, after in changes:
        previous = max(s for s, *_ in steps if s < t)
        assert t - previous > 1  # a real gap to get wrong
        for second in range(previous + 1, t):
            assert sorted(seen[second]) == before
        assert sorted(seen[t]) == after


def test_sim_error_reaches_the_client_and_nothing_is_saved(tmp_path, monkeypatch):
    # SV1: the client used to be told "simulation finished".
    output = tmp_path / "results.pkl"
    slices = SliceBuffer()
    controller = PublishingController(write_inputs(tmp_path, JOBS), str(output), slice_buffer=slices)

    def fail(*args):
        raise ValueError("boom")

    monkeypatch.setattr(Controller, "_step", fail)
    thread = start_simulation(controller, slices, str(output))
    _, end = consume(slices)
    thread.join(timeout=60)
    assert end.startswith("simulation failed after t=0: ValueError: boom")
    assert slices.error == "ValueError: boom"
    assert not output.exists()


def test_closing_the_buffer_stops_the_simulation_and_saves(tmp_path):
    # END or Ctrl-C: the simulator stops at its next step instead of running
    # on unthrottled, and saves what it has.
    output = tmp_path / "results.pkl"
    slices = SliceBuffer(capacity_seconds=60)
    controller = PublishingController(write_inputs(tmp_path, JOBS), str(output), slice_buffer=slices)
    thread = start_simulation(controller, slices, str(output))
    assert slices.get(0) == []
    slices.ack(0)
    slices.close()
    thread.join(timeout=60)
    assert not thread.is_alive()
    assert slices.error is None
    assert controller.time.hour == 0 and controller.time.minute < 30  # stopped early
    assert pd.read_pickle(output).empty  # no job had finished yet


# --- The command-line server --------------------------------------------------------

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_cli_serve_session(tmp_path):
    output = tmp_path / "results.pkl"
    endpoint = f"tcp://127.0.0.1:{free_port()}"
    server = subprocess.Popen(
        [sys.executable, str(MAIN), write_inputs(tmp_path, JOBS),
         "--serve", "--endpoint", endpoint, "--output", str(output)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    ctx = zmq.Context()
    sock = ctx.socket(zmq.REQ)
    sock.setsockopt(zmq.RCVTIMEO, 60_000)
    sock.connect(endpoint)

    def ask(**req):
        sock.send_json(req)
        return sock.recv_json()

    try:
        assert ask(op="INIT") == {"init_time": "2024-01-02T00:00:00"}
        # The simulator runs at most --buffer_seconds (900) past the last ACK.
        assert ask(op="GET", t=900)["error"].startswith("requested t=900 is beyond the buffer")
        seen = {}
        t = 0
        while "running_ids" in (reply := ask(op="GET", t=t)):
            seen[t] = sorted(reply["running_ids"])
            t += 600
        assert seen[1800] == ["1", "2"]
        assert reply["error"].startswith("simulation finished")
        health = ask(op="HEALTH")
        assert health["closed"] and health["error"] is None
        assert ask(op="END") == {"ok": True}
        out, _ = server.communicate(timeout=60)
    finally:
        sock.close(linger=0)
        ctx.term()
        if server.poll() is None:
            server.kill()
    assert server.returncode == 0, out
    assert sorted(pd.read_pickle(output).jid) == ["1", "2"]
    assert (tmp_path / "logs" / "logfile_results.log").exists()
