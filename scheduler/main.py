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

import argparse
import traceback
import threading
import signal
import sys
from datetime import timedelta

import numpy as np
import pandas as pd
import zmq

from aux_funcs import job_history_to_df
from controller import Controller
from logging_setup import setup_run_logs


class SimulationStopped(Exception):
    """The slice buffer was closed (client END or Ctrl-C), so the simulator stops."""


class SliceBuffer:
    """
    Thread-safe strict-lockstep buffer for per-second slices.

    Invariants:
      - Producer (FastSim) calls publish(t, state) in increasing t.
      - Consumer (Digital Twin) calls GET(t) in order and server calls ack(t) after reply.
      - Backpressure: publish() blocks while (t - last_acked_t) >= capacity_seconds.
      - Memory is bounded: on ack(t), drop all slices < last_acked_t.
      - The producer can run at most capacity - 1 seconds past last_acked_t, so
        get(t) rejects a t beyond that instead of waiting forever.
      - close(error) records why the simulation ended, and get() reports it.
    """
    def __init__(self, capacity_seconds=900):
        self.capacity = int(capacity_seconds)
        self.buf = {}               # t -> list[str]
        self.max_published_t = -1   # largest t published so far
        self.last_acked_t = -1      # largest t acknowledged by client
        self.closed = False
        self.error = None           # why the simulation failed, if it did
        self._cv = threading.Condition()

    # Called by the simulator thread after each step. Returns False if the
    # buffer is closed, so the simulator can stop.
    def publish(self, t: int, running_ids):
        with self._cv:
            # Strict backpressure: don't let producer get ahead by >= capacity
            while not self.closed and (t - self.last_acked_t) >= self.capacity:
                self._cv.wait()

            if self.closed:
                return False

            self.buf[t] = list(running_ids)
            if t > self.max_published_t:
                self.max_published_t = t
            self._cv.notify_all()
            return True

    # Called by the server thread when a client requests t
    def get(self, t: int):
        with self._cv:
            # Disallow going backwards (older than last ack)
            if t < self.last_acked_t:
                raise RuntimeError(f"requested t={t} < last_acked_t={self.last_acked_t}")
            # The producer blocks at last_acked_t + capacity, so a later t would never arrive
            if t >= self.last_acked_t + self.capacity:
                raise RuntimeError(
                    f"requested t={t} is beyond the buffer: at most t={self.last_acked_t + self.capacity - 1} "
                    f"until a later t is acknowledged (--buffer_seconds {self.capacity})"
                )
            # Wait until t is produced or simulation is closed
            while not self.closed and t > self.max_published_t:
                self._cv.wait()
            if self.closed and t > self.max_published_t:
                if self.error:
                    raise RuntimeError(f"simulation failed after t={self.max_published_t}: {self.error}")
                raise RuntimeError(f"simulation finished; latest available t={self.max_published_t}, requested t={t}")
            return list(self.buf[t])

    # Called by the server thread AFTER replying to GET(t)
    def ack(self, t: int):
        with self._cv:
            if t > self.last_acked_t:
                self.last_acked_t = t
                # Free memory: drop all slices strictly older than last_acked_t
                to_delete = [k for k in self.buf.keys() if k < self.last_acked_t]
                for k in to_delete:
                    self.buf.pop(k, None)
            self._cv.notify_all()

    def close(self, error=None):
        with self._cv:
            if error and self.error is None:
                self.error = error
            self.closed = True
            self._cv.notify_all()


class PublishingController(Controller):
    """
    Publishes an authoritative running-set slice for each whole second crossed.
    Scheduling/backfill logic is untouched; we only add post-step publishing.
    """
    def __init__(self, *args, slice_buffer: SliceBuffer, **kwargs):
        super().__init__(*args, **kwargs)
        self._slices = slice_buffer
        self._epoch = self.init_time
        self._last_pub_t = -1
        self._last_running_ids = []
        # Publish initial state (t=0)
        self._maybe_publish()

    def _maybe_publish(self):
        """
        Publish a slice for every whole second crossed since the last step.
        The running set changes only at steps, so the seconds before this
        step keep the set left by the previous step, and this step's second
        gets the set after this step.
        """
        sec = int((self.time - self._epoch).total_seconds())
        running_ids = [job.jid for job in self.running_jobs]
        for t in range(self._last_pub_t + 1, sec + 1):
            ids = running_ids if t == sec else self._last_running_ids
            if not self._slices.publish(t, ids):
                raise SimulationStopped()
            self._last_pub_t = t
        self._last_running_ids = running_ids

    def _step(self, run_main_and_resv_scheduler, sched_depth, bf, fairtree):
        super()._step(run_main_and_resv_scheduler, sched_depth, bf, fairtree)
        self._maybe_publish()


def print_sim_result(controller):
    max_submit = max(controller.job_history, key=lambda job: job.true_submit).true_submit
    job_history = [
        job for job in controller.job_history
        if ((controller.init_time + timedelta(days=2) < job.true_submit < max_submit - timedelta(days=2))
            and not job.ignore_in_eval)
    ]
    data_bd_slowdowns = [
        max(((job.runtime + job.true_job_start - job.true_submit) /
             max(job.runtime, controller.config.bd_threshold)), 1)
        for job in job_history
    ]
    sim_bd_slowdowns = [
        max((job.end - job.submit) / max(job.runtime, controller.config.bd_threshold), 1)
        for job in job_history
    ]
    data_wait_times = [
        (job.true_job_start - job.true_submit).total_seconds() / 3600.0
        for job in job_history
    ]
    sim_wait_times = [
        (job.start - job.submit).total_seconds() / 3600.0
        for job in job_history
    ]
    print(
        "True starts mean bd slowdown={}+-{} (total = {})\n".format(
            np.mean(data_bd_slowdowns), np.std(data_bd_slowdowns), np.sum(data_bd_slowdowns)
        ) +
        "Scheduling sim mean bd slowdown={}+-{} (total = {})\n".format(
            np.mean(sim_bd_slowdowns), np.std(sim_bd_slowdowns), np.sum(sim_bd_slowdowns)
        ) +
        "True starts mean wait time={}+-{} hrs (total = {} hrs)\n".format(
            np.mean(data_wait_times), np.std(data_wait_times), np.sum(data_wait_times)
        ) +
        "Scheduling sim mean wait time={}+-{}hrs (total = {} hrs)\n".format(
            np.mean(sim_wait_times), np.std(sim_wait_times), np.sum(sim_wait_times)
        )
    )


# -----------------------------
# Server loop (parallel mode)
# -----------------------------
def serve(controller: PublishingController, slices: SliceBuffer, endpoint: str):
    """
    REQ/REP server with strict lockstep:
      - GET  { "t": int }  -> { "t": int, "running_ids": [str, ...] } then ack(t)
      - INIT               -> { "init_time": ISO8601 }
      - HEALTH             -> { "latest_t": int, "last_acked_t": int, "closed": bool, "error": str|null }
      - END                -> { "ok": true }
    """
    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.REP)
    sock.bind(endpoint)

    print(f"[FastSim] Serving slices on {endpoint}")
    print(f"[FastSim] init_time = {controller.init_time.isoformat()}")

    while True:
        req = sock.recv_json()
        op = req.get("op", "GET")
        try:
            if op == "GET":
                t = int(req["t"])
                running_ids = slices.get(t)  # blocks until t exists
                sock.send_json({"t": t, "running_ids": running_ids})
                # Strict lockstep: advance low-watermark only AFTER reply
                slices.ack(t)
            elif op == "INIT":
                sock.send_json({"init_time": controller.init_time.isoformat()})
            elif op == "HEALTH":
                sock.send_json({
                    "latest_t": slices.max_published_t,
                    "last_acked_t": slices.last_acked_t,
                    "closed": slices.closed,
                    "error": slices.error,
                })
            elif op == "END":
                sock.send_json({"ok": True})
                break
            else:
                sock.send_json({"error": f"unknown op '{op}'"})
        except Exception as e:
            sock.send_json({"error": str(e)})

    sock.close(linger=1000)
    print("[FastSim] Server exiting…")



def start_simulation(controller, slices: SliceBuffer, output="", max_steps=0):
    """
    Run the simulation in a background thread and return the thread.

    When the simulation ends, or stops because the buffer was closed
    (client END or Ctrl-C stop it at its next step), the job history is
    saved to output (if given), as in offline mode, and then the buffer is
    closed. So by the time clients see "simulation finished", the results
    are saved. If the simulation or the save raises, the error is recorded
    in the buffer and clients get it instead of "simulation finished"; a
    failed simulation saves nothing.
    """
    def _run():
        try:
            try:
                controller.run_sim(max_steps=max_steps)
                print("\n[FastSim] Simulation finished.")
            except SimulationStopped:
                print(f"\n[FastSim] Session ended; simulation stopped at {controller.time}.")
            if output:
                print(f"[FastSim] Saving job history to {output}")
                job_history_to_df(controller.job_history).to_pickle(output)
        except Exception as e:
            traceback.print_exc()
            slices.close(error=f"{type(e).__name__}: {e}")
            print("[FastSim] Simulation failed.")
        finally:
            slices.close()

    sim_thread = threading.Thread(target=_run, daemon=True)
    sim_thread.start()
    return sim_thread


def install_pause_handler(controller):
    """
    Ctrl-C pauses the simulation and opens the interactive shell; a second
    Ctrl-C while paused aborts. Command-line offline mode only.
    """
    def _sigint(signum, frame):
        if not controller.paused:
            print("\n[SIM] Pausing…  (Ctrl-C again to abort)\n")
            controller.pause()
        else:
            print("\n[SIM] Aborting immediately!\n")
            sys.exit(1)

    signal.signal(signal.SIGINT, _sigint)


def main(args):
    if args.serve:
        # Strict-lockstep server mode
        slices = SliceBuffer(capacity_seconds=args.buffer_seconds)
        controller = PublishingController(
            args.config_file, args.output,
            run_logs=setup_run_logs(args.output) if args.output else None,
            slice_buffer=slices
        )

        # Simulator in background; will block itself via slices.publish when client is behind
        sim_thread = start_simulation(controller, slices, args.output, args.max_steps)

        # Handle Ctrl-C gracefully
        def _sigint(signum, frame):
            print("\n[FastSim] SIGINT: stopping server.")
            slices.close()
            sys.exit(0)

        signal.signal(signal.SIGINT, _sigint)

        try:
            serve(controller, slices, args.endpoint)
        finally:
            # Stop the simulator at its next step and wait for it to save.
            slices.close()
            sim_thread.join()
        if slices.error:
            sys.exit(1)
        return

    # Offline mode
    run_logs = setup_run_logs(args.output)

    controller = Controller(
        args.config_file, args.output, run_logs=run_logs
    )
    install_pause_handler(controller)

    controller.run_sim(max_steps=args.max_steps)
    print_sim_result(controller)

    print('Saving Job History at End of Simulation.')
    job_history_to_df(controller.job_history).to_pickle(args.output)


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser()

    # Configuration file
    parser.add_argument("config_file", type=str)

    # Filepath to save results (offline mode)
    parser.add_argument("--output", type=str, default="",
                        help="Results pickle path (required in offline mode)")

    # Maximum number of steps in simulation
    parser.add_argument("--max_steps", type=int, default=0, help="Terminate sim after max steps (0 = run until done)")

    # Power-aware scheduling parameters
    parser.add_argument("--power_weight", type=int, default=0, help="Power priority weight")
    parser.add_argument("--power_alpha", type=float, default=2, help="Power-opt exponent alpha")
    parser.add_argument("--power_beta", type=float, default=2, help="Power-opt exponent beta")
    parser.add_argument("--power_gamma", type=float, default=2, help="Power-opt exponent gamma")
    parser.add_argument("--power_tbs", type=float, default=5, help="Time to start boosting high power jobs")
    parser.add_argument("--power_tbe", type=float, default=15, help="Time to stop boosting high power jobs")

    # Parallel (server) mode with strict lockstep
    parser.add_argument("--serve", action="store_true", help="Run as a blocking slice server for Digital Twin (strict lockstep)")
    parser.add_argument("--endpoint", type=str, default="ipc:///tmp/fastsim.sock",
                        help="ZeroMQ REQ/REP endpoint (e.g., ipc:///tmp/fastsim.sock or tcp://0.0.0.0:5555)")
    parser.add_argument("--buffer_seconds", type=int, default=900,
                        help="Maximum unacked seconds allowed before FastSim stalls (strict lockstep)")

    args = parser.parse_args(argv)
    # Without a path, the first checkpoint or the final save would fail
    # after the run's work is done; fail before starting instead.
    if not args.serve and not args.output:
        parser.error("--output is required in offline mode")
    return args


if __name__ == '__main__':
    main(parse_arguments())