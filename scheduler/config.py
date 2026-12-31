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

from datetime import timedelta
from collections import defaultdict, namedtuple
import math

import yaml

from aux_funcs import slurm_time_to_seconds
from slurm_conf import read_slurm_conf

# Built-in defaults for SLURM parameters are SLURM's own defaults (slurm.conf(5),
# SLURM 24.05); slurm.conf and then the YAML config override them.
# NOTE: approx_excess_assocs has no effect. It was meant to remove that many
# associations without jobs from the fairshare tree, since the fairshare factor
# scales with the number of user associations; that code is commented out. It is
# kept for #43, which decides which associations the tree holds (slurm_dump.sh
# marks deleted associations "Deleted" in Flags; nothing reads it yet).
defaults = {
    "defer" : False, # Setting this option will avoid attempting to schedule each job individually 
                     # at job submit time, but defer it until a later time when scheduling multiple jobs 
                     # simultaneously may be possible. SLURM default: off.
    "default_queue_depth" : 100, # The default number of jobs to attempt scheduling (i.e. the queue depth) 
                                 # when a running job completes or other routine actions occur
    "sched_interval" : 60, # How frequently, in seconds, the main scheduling loop will execute and test all pending jobs
    "sched_min_interval" : 2, # How frequently, in microseconds, the main scheduling loop will execute and test any pending jobs.
                                    # SLURM default: 2 microseconds.
                                    # The scheduler runs in a limited fashion every time that any event happens which could enable a job 
                                    # to start (e.g. job submit, job terminate, etc.). If these events happen at a high frequency, the 
                                    # scheduler can run very frequently and consume significant resources if not throttled by this option. 
                                    # This option specifies the minimum time between the end of one scheduling cycle and the beginning of 
                                    # the next scheduling cycle.
    "bf_resolution" : 60, # The number of seconds in the resolution of data maintained about when jobs begin and end.
    "bf_max_job_test" : 500, # The maximum number of jobs to attempt backfill scheduling for (i.e. the queue depth).
    "bf_window" : 1440, # The number of minutes into the future to look when considering jobs to schedule.
    "bf_interval" : 30, # The number of seconds between backfill iterations.
    "bf_max_time" : 30, # The maximum time in seconds the backfill scheduler can spend (including time spent sleeping when locks are released) 
                        # before discontinuing, even if maximum job counts have not been reached.
    "bf_yield_interval" : 2000000, # The backfill scheduler will periodically relinquish locks in order for other pending operations to take place.
                                   # This specifies the times when the locks are relinquished in microseconds.
    "bf_yield_sleep" : 500000, # The backfill scheduler will periodically relinquish locks in order for other pending operations to take place. 
                               # This specifies the length of time for which the locks are relinquished in microseconds.
    "bf_continue" : False, # Setting this option will cause the backfill scheduler to continue processing pending jobs from its original job list 
                           # after releasing locks even if job or node state changes. SLURM default: off.
    
    "PriorityCalcPeriod" : 5, # The period of time in minutes in which the half-life decay will be re-calculated.
    "PriorityMaxAge" : 7, # Specifies the job age which will be given the maximum age factor in computing priority. 
                          # For example, a value of 30 minutes would result in all jobs over 30 minutes old would 
                          # get the same age-based priority.
    "PriorityDecayHalfLife" : 7, # This controls how long prior resource use is considered in determining how over- 
                                 # or under-serviced an association is (user, bank account and cluster) in determining 
                                 # job priority. The default value is 7 days.
    "PriorityWeightAge" : 0, # An integer value that sets the degree to which the queue wait time component contributes to the job's priority.
    "PriorityWeightFairshare" : 0, # An integer value that sets the degree to which the fair-share component contributes to the job's priority.
    "PriorityWeightJobSize" : 0, # An integer value that sets the degree to which the job size component contributes to the job's priority.
    "PriorityWeightPartition" : 0, # Partition factor used by priority/multifactor plugin in calculating job priority.
    "PriorityWeightQOS" : 0, # An integer value that sets the degree to which the Quality Of Service component contributes to the job's priority.
    "PriorityFavorSmall" : False, # If set (YES), the job size factor favours small jobs instead of large ones. SLURM default: NO.
    "PriorityFlags" : "", # Comma-separated SLURM priority flags. Only SMALL_RELATIVE_TO_TIME (job size factor
                          # divided by the time limit) is modelled; the others are not read (P2, #33).

    "JobRequeue" : 1, # This option controls the default ability for batch jobs to be requeued. Jobs may be requeued explicitly by a system 
                      # administrator, after node failure, or upon preemption by a higher priority job. If JobRequeue is set to a value of 1, 
                      # then batch jobs may be requeued unless explicitly disabled by the user. If JobRequeue is set to a value of 0, then batch 
                      # jobs will not be requeued unless explicitly enabled by the user.
    "KillWait" : 30, # The interval, in seconds, given to a job's processes between the SIGTERM and SIGKILL signals upon reaching its time limit.
    "OverTimeLimit" : 0, # Number of minutes by which a job can exceed its time limit before being canceled.
    "max_switch_wait": 300, # Max number of seconds to wait for nodes on the same rack, before scheduling a job with nodes on different racks
                            # SLURM default: 300 seconds.

    # Simulator-specific parameters (not specific to Slurm)
    "approx_bf_try_per_sec" : 10, # This is simulator specific (limiting backfilling to approximate CPU limitations)
    "approx_excess_assocs" : 0, # This is simulator specific (see above)
    "bd_threshold" : 60, # This is the threshold used when calculating bounded slowdown
    "save_interval_steps" : 50000, # Checkpoint the job history to the output pickle every N simulation steps
    "impromptu_reservation_names" : [], # Reservation names or shell-style patterns (e.g. "*repair*") treated as
                                        # reactive holds (no advance draining)
    "initialize" : True, # Build an initial running/queued state at sim_start
    "max_switch_nodes" : 256, # Jobs larger than this skip the same-rack (switch) wait
    "Pdefault" : 600, # Default power per node in watts (used when energy data is absent)

    # Optional input dumps. Only the job trace (job_dump) and slurm.conf are required to run;
    # each of these is used when provided and synthesized or treated as empty when not:
    # - assocs_dump: fairshare tree synthesized from the job trace with identical shares
    # - qos_dump: QOS synthesized with equal priority and no limits
    # - node_events_dump: no down/drain node events
    # - resv_dump_current / resv_dump_historic: no reservations (job reservation args ignored)
    # - dump_time (dump_time.txt from the dump scripts): node events still open when the
    #   dumps were taken end at the trace's latest job end instead
    "assocs_dump" : None,
    "qos_dump" : None,
    "node_events_dump" : None,
    "resv_dump_current" : None,
    "resv_dump_historic" : None,
    "dump_time" : None,
}


# Options that are no longer read, each with what replaced it. Setting one
# in the YAML is an error, so a config doesn't silently run without the
# behaviour it asks for. A slurm.conf that sets one gets a warning
# (PriorityWeightPower is not a SLURM option).
_POWER_PLUGIN = (
    "the power-aware priority factor is a site-factor plug-in "
    "(PrioritySiteFactorPlugin and PrioritySiteFactorParameters; see the README)"
)  # #20
_HPE_MODES = (
    "the ARCHER2/LUMI sliding-reservation and blade-down modes were removed; "
    "give a site's reservations and node events in the dumps"
)  # #21
_PREDICTIONS = (
    "job predictions are the power plug-in's own input: set them under "
    "PrioritySiteFactorParameters (predicted_power, predicted_runtime); see the README"
)  # #60
removed_options = {
    **dict.fromkeys((
        "PriorityWeightPower", "power_weight", "power_alpha", "power_beta", "power_gamma",
        "power_time_boost_start", "power_time_boost_end", "Pmin", "Pmax", "re_fp", "power_model",
    ), _POWER_PLUGIN),
    "system": "node names are read as standard SLURM hostlists on every system",  # #21
    "hpe_restrictlong_sliding_reservations": _HPE_MODES,
    "nodes_down_in_blades": _HPE_MODES,
    "predicted_power": _PREDICTIONS,
    "predicted_runtime": _PREDICTIONS,
}

# These are Slurm configurable parameters, but not yet implemented.
# max_rpc_cnt               # If the number of active threads in the slurmctld daemon is equal to or larger than this value, defer scheduling of jobs.
# max_sched_time            # How long, in seconds, that the main scheduling loop will execute for before exiting.
# partition_job_depth       # The default number of jobs to attempt scheduling (i.e. the queue depth) 
                            # from each partition/queue in Slurm's main scheduling logic.
# sched_max_job_start       # The maximum number of jobs that the main scheduling logic will start in any single execution.
# batch_sched_delay         # How long, in seconds, the scheduling of batch jobs can be delayed.
# bf_max_job_user_part      # The maximum number of jobs per user per partition to attempt starting with the backfill scheduler for any single partition.

vals_us = ["sched_min_interval", "bf_yield_interval", "bf_yield_sleep"]
vals_s = ["sched_interval", "bf_resolution", "bf_interval", "bf_max_time", "KillWait", "max_switch_wait"]
vals_min = ["bd_threshold", "PriorityCalcPeriod", "bf_window", "OverTimeLimit"]
vals_days = ["PriorityMaxAge", "PriorityDecayHalfLife"]
vals_bool = ["JobRequeue"]
vals_yes_no = ["PriorityFavorSmall"]
# SLURM's boolean words (s_p_get_boolean in src/common/parse_config.c)
_slurm_true, _slurm_false = {"yes", "up", "true", "1"}, {"no", "down", "false", "0"}


def _yes_no(option, value):
    """A YAML bool or a SLURM boolean word (YES/NO, ...) as a bool."""
    if isinstance(value, bool):
        return value
    if str(value).lower() in _slurm_true:
        return True
    if str(value).lower() in _slurm_false:
        return False
    raise ValueError(f"{option}={value} is not a boolean (YES or NO)")

# TODO Include node/partition information dump once setup to read this
# Only the job trace and slurm.conf are required inputs; all other dumps are
# optional (see the "Optional input dumps" section of defaults above).
mandatory_fields = set(
    (
        "job_dump", "slurm_conf",
        "considered_partitions",
        "sim_start", "sim_end"
    )
)

# slurm.conf options written as SLURM time strings ("minutes", "days-hours",
# "hours:minutes:seconds", ...), and the number of seconds in the unit the
# simulator's config uses for them. SLURM reads these with time_str2mins
# (src/common/read_config.c), so a value is rounded up to whole minutes.
slurm_conf_time_units = {
    "PriorityCalcPeriod": 60,         # minutes
    "PriorityMaxAge": 24 * 60 * 60,   # days
    "PriorityDecayHalfLife": 24 * 60 * 60,  # days
}


def _slurm_conf_value(key, value):
    """Convert one slurm.conf value to the units of the simulator's config."""
    if key in slurm_conf_time_units:
        seconds = slurm_time_to_seconds(value)
        if seconds is None:
            raise ValueError(f"slurm.conf {key}={value}: an unlimited value is not supported")
        minutes = math.ceil(seconds / 60)
        return minutes * 60 / slurm_conf_time_units[key]
    try:
        return int(value)
    except ValueError:
        return value


def read_slurm_conf_params(slurm_conf):
    """
    Return the simulator parameters a slurm.conf sets, keyed as in `defaults`.

    Reads top-level options that have a key in `defaults` (matched without
    regard to case, as SLURM does) and every SchedulerParameters entry; an
    entry without a value (e.g. `bf_continue`) is True.
    """
    by_lower = {key.lower(): key for key in defaults}
    removed = {key.lower(): reason for key, reason in removed_options.items()}
    params = {}
    for line in read_slurm_conf(slurm_conf):
        for key, value in line:
            if key.lower() in removed:
                print(f"Warning: slurm.conf {key} is not read: {removed[key.lower()]}")
            if key.lower() == "schedulerparameters":
                for entry in filter(None, value.split(",")):
                    sub_key, has_value, sub_value = entry.partition("=")
                    sub_key = by_lower.get(sub_key.lower(), sub_key)
                    params[sub_key] = _slurm_conf_value(sub_key, sub_value) if has_value else True
            elif key.lower() in by_lower:
                key = by_lower[key.lower()]
                params[key] = _slurm_conf_value(key, value)
    return params


def get_config(config_file):
    print("Reading config from {}".format(config_file))

    # Read the config file chosen from ../configs directory
    with open(config_file) as f:
        config_dict = yaml.load(f, Loader=yaml.FullLoader)

    missing_fields = mandatory_fields - set(config_dict.keys())
    if missing_fields:
        raise ValueError(
            "Missing mandatory fields {} in config file at {}".format(missing_fields, config_file)
        )

    by_reason = defaultdict(list)
    for option in sorted(set(config_dict) & set(removed_options)):
        by_reason[removed_options[option]].append(option)
    if by_reason:
        raise ValueError(
            f"Config file {config_file} sets options that are no longer read: "
            + "; ".join(f"{', '.join(options)} ({reason})" for reason, options in by_reason.items())
        )

    # Precedence: YAML > slurm.conf > built-in defaults. Built from a copy, so
    # loading one config never changes the defaults another one sees.
    options = {**defaults, **read_slurm_conf_params(config_dict["slurm_conf"])}
    for option in set(options.keys()) - set(config_dict.keys()):
        config_dict[option] = options[option]

    # Convert integers to timedelta/boolean objects
    for option in vals_us:
        config_dict[option] = timedelta(microseconds=config_dict[option])
    for option in vals_s:
        config_dict[option] = timedelta(seconds=config_dict[option])
    for option in vals_min:
        config_dict[option] = timedelta(minutes=config_dict[option])
    for option in vals_days:
        config_dict[option] = timedelta(days=config_dict[option])
    for option in vals_bool:
        config_dict[option] = bool(config_dict[option])
    for option in vals_yes_no:
        config_dict[option] = _yes_no(option, config_dict[option])

    # Create a namedtuple from the config dictionary
    config_namedtuple = namedtuple("config", config_dict)
    config = config_namedtuple(**config_dict)

    return config
