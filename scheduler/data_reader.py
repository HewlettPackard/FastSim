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

import re, sys
from fnmatch import fnmatchcase
from collections import defaultdict
import datetime; from datetime import timedelta
from copy import deepcopy

import pandas as pd

import logging

logger = logging.getLogger(__name__)


from aux_funcs import (
    expand_hostlist, timelimit_str_to_timedelta, convert_to_raw, get_sbatch_cli_arg, SUBMIT_LINE_OPTIONS, split_and_mask_events, print_and_log,
    expand_array_job_id,
)
from slurm_conf import read_slurm_conf, options as slurm_conf_options


SUBMIT_OPTION_COLUMNS = ["DependencyArg", "ReservationArg", "BeginArg", "NodelistArg", "ExcludeArg"]


def option_value(value):
    """
    A submit-line option's value: the string, or None when it is missing.

    Missing can arrive as None, NaN or pd.NA depending on the pandas version:
    pandas 3 stores a column of strings and None with its string dtype, which
    turns None into NaN. NaN is truthy, so callers must not test truthiness on
    the raw value (issue #17).
    """
    return value if isinstance(value, str) else None


def _column(df, values):
    """A column for df from a list of per-row values (in df's row order)."""
    return pd.Series(values, index=df.index)


def node_effective_cpus(node_options, node_names=""):
    """
    A slurm.conf NodeName line's CPUs per node, less its specialized cores,
    as slurmctld counts them (SLURM 24.05: _parse_nodename in
    src/common/read_config.c, cpus_efctv in src/common/node_conf.c).
    `node_options` has lowercase keys.

    CPUs= (or Procs=) when given, else Sockets x CoresPerSocket x
    ThreadsPerCore, where Sockets defaults to Boards x SocketsPerBoard, to
    CPUs / (CoresPerSocket x ThreadsPerCore), or to Boards. A CPUs= that is
    none of Sockets, Sockets x CoresPerSocket or the full product is reset to
    the full product, as SLURM does. CoreSpecCount takes away that many
    cores' threads. CpuSpecList is not modelled: it is ignored, with a
    warning.
    """
    def count(*keys, default=None):
        for key in keys:
            if key in node_options:
                return max(int(node_options[key]), 1)  # SLURM resets 0 to 1
        return default

    cpus = count("cpus", "procs")
    boards = count("boards", default=1)
    cores = count("corespersocket", default=1)
    threads = count("threadspercore", default=1)
    sockets_per_board = count("socketsperboard")
    sockets = None if sockets_per_board else count("sockets")
    if sockets is None:
        if sockets_per_board:
            sockets = boards * sockets_per_board
        elif cpus and cpus >= cores * threads and cpus % (cores * threads) == 0:
            sockets = cpus // (cores * threads)
        else:
            sockets = boards
    if cpus is None or cpus not in (sockets, sockets * cores, sockets * cores * threads):
        cpus = sockets * cores * threads

    core_spec = int(node_options.get("corespeccount", 0))
    if core_spec >= sockets * cores:
        core_spec = 1
    if "cpuspeclist" in node_options:
        print_and_log(logger,
            f"Warning: slurm.conf NodeName={node_names} CpuSpecList is not modelled: "
            "its CPUs count towards the cluster's CPUs"
        )
        core_spec = 0  # SLURM ignores CoreSpecCount alongside CpuSpecList
    return cpus - core_spec * threads


def read_supplementary_reservations(path):
    """
    Read a supplementary reservations file (columns job_id, reservation and,
    optionally, array_pos; '|'-separated) into {JobID: reservation}.

    The JobID is built the way sacct prints it: "<job_id>" for a plain job,
    "<job_id>_<array_pos>" for an array task (#19, DR6). If a JobID appears
    more than once, the first row is used.
    """
    df = pd.read_csv(path, delimiter='|', na_filter=False, dtype=str)

    def task_suffix(array_pos):
        array_pos = array_pos.strip()
        if array_pos in ("", "None", "nan"):
            return ""
        return f"_{int(float(array_pos))}"  # e.g. "3.0" -> "_3"

    task = df.array_pos.map(task_suffix) if "array_pos" in df.columns else ""
    job_ids = df.job_id.str.strip() + task
    duplicated = job_ids.duplicated()
    if duplicated.any():
        print_and_log(logger, f"{int(duplicated.sum())} duplicate JobIDs in the supplementary "
                              "reservations file; using the first row of each")
    return dict(zip(job_ids[~duplicated], df.reservation[~duplicated]))


class SlurmDataReader:
    """
    Read data from the csv files in the slurm_dump directory.

    Methods:
    __init__
    get_nodes_partitions
    - get_node_events
    - get_reservations
    - get_node_and_partition_data_from_slurm_conf
    - gather_node_data_from_events_resv_and_conf
    get_qos
    get_cleaned_job_df(self, considered_partitions, def_power_per_node)
    - process_line
    """
    
    def __init__(self, sim_config):
        """
        Initialize the data reader.

        slurm_conf: The slurm configuration filepath (slurm.conf)
        node_events_dump: The node events filepath (sacctmgr_events.csv)
        resv_dum: The reservations filepath (sinfo_resv.csv)
        job_dump: The jobs filepath (sacct_jobs.csv)
        qos_dump: The QOS filepath (sacctmgr_qos.csv)
        """
        self.slurm_conf = sim_config.slurm_conf
        self.node_events_dump = sim_config.node_events_dump
        self.resv_dump_current = sim_config.resv_dump_current
        self.resv_dump_historic = sim_config.resv_dump_historic
        self.job_dump = sim_config.job_dump
        self.qos_dump = sim_config.qos_dump
        self.dump_time = sim_config.dump_time
        self.impromptu_reservation_names = sim_config.impromptu_reservation_names

    def get_nodes_partitions(self, considered_partitions, max_sim_t, sim_start, sim_end):
        """
        Gets node, partition, and reservation data from Slurm dump files.
        """
        df_events = self.get_node_events(max_sim_t, sim_start)
        
        df_resv, valid_resv, resv_end_times = self.get_reservations(sim_start, sim_end)
        
        partition_data, nid_partitions, nid_weight = self.get_node_and_partition_data_from_slurm_conf(considered_partitions)
        
        nid_data = self.gather_node_data_from_events_resv_and_conf(nid_partitions, nid_weight, df_events, df_resv)

        return nid_data, partition_data, valid_resv, resv_end_times

    def get_dump_time(self):
        """
        Return when the dumps were taken, from the dump_time file the dump
        scripts write (one local time, YYYY-MM-DDTHH:MM:SS), or None if the
        config gives no dump_time.
        """
        if not self.dump_time:
            return None
        with open(self.dump_time) as f:
            text = f.read().strip()
        try:
            return pd.Timestamp(datetime.datetime.strptime(text, "%Y-%m-%dT%H:%M:%S"))
        except ValueError:
            raise ValueError(
                f"dump_time file {self.dump_time} should hold one time as "
                f"YYYY-MM-DDTHH:MM:SS, not {text!r}"
            ) from None

    def get_node_events(self, max_sim_t, sim_start):
        """
        Preprocess data from node events file into a Pandas DataFrame.

        If no node events dump was provided, returns an empty DataFrame
        (no down/drain events are simulated).
        """
        if not self.node_events_dump:
            print_and_log(logger, "No node events dump provided; simulating without node down/drain events.")
            return pd.DataFrame(
                columns=["NodeName", "TimeStart", "TimeEnd", "State", "Reason", "Id"]
            )

        # Read the sacctmgr_events.csv file
        df_events = pd.read_csv(
            self.node_events_dump, delimiter='|', lineterminator='\n', header=0,
            usecols=["NodeName", "TimeStart", "TimeEnd", "State", "Reason"]
        )

        df_events = df_events.loc[(df_events.NodeName.notna()) & (df_events.TimeStart != "Unknown")].copy()
        df_events.TimeStart = pd.to_datetime(df_events.TimeStart, format="%Y-%m-%dT%H:%M:%S")
        # sacctmgr prints TimeEnd "Unknown" for an event still open when the
        # dump was taken: the node stayed in that state at least until then.
        # That is the dump_time file's time if one is given; otherwise the
        # trace's latest job end (max_sim_t) stands in for it.
        dump_time = self.get_dump_time()
        open_until = max_sim_t if dump_time is None else dump_time
        still_open = df_events.TimeEnd == "Unknown"
        df_events.TimeEnd = pd.to_datetime(
            df_events.TimeEnd.where(~still_open), format="%Y-%m-%dT%H:%M:%S"
        )
        df_events.loc[still_open, "TimeEnd"] = df_events.loc[still_open, "TimeStart"].clip(lower=open_until)

        # Filter events by TimeEnd, otherwise the simulator will erroneously place nodes in Down state for past events.
        df_events = df_events.loc[df_events.TimeEnd >= pd.Timestamp(sim_start)]

        df_events.State = df_events.State.apply(lambda state: "DRAIN" if "DRAIN" in state else "DOWN")
        df_events["Id"] = df_events.NodeName

        return df_events


    def get_reservations(self, sim_start, sim_end):
        """
        Preprocess data from node reservations file into a Pandas DataFrame.

        The current (sinfo) and historic (sreport) reservation dumps are each
        optional. With neither provided, returns empty structures: no
        reservations are simulated and job reservation requests are ignored
        (Queue._clean_reservations clears reservation args not found here).
        """
        resv_frames = []

        # Read the sacctmgr_resv.csv file
        # NOTE Not considering any reservation flags
        # These are the reservations as currently available from Slurm via sinfo
        if self.resv_dump_current:
            resv_frames.append(pd.read_csv(
                self.resv_dump_current, delimiter='|', lineterminator='\n', header=0,
                usecols=["RESV_NAME", "START_TIME", "END_TIME", "NODELIST"]
            ))

        # These are the historic reservations available from Slurm via sreport
        if self.resv_dump_historic:
            resv_frames.append(pd.read_csv(
                self.resv_dump_historic, delimiter='|', lineterminator='\n', header=0,
                usecols=["Name","Start","End","Nodes"]
            ).rename(columns={"Name": "RESV_NAME","Start": "START_TIME","End": "END_TIME","Nodes": "NODELIST"}))

        if not resv_frames:
            print_and_log(logger, "No reservation dumps provided; simulating without reservations.")
            df_resv = pd.DataFrame(
                columns=["RESV_NAME", "START_TIME", "END_TIME", "NODELIST", "IMPROMPTU"]
            )
            return df_resv, set(), {}

        # Join the current and historic reservation data
        df_resv = pd.concat(resv_frames, ignore_index=True)
        df_resv.dropna(inplace=True)

        # Convert to datetime
        df_resv.START_TIME = pd.to_datetime(df_resv.START_TIME, format="%Y-%m-%dT%H:%M:%S")
        df_resv.END_TIME = pd.to_datetime(df_resv.END_TIME, format="%Y-%m-%dT%H:%M:%S")

        # Convert the nodelist string to a list of node names
        df_resv["NODELIST"] = df_resv["NODELIST"].apply(
            lambda nodelist: expand_hostlist(nodelist)
        )

        # Get a list of all valid reservation names
        valid_resv = set(df_resv.RESV_NAME.unique())
        resv_end_times = df_resv.groupby('RESV_NAME').agg(max_end_time=('END_TIME','max')).to_dict()['max_end_time']

        # Merge temporally adjacent reservations involving the same nodes
        # We handle adjacent reservations when creating the resv schedule for each node, but doing
        # this here as well significantly cuts down the number of reservations we need to handle per node.
        df_resv = self.merge_reservations(df_resv)

        # Declare Impromptu reservations (reservations not made in advance).
        # Each entry of impromptu_reservation_names is a name or a shell-style
        # pattern (e.g. "*repair*"), matched case-sensitively as SLURM
        # reservation names are.
        df_resv["IMPROMPTU"] = df_resv.RESV_NAME.apply(
            lambda name: any(fnmatchcase(name, pattern) for pattern in self.impromptu_reservation_names)
        )

        # Filter reservations to remove those ending before the start date
        df_resv = df_resv[df_resv["END_TIME"].between(sim_start, sim_end)]

        # Explode the dataframe so there is a single row for every node in each reservation
        df_resv = df_resv.explode("NODELIST")

        return df_resv, valid_resv, resv_end_times
    
    def merge_reservations(self, df):
        df = df.sort_values(['RESV_NAME', 'START_TIME'])

        merged_names = []
        merged_starts = []
        merged_ends = []
        merged_nodes = []

        current_name = None
        current_start = None
        current_end = None
        current_nodes = None

        for _, row in df.iterrows():
            if (current_name == row['RESV_NAME'] and
                current_nodes == row['NODELIST'] and
                current_end == row['START_TIME']):
                current_end = row['END_TIME']
            else:
                if current_name is not None:
                    merged_names.append(current_name)
                    merged_starts.append(current_start)
                    merged_ends.append(current_end)
                    merged_nodes.append(current_nodes)

                current_name = row['RESV_NAME']
                current_start = row['START_TIME']
                current_end = row['END_TIME']
                current_nodes = row['NODELIST']

        if current_name is not None:
            merged_names.append(current_name)
            merged_starts.append(current_start)
            merged_ends.append(current_end)
            merged_nodes.append(current_nodes)

        merged_df = pd.DataFrame({
            'RESV_NAME': merged_names,
            'START_TIME': merged_starts,
            'END_TIME': merged_ends,
            'NODELIST': merged_nodes,
        })

        return merged_df

    def _slurm_conf_definitions(self):
        """
        Return the NodeName, NodeSet and PartitionName lines of slurm.conf as
        {"nodename": [(name, options)], "nodeset": [...], "partitionname": [...]},
        in file order, with option keys in lowercase. A `NodeName=DEFAULT` or
        `PartitionName=DEFAULT` line sets defaults for the lines of its kind
        that follow it, as in SLURM.
        """
        definitions = {"nodename": [], "nodeset": [], "partitionname": []}
        line_defaults = {"nodename": {}, "partitionname": {}}
        for pairs in read_slurm_conf(self.slurm_conf):
            kind, name = pairs[0][0].lower(), pairs[0][1]
            if kind not in definitions:
                continue
            line_options = slurm_conf_options(pairs[1:])
            if kind in line_defaults:
                if name.upper() == "DEFAULT":
                    line_defaults[kind].update(line_options)
                    continue
                line_options = {**line_defaults[kind], **line_options}
            definitions[kind].append((name, line_options))
        return definitions

    def get_partition_max_times(self):
        """
        Return {partition name: MaxTime as a timedelta, or None if unlimited}
        for the partitions in slurm.conf. MaxTime defaults to UNLIMITED.
        """
        return {
            name: timelimit_str_to_timedelta(partition_options.get("maxtime", "UNLIMITED"))
            for name, partition_options in self._slurm_conf_definitions()["partitionname"]
        }

    def get_node_cpus(self):
        """
        Return {node ID: effective CPU count} for every node in slurm.conf,
        including nodes in partitions the simulation leaves out: SLURM's job
        size factor counts the whole cluster (#32). See node_effective_cpus.
        """
        node_cpus = {}
        for node_names, node_options in self._slurm_conf_definitions()["nodename"]:
            cpus = node_effective_cpus(node_options, node_names)
            for nid in expand_hostlist(node_names):
                node_cpus[nid] = cpus
        return node_cpus

    def _expand_node_list(self, node_list, nodesets, all_nids):
        """
        Expand a slurm.conf `Nodes=` value to a list of node IDs. It is a
        comma-separated list whose items are hostlists, NodeSet names or ALL.
        """
        nids = []
        for item in re.split(r",(?![^\[]*\])", node_list):  # commas outside brackets
            if not item:
                continue
            if item.upper() == "ALL":
                nids.extend(all_nids)
            elif item in nodesets:
                nids.extend(nodesets[item])
            else:
                nids.extend(expand_hostlist(item))
        return nids

    def get_node_and_partition_data_from_slurm_conf(self, considered_partitions):
        """
        Get node and partition data from the slurm.conf file.
        """
        definitions = self._slurm_conf_definitions()
        partition_data = {}
        nid_features, nodesets, nid_partitions, nid_weight = {}, {}, defaultdict(set), {}

        for node_names, node_options in definitions["nodename"]:
            # Features= (SLURM also accepts Feature=); default: no features
            features = set(filter(None,
                node_options.get("features", node_options.get("feature", "")).split(",")
            ))
            # Weight: higher weight nodes are selected later (default is 1)
            weight = int(node_options.get("weight", 1))
            for nid in expand_hostlist(node_names):
                nid_features[nid] = features
                nid_weight[nid] = weight

        # From Slurm:
        # The nodeset configuration allows you to define a name for a specific set of nodes
        # which can be used to simplify the partition configuration section, especially for
        # heterogenous or condo-style systems. Each nodeset may be defined by an explicit list
        # of nodes, and/or by filtering the nodes by a particular configured feature. If both
        # Feature= and Nodes= are used the nodeset shall be the union of the two subsets.
        # Note that the nodesets are only used to simplify the partition definitions at present,
        # and are not usable outside of the partition configuration.
        for name, nodeset_options in definitions["nodeset"]:
            nodeset_features = set(filter(None, nodeset_options.get("feature", "").split(",")))
            members = [nid for nid, features in nid_features.items() if features & nodeset_features]
            listed = self._expand_node_list(nodeset_options.get("nodes", ""), nodesets, list(nid_features))
            nodesets[name] = members + [nid for nid in listed if nid not in set(members)]

        for name, partition_options in definitions["partitionname"]:
            # Skip this name if it's not in the considered partitions listed in the configuration file
            if name not in considered_partitions:
                continue

            # Get the priority tier for this partition (default is 1)
            # From Slurm:
            # The PriorityTier of the Partition of the job or its Quality Of Service (QOS) can be
            # used to identify which jobs can preempt or be preempted by other jobs. Slurm offers
            # the ability to configure the preemption mechanism used on a per partition or per QOS basis.
            # For example, jobs in a low priority queue may get requeued, while jobs in a medium priority
            # queue may get suspended.
            prio_tier = int(partition_options.get("prioritytier", 1))

            # Get the priority job factor for this partition (default is 1)
            # This is used when calculating a job's priority:
            # Job_priority = site_factor + (PriorityWeightAge) * (age_factor) +
            #     (PriorityWeightAssoc) * (assoc_factor) +
            #     (PriorityWeightFairshare) * (fair-share_factor) +
            #     (PriorityWeightJobSize) * (job_size_factor) +
            #     (PriorityWeightPartition) * (priority_job_factor) +   <------ Used here
            #     (PriorityWeightQOS) * (QOS_factor) +
            #     SUM(TRES_weight_cpu * TRES_factor_cpu,
            #         TRES_weight_<type> * TRES_factor_<type>,
            #         ...)
            #     - nice_factor
            prio_jobfactor = int(partition_options.get("priorityjobfactor", 1))

            # The partition QOS, used for QOS-based limits. None if the
            # partition has none (SLURM's default); the job's own QOS is then
            # used for limits (see Queue).
            qos_name = partition_options.get("qos")

            # Gather this partition priority data
            partition_data[name] = {
                "prio_tier" : prio_tier, "prio_jobfactor" : prio_jobfactor, "qos_name": qos_name
            }

            # Add this partition to each of its nodes' partitions
            for nid in self._expand_node_list(partition_options.get("nodes", ""), nodesets, list(nid_features)):
                nid_partitions[nid].add(name)

        # Normalize the priority job factor by dividing by the maximum value
        max_partition_prio = max(data["prio_jobfactor"] for data in partition_data.values())
        if max_partition_prio:
            for data in partition_data.values():
                data["prio_jobfactor"] /= max_partition_prio

        return partition_data, nid_partitions, nid_weight
        

    def gather_node_data_from_events_resv_and_conf(self, nid_partitions, nid_weight, df_events, df_resv):
        """
        Gathers all the data from events, reservations, and slurm.conf for every node.
        Returns:
        nid_data (dict): Keys = Node IDs
                         Values:
                             'weight': Node Weight from slurm.conf (higher weight nodes get selected more often, default is 1)
                             'down_schedule': a list of events when the node is in DOWN/DRAIN state
                             'resv_schedule': a list of reservations for the node
                             'nid_partitions': a list of partitions to which the node is available
        """
        nid_data = {}

        # nid_partitions is a defaultdict where the keys are Node IDs (e.g. 'n0001') 
        # and the values are sets of partition names (e.g. {'standard', 'short', 'long'}). 
        # It is built in get_node_and_partition_data_from_slurm_conf (see above)
        # It should contain all Node IDs for all considered partitions (see sim configuration file)
        # and all nodesets (if there are any defined in the slurm.conf file)
        print_and_log(logger, 'Getting Node reservation and down events schedules.')
        # Each node's events and reservations, in the order of the DataFrames:
        # one pass over each, rather than a filter per node (DR10, #24).
        # df_events is a Pandas DataFrame of node events, with each event signaling a time period
        # where a node is either in the DOWN or DRAIN state
        events_by_node = defaultdict(list)
        for nid, *event in zip(
            df_events.Id, df_events.TimeStart, df_events.TimeEnd, df_events.State, df_events.Reason
        ):
            events_by_node[nid].append(event)
        resv_by_node = defaultdict(list)
        for nid, *resv in zip(
            df_resv.NODELIST, df_resv.START_TIME, df_resv.END_TIME, df_resv.RESV_NAME, df_resv.IMPROMPTU
        ):
            resv_by_node[nid].append(tuple(resv))

        for nid in nid_partitions:
            # down_schedule is a list of node events for this node:
            # [TimeStart, TimeEnd, State, Reason]. The node is back at the
            # event's real TimeEnd, as in SLURM, where the end is when the
            # node was resumed (R10, #28); an event that began before
            # sim_start still fires at the first step.
            down_schedule = list(events_by_node.get(nid, ()))

            # Merge any adjacent down events
            down_schedule = self.merge_adjacent_down_events(down_schedule)
            
            # Sort by TimeStart in descending order, so the earliest event is last.
            # This enables popping events from the end of the list.
            down_schedule.sort(key=lambda schedule: schedule[0], reverse=True)
            
            # (START_TIME, END_TIME, RESV_NAME, IMPROMPTU)
            full_resv_schedule = list(resv_by_node.get(nid, ()))

            # Merge adjacent reservations
            full_resv_schedule = self.merge_adjacent_reservations(full_resv_schedule)

            # This function handles overlapping events and sorts the reservation schedule
            # by start time in descending order
            full_resv_schedule = split_and_mask_events(full_resv_schedule)

            resv_schedule = [resv[:3] for resv in full_resv_schedule if not resv[3]]
            # Impromptu reservations are not planned, but are put in place by System Admins as a reaction
            # to a circumstance. So, the system shouldn't be drained in advance for these reservations.
            impromptu_resv_schedule = [resv[:3] for resv in full_resv_schedule if resv[3]]

            # Gather data for this node
            nid_data[nid] = {
                "weight" : nid_weight[nid], 
                "down_schedule" : down_schedule,
                "resv_schedule" : resv_schedule, 
                "impromptu_resv_schedule" : impromptu_resv_schedule, 
                "partitions" : nid_partitions[nid]
            }

        return nid_data

    def merge_adjacent_down_events(self, down_schedule):
        """
        If two down events are adjacent, we merge them to prevent issues with down events
        ending and starting at the same time step.
        """
        # sort down_schedule by TimeStart (Note: We should just sort the entire dataframe by 
        #                                        TimeStart in get_node_events)
        down_schedule.sort(key=lambda schedule: schedule[0])
        if len(down_schedule) <= 1:
            return down_schedule
        
        merged = []
        current_start, current_end, current_state, current_reason = down_schedule[0]

        for start, end, state, reason in down_schedule[1:]:
            if start == current_end and state == current_state:
                current_end = end
            else:
                merged.append([current_start, current_end, current_state, current_reason])
                current_start, current_end, current_state, current_reason = start, end, state, reason

        merged.append([current_start, current_end, current_state, current_reason])

        return merged
        
        
    def merge_adjacent_reservations(self, resv_schedule):
        """
        If two reservations are adjacent, we merge them to prevent issues with reservations
        ending and starting at the same time step.
        """
        resv_schedule.sort(key=lambda schedule: (schedule[0],schedule[1],schedule[2]))
        if len(resv_schedule) <= 1:
            return resv_schedule

        merged = []
        current_start, current_end, current_name, current_impromptu = resv_schedule[0]

        for start, end, name, impromptu in resv_schedule[1:]:
            if start == current_end and name == current_name and impromptu == current_impromptu:
                current_end = end
            else:
                merged.append((current_start, current_end, current_name, current_impromptu))
                current_start, current_end, current_name, current_impromptu = start, end, name, impromptu

        merged.append((current_start, current_end, current_name, current_impromptu))

        return merged
            

    def synthesize_assocs(self, df_jobs):
        """
        Build association data from the job trace when no assocs dump is available.

        Users generally cannot see real allocation awards, so every project
        (account) and user is given an identical share (Shares=1). The result is
        a flat tree: root -> one account per unique Account -> one user per
        unique (User, Account) pair. Partition is left unset so each user
        association applies to all partitions (matching how FairTree expands
        partitionless associations). No MaxJobs/MaxSubmit columns are produced,
        so no association limits are imposed.

        Returns a DataFrame with the same columns FairTree reads from
        sacctmgr_assocs.csv: User|Account|ParentName|Partition|Shares.
        """
        user_accounts = (
            df_jobs[["User", "Account"]].dropna().drop_duplicates()
            .sort_values(["Account", "User"])
        )
        accounts = user_accounts.Account.unique()

        print_and_log(logger,
            "No assocs dump provided; synthesizing a flat fairshare tree with identical shares: "
            f"{len(accounts)} accounts, {len(user_accounts)} user associations."
        )

        account_rows = pd.DataFrame({
            "User": None, "Account": accounts, "ParentName": "root",
            "Partition": None, "Shares": 1,
        })
        user_rows = pd.DataFrame({
            "User": user_accounts.User.values, "Account": user_accounts.Account.values,
            "ParentName": None, "Partition": None, "Shares": 1,
        })

        return pd.concat([account_rows, user_rows], ignore_index=True)

    def get_qos(self, referenced_qos_names=None):
        """
        Preprocess QOS data into a dictionary.

        If no QOS dump was provided, synthesize a QOS entry for every name in
        referenced_qos_names (the QOS names referenced by the job trace and by
        partitions in slurm.conf) with equal priority and no limits — QOS then
        has no effect on priority ordering and imposes no holds.
        """
        if not self.qos_dump:
            print_and_log(logger,
                "No QOS dump provided; synthesizing QOS with equal priority and no limits for: "
                f"{sorted(referenced_qos_names)}"
            )
            return {
                name : {
                    "name" : name, "prio" : 1,
                    "GrpTRES" : None, "GrpJobs" : None, "GrpSubmit" : None,
                    "MaxTRESPU" : None, "MaxJobsPU" : None, "MaxJobs" : None,
                    "MaxSubmitPU" : None, "MaxSubmit" : None,
                }
                for name in sorted(referenced_qos_names)
            }

        # Read the data from sacctmgr_qos.csv
        df_qos = pd.read_csv(
            self.qos_dump,  delimiter='|', lineterminator='\n', header=0, encoding="ISO-8859-1"
        )

        qos_data = {}

        # For each row in the file
        for _, row in df_qos.iterrows():
            # Get the QOS data
            qos_data[row.Name] = {
                # name: # QOS name (e.g. 'high', 'normal', 'standby')
                "name" : row.Name, 
                
                # prio: Priority used in job priority calculation
                "prio" : int(row.Priority),
                
                # GrpTRES: The total count of TRES able to be used at any given time from jobs running from a QOS.
                "GrpTRES" : ( 
                    None
                    if pd.isna(row.GrpTRES) or "node=" not in row.GrpTRES
                    else int(row.GrpTRES.split("node=")[1].split(",")[0])
                ),
                
                # GrpJobs: The total number of jobs able to run at any given time from a QOS.
                "GrpJobs" : None if pd.isna(row.GrpJobs) else int(row.GrpJobs),
                
                # GrpSubmit: The total number of jobs able to be submitted to the system at any given time from a QOS.
                "GrpSubmit" : None if pd.isna(row.GrpSubmit) else int(row.GrpSubmit),

                # MaxTRESPU: The maximum number of TRES a user can allocate at a given time.
                "MaxTRESPU" : (
                    None
                    if pd.isna(row.MaxTRESPU) or "node=" not in row.MaxTRESPU
                    else int(row.MaxTRESPU.split("node=")[1].split(",")[0])
                ),
                
                # MaxJobsPU: The maximum number of jobs a user can have running at a given time. 
                "MaxJobsPU" : None if pd.isna(row.MaxJobsPU) else int(row.MaxJobsPU),

                # MaxJobs: The total number of jobs able to run at any given time for the given association.
                "MaxJobs" : None if pd.isna(row.MaxJobs) else int(row.MaxJobs),

                # MaxSubmitPU: The maximum number of jobs a user can have running and pending at a given time. 
                "MaxSubmitPU" : None if pd.isna(row.MaxSubmitPU) else int(row.MaxSubmitPU),

                # The maximum number of jobs able to be submitted to the system at any given time from the given association.
                "MaxSubmit" : None if pd.isna(row.MaxSubmit) else int(row.MaxSubmit)
            }

        # Normalize the QOS priority values by dividing by the maximum value
        max_qos_prio = max(data["prio"] for data in qos_data.values())
        if max_qos_prio != 0:
            for data in qos_data.values():
                data["prio"] /= max_qos_prio

        return qos_data


    def get_cleaned_job_df(self, considered_partitions, def_power_per_node, 
                           sim_start, sim_end, initialize=False,
                           supplementary_resv=None
                           ):
        df_jobs = pd.read_csv(self.job_dump, sep='|', encoding='ISO-8859-1')

        # A trace pulled from a job-history database often lacks columns that a
        # full sacct dump has. Validate the columns the simulator cannot run
        # without, and default the rest.
        required_columns = [
            "JobID", "Submit", "Start", "End", "State", "Partition",
            "User", "Account", "ReqNodes", "AllocNodes", "Timelimit",
        ]
        missing_columns = [ col for col in required_columns if col not in df_jobs.columns ]
        if missing_columns:
            raise ValueError(
                f"Job trace {self.job_dump} is missing required columns {missing_columns}. "
                f"Required columns: {required_columns}"
            )

        # Optional columns (SubmitLine is handled separately below):
        # QOS falls back to 'normal', ConsumedEnergyRaw to missing (which
        # triggers the zero-power fallback), JobName/Reason to None.
        if "QOS" not in df_jobs.columns:
            df_jobs["QOS"] = "normal"
        df_jobs["QOS"] = df_jobs["QOS"].fillna("normal")
        if "ConsumedEnergyRaw" not in df_jobs.columns:
            df_jobs["ConsumedEnergyRaw"] = float("nan")
        if "JobName" not in df_jobs.columns:
            df_jobs["JobName"] = None
        if "Reason" not in df_jobs.columns:
            df_jobs["Reason"] = None

        # Clean jobs data
        df_jobs = df_jobs.loc[
            (df_jobs.Start != "None") & (df_jobs.Start.notna()) & (df_jobs.End != "None") & (df_jobs.End != "Unknown") &
            (df_jobs.End.notna()) & (df_jobs.Partition.isin(considered_partitions)) &
            (df_jobs.Timelimit.notna()) & (df_jobs.ReqNodes != "0") & (df_jobs.ReqNodes != 0) &
            (
                ((df_jobs.AllocNodes != "0") & (df_jobs.AllocNodes != 0)) |
                ((df_jobs.State.str.contains("CANCELLED")) & (df_jobs.Start == df_jobs.End))
            )
        ]

        # Format jobs data
        df_jobs.Submit = pd.to_datetime(df_jobs.Submit, format="%Y-%m-%dT%H:%M:%S")
        df_jobs.Start = pd.to_datetime(df_jobs.Start, format="%Y-%m-%dT%H:%M:%S")
        df_jobs.End = pd.to_datetime(df_jobs.End, format="%Y-%m-%dT%H:%M:%S")
        # Bracket assignment: Elapsed may not pre-exist as a column (attribute
        # assignment cannot create it, only overwrite)
        df_jobs["Elapsed"] = df_jobs.End - df_jobs.Start
        df_jobs.Timelimit = df_jobs.Timelimit.apply(timelimit_str_to_timedelta)
        unlimited = df_jobs.Timelimit.isna()
        if unlimited.any():
            # As SLURM's backfill plans it (backfill.c): a job with no time
            # limit runs to its partition's MaxTime, or a year if the
            # partition is unlimited too.
            year = timedelta(days=365)
            max_times = self.get_partition_max_times()
            df_jobs.loc[unlimited, "Timelimit"] = df_jobs.loc[unlimited, "Partition"].map(
                lambda partition: max_times.get(partition) or year
            )
            print_and_log(logger, f"{unlimited.sum()} jobs with an unlimited time limit given their partition's MaxTime")
        
        if initialize:
            # Filtering jobs to include only jobs starting after sim start date
            # Jobs that are running must have already started but not yet ended
            init_running_jobs = df_jobs[(df_jobs.Start <= sim_start) & (df_jobs.End > sim_start)].copy()
            print_and_log(logger, f"{len(init_running_jobs)} jobs running at {sim_start}")
            # Jobs that are queued must have already been submitted but not yet started
            init_queue_jobs = df_jobs[(df_jobs.Submit <= sim_start) & (df_jobs.Start > sim_start)].copy()
            print_and_log(logger, f"{len(init_queue_jobs)} jobs queued at {sim_start}")
            # The remaining jobs are those that have not yet been submitted or started
            # NOTE: Jobs shouldn't be started if they haven't yet been submitted, so the second condition
            # should be redundant.
            remaining_jobs = df_jobs[(df_jobs.Submit > sim_start) & (df_jobs.Start > sim_start)].copy()
            print_and_log(logger, f"{len(remaining_jobs)} jobs not running or queued at {sim_start}")

            # Altering jobs to simulate the initial cluster state. The idea here is
            # to artificially "submit" the running jobs before our sim start and 
            # submit the queued jobs a bit later. This should cause the simulator to
            # fill up the cluster with running jobs, then add the queued jobs to the 
            # queue at a later step.
            # We need to keep track of the original submission time of queued jobs,
            # because this is factored into priority sorting.
            init_running_jobs['SubmitPriority'] = init_running_jobs['Submit']
            init_queue_jobs['SubmitPriority'] = init_queue_jobs['Submit']
            remaining_jobs['SubmitPriority'] = None

            init_running_jobs['Submit'] = pd.to_datetime(sim_start) - timedelta(seconds=1)
            init_queue_jobs['Submit'] = pd.to_datetime(sim_start) + timedelta(seconds=5)

            # We want the initial running jobs to end at the same time they would have ended, so
            # we need to adjust the runtime (elapsed) of the job.
            elapsed_original = init_running_jobs['Elapsed'].copy()
            ran_before = pd.to_datetime(sim_start) - init_running_jobs['Start']
            init_running_jobs['Elapsed'] = init_running_jobs['Elapsed'] - ran_before
            # Their time limit runs from their real start too (R9, #28): SLURM
            # sets a running job's end_time to start_time + time_limit
            # (job_end_time_reset). A limit that ran out before sim_start is
            # left negative: the job's end_time is in the past, as in SLURM,
            # and backfill plans its nodes as an overdue job's.
            init_running_jobs['Timelimit'] = init_running_jobs['Timelimit'] - ran_before
            # Change energy usage based on decreased runtime
            init_running_jobs['ConsumedEnergyRaw'] = init_running_jobs['ConsumedEnergyRaw'] * (init_running_jobs['Elapsed'] / elapsed_original)

            df_jobs = pd.concat([init_running_jobs, init_queue_jobs, remaining_jobs], ignore_index=True)
            df_jobs = df_jobs[df_jobs.Start <= sim_end].copy()
        else:
            df_jobs = df_jobs[df_jobs.Start.between(sim_start, sim_end, inclusive='right')].copy()
            df_jobs['SubmitPriority'] = None # See note on SubmitPriority above


        # Convert strings with a metric prefix character (K, M, G, T) to an integer value.
        convert_to_raw(df_jobs, "AllocNodes")
        convert_to_raw(df_jobs, "ReqNodes")

        # Use Allocated Nodes for "Nodes" unless Allocated Nodes is 0 
        # (The per-row computations below go over the columns with zip rather
        # than DataFrame.apply, which builds a Series for every row: #24.)
        df_jobs["Nodes"] = _column(df_jobs, [
            req if alloc == 0 else alloc
            for req, alloc in zip(df_jobs.ReqNodes, df_jobs.AllocNodes)
        ])


        print_and_log(logger, 'Getting job power/energy data.')
        # Check for energy anomalies:
        #    jobs that aren't cancelled, but there is no meaningful value for ConsumedEnergy
        n_energy_anomalies = len(
            df_jobs.loc[
                (~df_jobs.State.str.contains("CANCELLED")) &
                (
                    (df_jobs.ConsumedEnergyRaw.isna()) | (df_jobs.ConsumedEnergyRaw == 0.0) |
                    (df_jobs.ConsumedEnergyRaw == "")
                )
            ]
        )
        # If these anomalous jobs are less than 25% of all jobs...
        if n_energy_anomalies / len(df_jobs) < 0.25:
            # Set ConsumedEnergyRaw of anomalous jobs to to default power per node
            df_jobs.ConsumedEnergyRaw = _column(df_jobs, [
                (
                    float(energy)
                    if energy == energy and energy != 0.0 and energy != ""
                    else float(def_power_per_node * alloc * elapsed.total_seconds())
                )
                for energy, alloc, elapsed in zip(
                    df_jobs.ConsumedEnergyRaw, df_jobs.AllocNodes, df_jobs.Elapsed
                )
            ])

            # Calculate the Power consumed by the job (Power = Total Energy Used / Elapsed Time)
            df_jobs["Power"] = _column(df_jobs, [
                float(energy) / elapsed.total_seconds() if elapsed.total_seconds() != 0 else 0.0
                for energy, elapsed in zip(df_jobs.ConsumedEnergyRaw, df_jobs.Elapsed)
            ])

            # Count jobs where the Power is at least 10 MW as anomalies (because that's probably an erroneous number)
            n_energy_anomalies += len(df_jobs.loc[(df_jobs.Power >= 10000000)])
            for i, _ in df_jobs.loc[(df_jobs.Power >= 10000000)].iterrows():
                # Set the Power for these jobs to the mean power per node times the number of nodes allocated
                df_jobs.at[i, "Power"] = def_power_per_node * df_jobs.at[i, "AllocNodes"]
            if def_power_per_node:
                print_and_log(logger, 
                    f"Set {n_energy_anomalies} jobs with bad or missing ConsumedEnergyRaw to mean power per node {def_power_per_node}W"
                )

            # Get the power per node for all jobs
            df_jobs["TruePowerPerNode"] = _column(df_jobs, [
                float(power) / float(alloc) if alloc != 0 else 0.0
                for power, alloc in zip(df_jobs.Power, df_jobs.AllocNodes)
            ])

        else: # If energy anomalies represent more than 25% of all jobs...
            print_and_log(logger, 
                "More than 25% of jobs do not have a valid ConsumedEnergy, setting all ConsumedEnergies to zero."
            )
            df_jobs = df_jobs.assign(ConsumedEnergyRaw=0.0)

            df_jobs["TruePowerPerNode"] = df_jobs.apply(lambda row: 0.0, axis=1)

        print_and_log(logger, 'Getting job SubmitLine arguments.')
        # If the SubmitLine column is provided, get the values for various arguments
        # TODO: All of this should be handled by changing the slurm_dump.sh script to get these
        # directly from sacct.
        if "SubmitLine" in df_jobs:
            for column, (long, short) in SUBMIT_LINE_OPTIONS.items():
                df_jobs[column] = df_jobs.SubmitLine.apply(
                    lambda line, long=long, short=short: get_sbatch_cli_arg(line, long=long, short=short)
                )
        else:
            for column in SUBMIT_LINE_OPTIONS:
                df_jobs[column] = df_jobs.apply(lambda row: None, axis=1)

        # Get supplementary reservation data. This file needs to come from a separate database, and this may not be generally available.
        # If supplementary_resv is provided, read it in and merge it with the df_jobs dataframe. 
        # The csv file must contain the columns: job_id, reservation
        # This is the workaround necessary because not all reservations are found in the submit line. Some are found in the bash scripts
        # called in the submit line, so the get_sbatch_cli_arg function won't work (because that only looks at the SubmitLine string, not
        # at the bash script).
        # TODO:  This should be done for all of the above {}Arg columns.
        if supplementary_resv:
            print_and_log(logger, 'Getting reservations from supplemental dataset.')

            # Look each job up by its JobID as text: read_csv gives a mix of
            # int and str JobIDs, which a merge on the raw column can't match
            # (#19, DR6). Rows not found get NaN, as the left merge gave.
            supplementary = read_supplementary_reservations(supplementary_resv)
            df_jobs["reservation"] = df_jobs.JobID.map(lambda job_id: supplementary.get(str(job_id)))

            # Fill in any missing reservations
            # Known issue (R6b, #49): under pandas 3 a missing
            # ReservationArg is NaN, which is truthy, so the supplementary
            # reservation is never used. Fixing it changes the schedule, so
            # it lands separately as a tier-2 change.
            df_jobs["ReservationArg"] = _column(df_jobs, [
                arg if arg else supplementary_name if supplementary_name else None
                for arg, supplementary_name in zip(df_jobs.ReservationArg, df_jobs.reservation)
            ])
            df_jobs.drop(columns='reservation', inplace=True)

        # Store the option columns as Python objects: the option's string, or
        # None when it is absent. Without dtype=object, pandas 3 infers its
        # string dtype and stores None as NaN, which is truthy, so Job would
        # read every missing --reservation as a reservation name (issue #17).
        for col in SUBMIT_OPTION_COLUMNS:
            df_jobs[col] = pd.Series(
                [option_value(v) for v in df_jobs[col]], index=df_jobs.index, dtype=object
            )
        
        # If no nodes were allocated, the job was cancelled before it started
        # Set this column equal to the length of time between submission and cancellation
        df_jobs["Cancelled"] = _column(df_jobs, [
            None if alloc != 0 else end - submit
            for alloc, end, submit in zip(df_jobs.AllocNodes, df_jobs.End, df_jobs.Submit)
        ])

        # Convert JobIDs to strings
        df_jobs.JobID = df_jobs.JobID.apply(lambda row: str(row))
        is_het = df_jobs.JobID.str.contains("+", regex=False)
        print_and_log(logger, "{} heterogeneous JobIDs converted to regular JobIDs".format(
            is_het.sum()
        ))
        # Handle heterogeneous JobIDs (DR7). sacct shows a component as
        # het_job_id+het_job_offset (src/common/slurmdb_defs.c), but each
        # component has its own job ID. slurmctld creates the components one
        # after another under one lock (_slurm_rpc_submit_batch_het_job,
        # src/slurmctld/proc_req.c), so their IDs are consecutive and the sum is
        # the component's job ID, unless an ID was skipped (in use, or a
        # MaxJobId wrap). The warning below catches that.
        df_jobs.JobID = df_jobs.JobID.apply(
            lambda row: str(int(row.split("+")[0]) + int(row.split("+")[1])) if "+" in row else row
        )
        collisions = set(df_jobs.JobID[is_het]) & set(df_jobs.JobID[~is_het])
        if collisions:
            print_and_log(logger,
                f"WARNING: {len(collisions)} heterogeneous job components share a Job ID "
                "with another job"
            )

        # Create a list of jobs in the place of job arrays
        df_jobs.JobID = df_jobs.JobID.apply(expand_array_job_id)

        # Create a new row for each job in the array
        num_jobs_with_arrs = len(df_jobs)
        df_jobs = df_jobs.explode("JobID")
        print_and_log(logger, f"{len(df_jobs) - num_jobs_with_arrs} cancelled job arrays converted to individual job entries")

        # Delete duplicated jobs
        df_jobs_orig_len = len(df_jobs)
        df_jobs = df_jobs[~df_jobs.duplicated(subset=["JobID", "Submit"], keep="first")]
        print_and_log(logger, 
            "{} duplicate (JobID,Submit) present, deleting".format(df_jobs_orig_len - len(df_jobs))
        )

        print_and_log(logger, "{} Jobs in workload trace".format(len(df_jobs)))
        print_and_log(logger, 
            "{} Jobs in workload trace cancelled before running".format(
                len(df_jobs.loc[(df_jobs.AllocNodes == 0)])
            )
        )

        # What this is doing is setting the job submission time to 6 hours before the job start time
        # if the Reason column is one of the reasons not tracked by the simulator. Commenting out -KM
        # bad_reasons = [
        #     "AssocMaxCpuMinutesPerJobLimit", "ReqNodeNotAvail", "BeginTime", "JobHeldUser",
        #     "DependencyNeverSatisfied", "JobArrayTaskLimit"
        # ]
        # df_jobs.loc[(df_jobs.Reason.isin(bad_reasons)), "QOS"] = "normal"
        # max_submit = df_jobs.Submit.max()
        # df_jobs.Submit = df_jobs.apply(
        #     lambda row: (
        #         row.Start - timedelta(hours=6) if row.Reason in bad_reasons else row.Submit
        #     ),
        #     axis=1
        # )
        # df_jobs = df_jobs.loc[(df_jobs.Submit <= max_submit)]

        print_and_log(logger, 'Finished initializing jobs data.')

        return df_jobs
