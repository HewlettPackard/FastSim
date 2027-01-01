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

from collections import defaultdict
import datetime
import hashlib

from aux_funcs import print_and_log

import logging

logger = logging.getLogger(__name__)


def node_rack(nid):
    """
    Return the rack of the node named nid: its first 5 characters, e.g. r0012
    from node ID r0012n05.

    TODO: This is specific to that naming convention, and needs to be
    generalized via configuration (#37). scripts/delta_report.py counts
    multi-rack placements with it, so both follow the same rule.
    """
    return nid[:5]


class Partitions:
    """
    Keep track of all partitions.
    
    Methods:
    __init__
    remove_free_block
    add_free_block
    get_partition_by_name
    """
    def __init__(self, nid_data, partition_data, node_cpus=None):
        """
        Initialize the Partitions.

        partitions: the set of all Partition objects
        partitions_by_name: a dictionary of all Partition objects indexed by their string name
        nodes: the set of all Node objects
        reservations: a dictionary of all reservations. Initialized as an empty set here.
        free_blocks: a dictionary keeping track of the intervals within which nodes are available 
                     for specified reservations.

        Input:
        nid_data[nid] = { nid is the node name
               "weight" : nid_weight[nid], node weight (used by the scheduler when selecting nodes for jobs)
               "down_schedule" : down_schedule, a list of events when the node is down, with start time, end time, state, and reason
               "resv_schedule" : resv_schedule, a list of reservations for this node
               "partitions" : nid_partitions[nid], the list of partitions the node is available to
           }
        partition_data[name] = { name is the partition name
               "prio_tier" : prio_tier, Jobs submitted to a partition with a higher PriorityTier value will be evaluated by the scheduler before 
                                        pending jobs in a partition with a lower PriorityTier value.
               "prio_jobfactor" : prio_jobfactor, Partition factor used by priority/multifactor plugin in calculating job priority.
               "qos_name": the qos listed with the partition in slurm.conf (None if none). This is used for tracking qos-based resource limits.
               }
        node_cpus: {nid: effective CPUs} (SlurmDataReader.get_node_cpus), which
               sets each partition's cpus_per_node; None leaves it unset.
        """

        # self.partitions = {
        #     Partition(name, data["prio_tier"], data["prio_jobfactor"], data["qos_name"])
        #     for name, data in partition_data.items()
        # }
        self.partitions = [
            Partition(name, data["prio_tier"], data["prio_jobfactor"], data["qos_name"])
            for name, data in sorted(partition_data.items(), key=lambda kv: kv[0])
        ]
        """
        The list of all partitions.
        """
 
        self.partitions_by_name = {p.name : p for p in self.partitions}
        """
        A dictionary to index partition objects by name
        """

        # self.nodes = set()
        self.nodes = []
        """
        The set of all nodes in the cluster
        """

        self.free_node_count = 0
        """
        How many nodes are free (Node.free). Each node keeps it up to date
        when its free flag changes, so the per-step status line and sreport
        log don't walk every node (#24).
        """

        for nid, data in sorted(nid_data.items(), key=lambda kv: kv[0]):
            # Create a Node object from the node data.
            node = Node(
                nid, data["weight"], data["down_schedule"], data["resv_schedule"], 
                data["impromptu_resv_schedule"], owner=self
                )
            for p_name in sorted(data["partitions"]):
                # Add this Node object to the partitions it is available to.
                self.partitions_by_name[p_name].add_node(node)
            # Add this Node object to the set of all nodes.
            self.nodes.append(node)
        # Small weights get priority. Sorted once here rather than on every
        # add_node (PT2, #24): the keys are unique, so the order is the same.
        for partition in self.partitions:
            partition.nodes.sort(key=lambda node: (node.weight, node.nid))
            if node_cpus is not None and partition.nodes:
                partition.cpus_per_node = (
                    sum(node_cpus[node.nid] for node in partition.nodes) / len(partition.nodes)
                )

        print_and_log(logger, "Using partitions:")
        print_and_log(logger, ' Partition Name | Priority Tier | Priority Weight | # of Nodes Available ')
        for partition in self.partitions:
            # Output Partitions & Nodes data to the terminal.
            print_and_log(logger,
                [str(partition.name).rjust(15), 
                str(partition.priority_tier).rjust(13), 
                str(partition.priority_weight).rjust(15), 
                str(len(partition.nodes)).rjust(14) + ' nodes'], 
                sep=" | "
            )
        print_and_log(logger, "With {} unique nodes total".format(len(self.nodes)))

        self.reservations = defaultdict(list)
        """
        The dict of all reservations.
        """

        
        # Nodes whose free interval changed since backfill last read them.
        # Backfill keeps its map in step with them (#34, B10).
        self.changed_nodes = set()

        self.free_blocks = defaultdict(lambda: defaultdict(set))
        for node in self.nodes:
            self.free_blocks[node.reservation][
                (node.interval_times[0], node.interval_times[-1])
            ].add(node)
        """
        Initialize the free blocks with the empty string reservation with all nodes.
        Format: free_blocks = { reservation_name : { interval : nodes, ... }, ... }
        
        Free_blocks keeps tracks of the intervals within which nodes are available for specified reservations.
        
        All nodes are initialized with node.reservation = '' and
        node.interval_times = [datetime min, 
                               datetime max or start of earliest reservation for this node (if this node has a reservation schedule)]
                               
        So this code block creates a single key '' at the first level, and then
        adds nodes to a list indexed by their initial interval_times at the second level.
        """

    def remove_free_block(self, node):
        """
        Remove the node from its current reservation-interval list,
        specified by node.reservation and node.interval_times.
        """
        interval = (node.interval_times[0], node.interval_times[-1])
        self.free_blocks[node.reservation][interval].remove(node) # Remove this node from this reservation during the specified interval
        if not self.free_blocks[node.reservation][interval]: 
            self.free_blocks[node.reservation].pop(interval) # Remove this interval from this reservation if there are no more nodes
        self.changed_nodes.add(node)

    def add_free_block(self, node):
        """
        Add this node to its current reservation-interval list,
        specified by node.reservation and node.interval_times.
        """
        interval = (node.interval_times[0], node.interval_times[-1])
        self.free_blocks[node.reservation][interval].add(node)
        self.changed_nodes.add(node)

    def get_partition_by_name(self, name):
        """
        Get a partition object from its name.
        """
        return self.partitions_by_name[name]


class Partition:
    """
    Handle individual partitions.

    Methods:
    __init__
    __hash__
    __eq__
    add_node
    """
    def __init__(self, name, priority_tier, priority_weight, qos_name):
        self.name = name # Partition name
        self.priority_tier = priority_tier # Jobs submitted to a partition with a higher PriorityTier value will be evaluated by the scheduler before 
                                           # pending jobs in a partition with a lower PriorityTier value.
        self.priority_weight = priority_weight # Partition factor used by priority/multifactor plugin in calculating job priority.
        self.qos_name = qos_name # The QOS listed with the partition in slurm.conf. This is used for tracking qos-based resource limits.

        self.nodes = [] # List of all nodes available to this partition 
        # The mean effective CPUs of this partition's nodes (set by Partitions).
        # The sim allocates whole nodes, so a job's CPU count is nodes x this,
        # as for SLURM's whole-node jobs; exact when the nodes are alike (#32).
        self.cpus_per_node = None
        self._stable_hash = int.from_bytes(
            hashlib.blake2b(self.name.encode(), digest_size=8).digest(), "big"
        )

    def __hash__(self):
        return self._stable_hash

    def __eq__(self, other):
        if isinstance(other, Partition):
            return self.name == other.name
        return False

    def add_node(self, node):
        node.partitions.append(self) # Add this partition to the node's list of partitions it is available to
        node.partition_names.append(self.name) # Add the name of this partition to the node's list of partitions it is available to
        self.nodes.append(node) # Add this node to the list of nodes available to this partition
        # Partitions.__init__ sorts self.nodes by (weight, nid) once all nodes are added


class Node:
    def __init__(self, nid, weight, down_schedule, reservation_schedule, impromptu_reservation_schedule,
                 owner=None):
        self.owner = owner
        """
        The Partitions this node belongs to, whose free_node_count it keeps
        up to date (None for a node on its own)
        """

        self._free = False
        self.nid = nid
        """
        This is the node ID
        """

        self.rack = node_rack(nid)
        """
        The node's rack (see node_rack)
        """

        self._stable_hash = int.from_bytes(
            hashlib.blake2b(self.nid.encode(), digest_size=8).digest(), "big"
        )
        self.weight = weight
        """
        node weight (used by the scheduler when selecting nodes for jobs)
        """

        self.free = True

        self.running_job = None
        """
        Holds the job running on this node
        """

        self.down_schedule = down_schedule
        """
        The list of down/drain events for this node
        """

        self.down = False
        """
        Booklean declaring if this node is down
        """

        self.up_time = None
        """
        Tracks when this down node will be up again. None if not down.
        """

        self.reservation_schedule = reservation_schedule
        """
        The list of reservations for this node
        """

        self.impromptu_reservation_schedule = impromptu_reservation_schedule
        """
        The list of impromptu reservations for this node. Impromptu reservations
        are put into place by administrators in response to an event, so there
        is no drainage of nodes in advance of these reservations.
        """
        self.reservation = ""
        """
        The name of the current reservation for this node
        """

        self.unreserved_time = None
        """
        When this reserved node will no longer be reserved. None if not reserved.
        """

        self.partitions = []
        """
        A list of partitions to which this node is available
        """

        self.partition_names = []
        """
        A list of of the names of the partitions to which this node is available
        This is useful in backfilling because it eliminates the need to check if
        two partitions are equal (instead we compare the string names of partitions)
        """

        # The interval in which this node is free for its current reservation
        # ('' is general use): [0] is when it becomes free (now, or the end limit
        # of the job running on it) and [1] is when that ends (the end of its
        # current reservation, the start of its next one, or datetime.max). A down
        # node has [datetime.max, datetime.max]. The node is filed under this
        # interval in Partitions.free_blocks[self.reservation]. It is a list of
        # two, and some code reads [1] as [-1]: an earlier design let the
        # backfill scheduler add planned entries in between.
        self.interval_times = [
            datetime.datetime.min,
            # If there is a reservation schedule for this node, the end of this initial interval
            # is the start of the earliest reservation (reservation_schedule is sorted in descending
            # order by reservation start time)
            datetime.datetime.max if not reservation_schedule else reservation_schedule[-1][0]
        ]


    @property
    def free(self):
        """
        Whether this node is available (True or False)
        """
        return self._free

    @free.setter
    def free(self, value):
        if value != self._free and self.owner is not None:
            self.owner.free_node_count += 1 if value else -1
        self._free = value

    def __hash__(self):
        return self._stable_hash

    def __eq__(self, other):
        if isinstance(other, Node):
            return self.nid == other.nid
        return False

    def set_reserved(self, reservation_name, end_time):
        """
        Set this node as being reserved by reservation_name until end_time.
        """
        self.reservation = reservation_name # This is the current reservation name
        self.unreserved_time = end_time # This is when the node reservation ends
        if self.down or not self.free:
            return
        self.free = False # Set node as not available unless it is down or already not available

    def set_unreserved(self):
        """
        Set this node as no longer reserved.
        """
        self.reservation = "" 
        self.unreserved_time = None
        if self.down or self.running_job:
            return
        self.free = True # Set this node as free unless it is down or running a job

    def set_down(self, up_time):
        """
        Set this node as down until up_time.
        """
        self.down = True
        self.up_time = up_time
        # If job is already running it is allowed to finish
        if not self.free:
            return
        self.free = False

    def set_up(self):
        """
        Set this node as up (no longer down).
        """
        self.down = False
        self.up_time = None
        if self.reservation:
            return
        self.free = True # Set this node as free unless it is reserved.

    def set_free(self):
        """
        Set this node as available.
        """
        if self.down or self.reservation:
            return
        self.free = True # Set this node as free unless it is down or reserved.

    def set_busy(self):
        """
        Set this node as not available.
        """
        if self.reservation:
            return
        self.free = False # Set this node as not available unless it is reserved.

