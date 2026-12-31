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

import math


def job_size_factor(nodes, cpus, time_limit, node_count, cluster_cpus, favor_small, size_relative):
    """
    SLURM's job size factor, from 0 to 1 (SLURM 24.05,
    src/plugins/priority/multifactor/priority_multifactor.c:2114-2182).

    nodes and cpus are the job's; time_limit is in minutes. node_count and
    cluster_cpus count every node in slurm.conf, including nodes in
    partitions the simulation leaves out. favor_small is PriorityFavorSmall;
    size_relative is PriorityFlags=SMALL_RELATIVE_TO_TIME. Divisions are
    floating point as in SLURM's C (a time limit of 0 gives infinity, so the
    factor clips to 1, or to 0 when favouring small jobs).
    """
    if size_relative:
        # The job's size in CPUs (at least its nodes at the cluster's average
        # CPUs per node), per minute of time limit, as a share of the cluster
        factor = max(nodes * cluster_cpus / node_count, cpus)
        factor = factor / time_limit if time_limit else math.inf
        factor /= cluster_cpus
        if favor_small:
            factor = 1.0 - factor
    elif favor_small:
        factor = (node_count - nodes) / node_count if node_count > nodes else 0
        if cpus:
            factor = (factor + (cluster_cpus - cpus) / cluster_cpus) / 2
    else:  # favour large jobs (SLURM's default)
        factor = nodes / node_count
        if cpus:
            factor = (factor + cpus / cluster_cpus) / 2
    return min(max(factor, 0.0), 1.0)


class MFPrioritySorter:
    """
    Multifactor Priority sorting.

    Methods:
    __init__
    sort
    _partition_priority_tier
    _age_priority
    _size_priority
    _fairshare_priority
    _partition_priority
    _qos_priority
    _site_priority
    set_site_factor
    update_site_factors
    """
    def __init__(
        self, init_time, 
        size_weight, age_weight, fairshare_weight, max_age, partition_weight,
        qos_weight, no_partition_priority_tiers, fairtree, node_count, cluster_cpus,
        site_factor=None, favor_small=False, size_relative=False,
    ):
        """
        Initialize the priority sorter.

        Arguments:
            init_time: The minimum start time of any job in the job trace.
            size_weight: PriorityWeightJobSize - scales the contribution of the job size factor.
            age_weight: PriorityWeightAge - scales the contribution of the age factor.
            fairshare_weight: PriorityWeightFairshare - scales the contribution of the fairshare factor.
            max_age: PriorityMaxAge - Specifies the queue wait time at which the age factor maxes out.
            partition_weight: PriorityWeightPartition - scales the contribution of the partition factor.
            qos_weight: PriorityWeightQOS - scales the contribution of the quality of service factor.
            no_partition_priority_tiers: Boolean; if True then all partitions have the same priority.
            fairtree: the fairtree used in the fairshare algorithm.
            node_count: The number of nodes in slurm.conf (the whole cluster,
                        not only the simulated partitions), for the job size factor.
            cluster_cpus: The effective CPUs of those nodes, for the job size factor.
            site_factor: A site-factor plug-in (see site_factor.py), or None. Its
                         value for a job is added to the priority without a weight.
            favor_small: PriorityFavorSmall - the job size factor favours small jobs.
            size_relative: PriorityFlags=SMALL_RELATIVE_TO_TIME - the job size
                           factor is divided by the job's time limit.
        """

        self.size_weight = size_weight
        self.node_count = node_count
        self.cluster_cpus = cluster_cpus
        self.favor_small = favor_small
        self.size_relative = size_relative

        self.age_weight = age_weight
        """
        The age contribution gets normalized by the max age later.
        """

        self.fairshare_weight = fairshare_weight
        self.max_age = max_age.total_seconds()
        self.partition_weight = partition_weight
        self.qos_weight = qos_weight
        self.time = init_time

        self.fairtree = fairtree

        # True when every considered partition has the same PriorityTier
        self.no_partition_priority_tiers = no_partition_priority_tiers

        self.site_factor = site_factor

        self.priority_factors = []
        """
        Populate the list of priority factors. Each of item of this list
        is a function that is used to calculate the specified priority 
        factor for a single job. They define the priority; sort() computes
        the same terms inline (see _sort_key).
        """
        if size_weight:
            self.priority_factors.append(self._size_priority)
        if age_weight:
            self.priority_factors.append(self._age_priority)
        if fairshare_weight:
            self.priority_factors.append(self._fairshare_priority)
        if partition_weight:
            self.priority_factors.append(self._partition_priority)
        if qos_weight:
            self.priority_factors.append(self._qos_priority)
        if site_factor is not None:
            self.priority_factors.append(self._site_priority)

    def sort(self, queue, time):
        """
        Sort the queue based on the Multifactor Priority of each job.

        Optionally sort first by partition priority tier.

        Otherwise, sort by the following factors (in order):
        - Multifactor Priority
        - The time elapsed since the job was last submitted (its resubmission, if it
          was released from a QOS submit hold: Job.last_submit)
        - The unique job ID
        """
        self.time = time
        queue.sort(key=self._sort_key())

    def _sort_key(self):
        """
        The key sort() uses: (partition PriorityTier, unless every partition
        has the same one; the multifactor priority; time waited; uniq_id).

        The priority is the sum of the terms of self.priority_factors, in the
        same order and with the same values and types, so it is bit for bit
        what those functions give (sum() of floats is compensated in Python
        3.12, so the list and its order matter). The terms are computed
        inline rather than by a call per factor, and the fairshare term is
        computed once per association: it can't change during a sort (P3,
        #24). The partition and QOS terms are cheaper to compute than to look
        up, since Partition and QOS hash in Python.
        """
        time = self.time
        factors = self.priority_factors
        use_size = self._size_priority in factors
        use_age = self._age_priority in factors
        use_fairshare = self._fairshare_priority in factors
        use_partition = self._partition_priority in factors
        use_qos = self._qos_priority in factors
        use_site = self._site_priority in factors
        size_weight, age_weight, max_age = self.size_weight, self.age_weight, self.max_age
        size_factor = self._size_factor
        fairshare_weight, assocs = self.fairshare_weight, self.fairtree.assocs
        partition_weight, qos_weight = self.partition_weight, self.qos_weight
        fairshare_terms = {}
        with_tier = not self.no_partition_priority_tiers

        def key(job):
            terms = []
            if use_size:
                terms.append(size_factor(job) * size_weight)
            if use_age:
                terms.append(
                    min((time - job.launch_time).total_seconds() / max_age, 1) * age_weight
                )
            if use_fairshare:
                assoc = job.assoc
                term = fairshare_terms.get(assoc)
                if term is None:
                    term = fairshare_terms[assoc] = (
                        assocs[assoc].fairshare_factor * fairshare_weight
                    )
                terms.append(term)
            if use_partition:
                terms.append(job.partition.priority_weight * partition_weight)
            if use_qos:
                terms.append(job.qos.priority * qos_weight)
            if use_site:
                terms.append(job.site_factor)
            if with_tier:
                return (job.partition.priority_tier, sum(terms), time - job.last_submit, job.uniq_id)
            return (sum(terms), time - job.last_submit, job.uniq_id)

        return key
    
    def _partition_priority_tier(self, job):
        """
        Returns the priority tier of the job's partition.

        From Slurm Documentation:
        Configure the partition's PriorityTier setting relative to other partitions to control 
        the preemptive behavior when PreemptType=preempt/partition_prio. If two jobs from two 
        different partitions are allocated to the same resources, the job in the partition with 
        the greater PriorityTier value will preempt the job in the partition with the lesser 
        PriorityTier value.
        """
        return job.partition.priority_tier

    def _age_priority(self, job):
        """
        Returns the contribution of the job's age to it's priority.
        """
        return (
            min((self.time - job.launch_time).total_seconds() / self.max_age, 1) * self.age_weight
        )

    def _size_priority(self, job):
        """
        Returns the contribution of the job's size to it's priority.
        """
        return self._size_factor(job) * self.size_weight

    def _size_factor(self, job):
        """
        The job's size factor (job_size_factor). The sim allocates whole
        nodes, so the job's CPUs are its nodes' CPUs: SLURM's count for a
        whole-node job once its first node test has run (#32).
        """
        return job_size_factor(
            job.nodes, job.nodes * job.partition.cpus_per_node,
            math.ceil(job.reqtime.total_seconds() / 60) if self.size_relative else None,
            self.node_count, self.cluster_cpus, self.favor_small, self.size_relative,
        )

    def _fairshare_priority(self, job):
        """
        Returns the contribution of the job's fairshare factore to it's priority.
        """
        return self.fairtree.assocs[job.assoc].fairshare_factor * self.fairshare_weight

    def _partition_priority(self, job):
        """
        Returns the contribution of the job's partition to it's priority.
        """
        return job.partition.priority_weight * self.partition_weight

    def _qos_priority(self, job):
        """
        Returns the contribution of the job's QOS to it's priority.
        """
        return job.qos.priority * self.qos_weight
    

    def _site_priority(self, job):
        """
        Returns the job's site factor: the plug-in's value, added as is.
        """
        return job.site_factor

    def set_site_factor(self, job, time):
        """
        At submit: give the site-factor plug-in, if any, the chance to set
        the job's site factor (SLURM's site_factor_g_set).
        """
        if self.site_factor is not None:
            job.site_factor = self.site_factor.set(job, time)

    def update_site_factors(self, time, pending_jobs, ended_jobs):
        """
        Once per PriorityCalcPeriod: let the site-factor plug-in update the
        site factors of pending jobs (SLURM's site_factor_g_update).
        """
        if self.site_factor is not None:
            self.site_factor.update(time, pending_jobs, ended_jobs)
