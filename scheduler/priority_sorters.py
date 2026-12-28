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
        qos_weight, no_partition_priority_tiers, fairtree, total_nodes,
        site_factor=None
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
            total_nodes: Total number of nodes (used to normalize the job size weight).
            site_factor: A site-factor plug-in (see site_factor.py), or None. Its
                         value for a job is added to the priority without a weight.
        """

        self.size_weight = size_weight // total_nodes
        """
        Normalize the Job Size weight by the total number of nodes,
        So the maximum contribution is equal to the size_weight

        NOTE: This should be a floating point number, but it
        makes the arithmetic much more computationally expensive,
        and rounding to an int only affects the fifth significant
        digit of the weight, so this shouldn't change results too much.
        And, calculating the size priority factor has taken 11% of the
        total computation time, so eliminating this extra computation
        is significant.
        """
        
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
        factor for a single job.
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
        - The time elapsed since the job was submitted (how long it has been waiting)
        - The unique job ID
        """
        self.time = time
        if self.no_partition_priority_tiers:
            queue.sort(
                key=lambda job: (
                    # Note: the square brackets in the sum() seem unnecessary, but end up cutting down
                    # the time by 20-30%, and this sum() expression amounts to a large proportion of sim time.
                    sum([priority_calc(job) for priority_calc in self.priority_factors]),
                    self.time - job.submit,
                    job.uniq_id
                )
            )
            return

        queue.sort(
            key=lambda job: (
                self._partition_priority_tier(job),
                sum([priority_calc(job) for priority_calc in self.priority_factors]),
                self.time - job.submit,
                job.uniq_id
            )
        )
        return
    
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
        return min(job.nodes / 256, 1) * self.size_weight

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
