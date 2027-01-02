"""Run FastSim with per-step runtime invariant checks (audit #14, phase 2).

Usage (from the repo root, so config paths resolve):
  python scripts/run_with_invariants.py CONFIG OUT.pkl [--every K]

Monkeypatches Controller._step (and QOS.__init__, to record pristine quotas);
makes no changes to scheduler/ and produces the same results pickle as a
plain run. After every K-th step (default 1) it checks node exclusivity,
node/job state agreement, partition membership, reservation use, ordering
of running_jobs, power_usage bookkeeping and time monotonicity; at the end
it checks that every QOS quota is restored. Reports violation counts and
first-seen examples (job uniq_ids / node ids only, never user or account
names). See dev/202612101234-codebase-audit.md.
"""
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scheduler'))
import controller as ctl  # noqa: E402
from aux_funcs import job_history_to_df  # noqa: E402

CFG, OUT = sys.argv[1], sys.argv[2]
EVERY = int(sys.argv[sys.argv.index('--every') + 1]) if '--every' in sys.argv else 1

viol = Counter()
RESV_SEEN = set()
first = {}
stats = Counter()


def bad(kind, detail):
    viol[kind] += 1
    first.setdefault(kind, (str(detail)[:200]))


orig_step = ctl.Controller._step
state = {'prev_time': None, 'n': 0}


def checked_step(self, *a, **kw):
    t = self.time
    if state['prev_time'] is not None and t < state['prev_time']:
        bad('time went backwards', (state['prev_time'], t))
    state['prev_time'] = t

    orig_step(self, *a, **kw)
    state['n'] += 1
    if state['n'] % EVERY:
        return
    stats['steps_checked'] += 1

    owner = {}
    running = set(id(j) for j in self.running_jobs)
    for job in self.running_jobs:
        if len(job.assigned_nodes) != job.nodes:
            bad('running job: len(assigned_nodes) != nodes', (job.uniq_id, len(job.assigned_nodes), job.nodes))
        if job.start is None or job.start > t:
            bad('running job: start unset or in future', job.uniq_id)
        if job.start is not None and job.start < job.submit:
            bad('running job: start < submit', job.uniq_id)
        for n in job.assigned_nodes:
            if n.nid in owner:
                bad('node held by two running jobs', (n.nid, owner[n.nid], job.uniq_id))
            owner[n.nid] = job.uniq_id
            if n.running_job is not job:
                bad('node.running_job != job holding it', (n.nid, job.uniq_id))
            if n.down:
                bad('running job holds a DOWN node', (n.nid, job.uniq_id))
            if n.free:
                bad('node held by running job is marked free', (n.nid, job.uniq_id))
            if job.partition.name not in n.partition_names:
                kind = 'node outside job partition' + (' (reservation job)' if job.reservation else '')
                bad(kind, (n.nid, job.uniq_id))
    for n in self.partitions.nodes:
        if n.running_job is not None and id(n.running_job) not in running:
            bad('node.running_job is not a running job', (n.nid, n.running_job.uniq_id))
        if n.free and n.down:
            bad('node both free and down', n.nid)
        if n.reservation:
            stats['reserved_node_steps'] += 1
            RESV_SEEN.add(n.reservation)
            if n.free:
                stats['free_and_reserved_node_steps'] += 1
            rj = n.running_job
            if rj is not None and rj.reservation != n.reservation:
                if rj.start == t:
                    bad('job started on a node reserved by another reservation', (n.nid, rj.uniq_id))
                else:
                    stats['job_overlapping_later_reservation_node_steps'] += 1

    ends = [j.end for j in self.running_jobs]
    if any(a < b for a, b in zip(ends, ends[1:])):
        bad('running_jobs not sorted by end desc', t)

    exp_power = sum(j.true_node_power * j.nodes for j in self.running_jobs) / 1e6
    if abs(exp_power - self.power_usage) > 1e-6 * max(1.0, abs(exp_power)):
        bad('power_usage drift', (t, self.power_usage, exp_power))
        stats['max_power_drift'] = max(stats['max_power_drift'], abs(exp_power - self.power_usage))

    exp_running = sum(j.nodes for j in self.running_jobs)
    if exp_running != len(owner):
        bad('sum(job.nodes) != distinct held nodes', (t, exp_running, len(owner)))


ctl.Controller._step = checked_step

QUOTA_ATTRS = ['submit_quota_remaining', 'job_quota_remaining', 'node_quota_remaining',
               'usr_submit_quota_remaining', 'usr_job_quota_remaining', 'usr_node_quota_remaining',
               'assoc_submit_quota_remaining', 'assoc_job_quota_remaining']


def snap(q):
    out = {}
    for a in QUOTA_ATTRS:
        v = getattr(q, a, None)
        if isinstance(v, dict):
            d = v.default_factory() if getattr(v, 'default_factory', None) else None
            out[a] = (dict(v), d)
        else:
            out[a] = v
    return out



import job_queue as jq  # noqa: E402
_orig_qos_init = jq.QOS.__init__
ALL_QOS = []


def _qos_init(self, *a, **kw):
    _orig_qos_init(self, *a, **kw)
    self._audit_pristine = snap(self)
    ALL_QOS.append(self)


jq.QOS.__init__ = _qos_init

from logging_setup import setup_run_logs  # noqa: E402
c = ctl.Controller(CFG, OUT, run_logs=setup_run_logs(OUT))

qs = ALL_QOS
start_quota = {id(q): q._audit_pristine for q in qs}
# jobs already running at init hold quota; record how many to interpret end state
stats['running_at_init'] = len(c.running_jobs)

c.run_sim()
print()

# end-of-run: the run stops at sim_end (#29), so jobs may still be running or
# waiting. Give back what they hold, as ending or cancelling them would (QOS
# counts only; the jobs and the results are untouched); then every tracked
# quota should be back to its initial value.
for job in c.running_jobs:
    job.partition_qos.job_ended(job)
for where, _, job in c.queue.unstarted_jobs():
    if where in ("main queue", "reservation queue", "waiting on a dependency"):
        job.partition_qos.job_cancelled(job)
stats['running_at_end'] = len(c.running_jobs)
stats['unstarted_at_end'] = len(c.queue.unstarted_jobs())
for q in qs:
    s0, s1 = start_quota[id(q)], snap(q)
    for a in QUOTA_ATTRS:
        v0, v1 = s0[a], s1[a]
        if v0 is None:
            continue
        if isinstance(v0, tuple):
            (d0, dflt), (d1, _) = v0, v1
            keys = set(d0) | set(d1)
            diffs = [(k, d0.get(k, dflt), d1.get(k, dflt)) for k in keys if d0.get(k, dflt) != d1.get(k, dflt)]
            if diffs:
                bad(f'QOS {getattr(q, "name", "?")}.{a} not restored at end',
                    f'{len(diffs)} keys differ; deltas {Counter((d[2] or 0) - (d[1] or 0) for d in diffs).most_common(4)}')
        elif v0 != v1:
            bad(f'QOS {getattr(q, "name", "?")}.{a} not restored at end', (v0, v1))

stats['history'] = len(c.job_history)
stats['steps'] = state['n']
job_history_to_df(c.job_history).to_pickle(OUT)

print('=== runtime invariants ===')
print(f'  distinct reservations ever active on a node: {len(RESV_SEEN)}')
for k, v in sorted(stats.items()):
    print(f'  stat {k}: {v}')
if not viol:
    print('  no violations')
for k, v in viol.most_common():
    print(f'  FAIL {k}: {v}   first: {first[k]}')
