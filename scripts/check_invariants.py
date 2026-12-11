"""Post-hoc invariant checks on a FastSim results pickle (audit #14, phase 2).

Usage: python -I scripts/check_invariants.py RESULTS.pkl SLURM_DUMP_DIR

Self-contained: does not import scheduler/. Reports counts per invariant and a
few example uniq_ids (never user/account names).

Caveats (see dev/202612101234-codebase-audit.md):
- assigned_nodes is a job's final node set; node swaps on node-down events
  make whole-interval overlap checks report false double-bookings. Use
  scripts/run_with_invariants.py for exact per-step exclusivity.
- The event and reservation checks use the raw dumps, without the
  simulator's filtering/merging, so they over-report.
"""
import itertools
import re
import sys
from collections import defaultdict

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- hostlists
def _split_top(s):
    """Split on commas that are not inside brackets."""
    out, depth, cur = [], 0, []
    for ch in s:
        if ch == '[':
            depth += 1
        elif ch == ']':
            depth -= 1
        if ch == ',' and depth == 0:
            out.append(''.join(cur)); cur = []
        else:
            cur.append(ch)
    if cur:
        out.append(''.join(cur))
    return [x for x in (p.strip() for p in out) if x]


def _expand_range(body):
    vals = []
    for part in body.split(','):
        if '-' in part:
            a, b = part.split('-')
            w = len(a) if a.startswith('0') else 0
            vals += [str(i).zfill(w) for i in range(int(a), int(b) + 1)]
        else:
            vals.append(part)
    return vals


def expand_hostlist(s):
    """Generic SLURM hostlist expansion (any prefix, any number of [] groups)."""
    hosts = []
    for item in _split_top(s):
        pieces = re.split(r'(\[[^\]]*\])', item)
        choices = [_expand_range(p[1:-1]) if p.startswith('[') else [p] for p in pieces if p]
        hosts += [''.join(c) for c in itertools.product(*choices)]
    return hosts


def partition_nodes(slurm_conf):
    parts = {}
    for line in open(slurm_conf):
        line = line.split('#', 1)[0].strip()
        if not line.startswith('PartitionName='):
            continue
        kv = dict(tok.split('=', 1) for tok in line.split() if '=' in tok)
        if 'Nodes' in kv and kv['PartitionName'] != 'DEFAULT':
            parts[kv['PartitionName']] = set(expand_hostlist(kv['Nodes']))
    return parts


# ---------------------------------------------------------------- helpers
class Report:
    def __init__(self):
        self.rows = []

    def add(self, name, n_bad, n_checked, examples=(), note=''):
        self.rows.append((name, n_bad, n_checked, list(examples)[:5], note))

    def show(self):
        w = max(len(r[0]) for r in self.rows)
        for name, bad, checked, ex, note in self.rows:
            flag = 'OK  ' if bad == 0 else 'FAIL'
            print(f"{flag} {name:<{w}}  {bad:>7} / {checked:<7} {note}")
            if bad:
                print(f"       e.g. uniq_id {ex}")


def ex_ids(df, mask):
    return df.loc[mask, 'uniq_id'].head(5).tolist()


def main():
    res_path, dump = sys.argv[1], sys.argv[2]
    df = pd.read_pickle(res_path)
    R = Report()
    n = len(df)

    # ---- identity
    R.add('uniq_id unique', int(df.uniq_id.duplicated().sum()), n, ex_ids(df, df.uniq_id.duplicated()))
    dup_jid = df.jid.duplicated(keep=False)
    R.add('jid appears once (info: splits/resubmits)', int(dup_jid.sum()), n, ex_ids(df, dup_jid))

    # ---- timing
    started = df.start.notna()
    R.add('job has start', int((~started).sum()), n, ex_ids(df, ~started))
    m = started & (df.start < df.submit)
    R.add('start >= submit', int(m.sum()), int(started.sum()), ex_ids(df, m))
    m = started & df.end.notna() & (df.end < df.start)
    R.add('end >= start', int(m.sum()), int(started.sum()), ex_ids(df, m))
    dur = df.end - df.start
    single = df.node_timeline.map(len) <= 1
    m = started & single & (dur != df.runtime)
    R.add('end - start == runtime (unsplit jobs)', int(m.sum()), int((started & single).sum()), ex_ids(df, m))
    m = started & (dur > df.reqtime)
    R.add('end - start <= reqtime (time limit)', int(m.sum()), int(started.sum()), ex_ids(df, m))
    m = started & df.endlimit.notna() & (df.endlimit != df.start + df.reqtime)
    R.add('endlimit == start + reqtime', int(m.sum()), int(started.sum()), ex_ids(df, m))
    m = df.true_submit != df.submit
    R.add('submit == true_submit (info)', int(m.sum()), n, ex_ids(df, m))

    # ---- node counts
    nassigned = df.assigned_nodes.map(len)
    m = single & (nassigned != df.nodes)
    R.add('len(assigned_nodes) == nodes (unsplit)', int(m.sum()), int(single.sum()), ex_ids(df, m))
    m = df.assigned_nodes.map(lambda a: len(a) != len(set(a)))
    R.add('assigned_nodes has no duplicates', int(m.sum()), n, ex_ids(df, m))
    first_tl = df.node_timeline.map(lambda t: t[0][1] if len(t) else None)
    m = df.node_timeline.map(len).gt(0) & (first_tl != df.nodes)
    R.add('node_timeline[0] == nodes', int(m.sum()), int(df.node_timeline.map(len).gt(0).sum()), ex_ids(df, m))
    R.add('jobs that were shrunk (info)', int((~single).sum()), n)

    # ---- partition membership
    parts = partition_nodes(f"{dump}/slurm.conf")
    bad = []
    for uid, p, nodes in zip(df.uniq_id, df.partition, df.assigned_nodes):
        allowed = parts.get(p)
        if allowed is None or not set(nodes) <= allowed:
            bad.append(uid)
    R.add('assigned nodes in job partition', len(bad), n, bad)

    # ---- node exclusivity (unsplit jobs: exact intervals)
    iv = defaultdict(list)
    for uid, s, e, nodes, sg in zip(df.uniq_id, df.start, df.end, df.assigned_nodes, single):
        if pd.isna(s) or pd.isna(e) or not sg:
            continue
        for nd in nodes:
            iv[nd].append((s, e, uid))
    overl, pairs = [], 0
    for nd, lst in iv.items():
        lst.sort()
        for (s1, e1, u1), (s2, e2, u2) in zip(lst, lst[1:]):
            if s2 < e1:
                overl.append((u1, u2)); pairs += 1
    R.add('no node runs two jobs at once (unsplit)', pairs, sum(len(v) for v in iv.values()), overl,
          note='(job-node intervals)')

    # ---- dependencies
    by_jid = df.groupby('jid')
    first = df.sort_values('start').drop_duplicates('jid', keep='first').set_index('jid')
    last = df.sort_values('end').drop_duplicates('jid', keep='last').set_index('jid')
    dep_bad = defaultdict(list); dep_checked = defaultdict(int); missing = 0
    for uid, dep, s in zip(df.uniq_id, df.dependency, df.start):
        if not isinstance(dep, str) or pd.isna(s):
            continue
        for clause in re.split(r'[,?]', dep):
            if ':' not in clause:
                continue
            kind, *ids = clause.split(':')
            for j in ids:
                j = j.split('+')[0].split('(')[0]
                if j not in first.index:
                    missing += 1
                    continue
                dep_checked[kind] += 1
                if kind in ('afterok', 'afterany', 'afternotok') and s < last.loc[j, 'end']:
                    dep_bad[kind].append(uid)
                elif kind == 'after' and s < first.loc[j, 'start']:
                    dep_bad[kind].append(uid)
    for kind in sorted(dep_checked):
        R.add(f'dependency {kind}: child starts after parent', len(dep_bad[kind]), dep_checked[kind], dep_bad[kind])
    R.add('dependency targets not in results (info)', missing, missing)

    # singleton: no two jobs of same (user, name) with singleton overlapping
    sing = df[df.dependency.fillna('').str.contains('singleton') & started]
    sbad = 0; schecked = 0
    for (_, _), g in df[started].groupby(['user', 'name']):
        if not g.uniq_id.isin(sing.uniq_id).any():
            continue
        g = g.sort_values('start')
        for (_, a), (_, b) in zip(g.iterrows(), g.iloc[1:].iterrows()):
            if b.uniq_id in set(sing.uniq_id):
                schecked += 1
                if b.start < a.end:
                    sbad += 1
    R.add('singleton: no overlap with same user+name', sbad, schecked)

    # ---- node events (DOWN: never running; DRAIN: never starting)
    ev = pd.read_csv(f"{dump}/sacctmgr_events.csv", sep='|', usecols=['NodeName', 'TimeStart', 'TimeEnd', 'State'])
    ev = ev[(ev.NodeName.notna()) & (ev.TimeStart != 'Unknown')]
    ev['TimeStart'] = pd.to_datetime(ev.TimeStart, format='%Y-%m-%dT%H:%M:%S', errors='coerce')
    ev['TimeEnd'] = pd.to_datetime(ev.TimeEnd.replace('Unknown', '2100-01-01T00:00:00'),
                                   format='%Y-%m-%dT%H:%M:%S', errors='coerce')
    lo, hi = df.start.min(), df.end.max()
    ev = ev[(ev.TimeEnd > lo) & (ev.TimeStart < hi)]
    ev['kind'] = np.where(ev.State.str.contains('DRAIN'), 'DRAIN', 'DOWN')
    evn = defaultdict(list)
    for nd, a, b, k in zip(ev.NodeName, ev.TimeStart, ev.TimeEnd, ev.kind):
        evn[nd].append((a, b, k))
    run_down, start_drain, chk = [], [], 0
    for nd, lst in iv.items():
        for (s, e, uid) in lst:
            for (a, b, k) in evn.get(nd, ()):
                chk += 1
                if k == 'DOWN' and s < b and a < e:
                    run_down.append(uid)
                if k == 'DRAIN' and a <= s < b:
                    start_drain.append(uid)
    R.add('no job runs on a DOWN node', len(set(run_down)), int(single.sum()), list(dict.fromkeys(run_down)))
    R.add('no job starts on a DRAIN node', len(set(start_drain)), int(single.sum()), list(dict.fromkeys(start_drain)))

    # ---- reservations (jobs not in the reservation should not run on its nodes)
    rs = pd.read_csv(f"{dump}/sreport_resv.csv", sep='|', usecols=['Name', 'Nodes', 'Start', 'End'])
    rs['Start'] = pd.to_datetime(rs.Start, errors='coerce'); rs['End'] = pd.to_datetime(rs.End, errors='coerce')
    rs = rs[(rs.End > lo) & (rs.Start < hi) & rs.Nodes.notna()]
    rvn = defaultdict(list)
    for name, nodes, a, b in zip(rs.Name, rs.Nodes, rs.Start, rs.End):
        for nd in expand_hostlist(nodes):
            rvn[nd].append((a, b, name))
    resv_of = dict(zip(df.uniq_id, df.reservation.fillna('')))
    rbad, rnames = [], defaultdict(int)
    for nd, lst in iv.items():
        for (s, e, uid) in lst:
            for (a, b, name) in rvn.get(nd, ()):
                if s < b and a < e and resv_of[uid] != name:
                    rbad.append(uid); rnames[name] += 1
    R.add('non-reservation jobs avoid reserved nodes', len(set(rbad)), int(single.sum()),
          list(dict.fromkeys(rbad)), note=f'({len(rnames)} distinct reservations involved)')

    R.show()
    return R, df, rnames


if __name__ == '__main__':
    main()
