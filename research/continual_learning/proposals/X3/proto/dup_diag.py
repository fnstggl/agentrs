"""Root-cause probe for duplicate spawns after genuine changes (well-specified world of check_T4.py, rule v2)."""
import json
import numpy as np
import torch
import check_T4
from fml import MechLibrary

torch.set_num_threads(1)
records = []
orig_cp = MechLibrary._cp_scores
orig_nv = MechLibrary._new_version
state = {}


def cp_hook(self, gi, items, cur, dests):
    out = orig_cp(self, gi, items, cur, dests)
    state['last'] = (gi, cur, list(dests), out, [int(it[3][0]) for it in items])
    return out


def nv_hook(self, gi, items, base=None):
    if self.versions[gi] and 'last' in state and state['last'][0] == gi:
        _, cur, dests, out, labs = state['last']
        lab_of = {k: max(v['counts'], key=v['counts'].get)[0] for k, v in self.versions[gi].items() if v['counts']}
        suffix_lab = int(items[-1][3][0]) if items else None
        target = [k for k, l in lab_of.items() if l == suffix_lab and k != cur]
        rec = dict(gi=gi, cur=cur, cur_lab=lab_of.get(cur), suffix_lab=suffix_lab, n_suffix=len(items),
                   window_labs=labs, target_versions=target,
                   target_in_candidates=[k in dests for k in target],
                   target_n=[self.versions[gi][k]['n'] for k in target],
                   s_new=out[None][0], s_targets=[out[k][0] if k in out else None for k in target],
                   n_versions=len(self.versions[gi]))
        if target:
            records.append(rec)
    return orig_nv(self, gi, items, base)


MechLibrary._cp_scores = cp_hook
MechLibrary._new_version = nv_hook
r = check_T4.run(0, 6.0, nseg=30)
print(json.dumps(r))
inc = sum(all(x) for x in (rec['target_in_candidates'] for rec in records))
print('duplicate spawns with a known target version:', len(records), '| target was a candidate:', inc)
for rec in records[:12]:
    print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in rec.items() if k != 'window_labs'},
          'window labels', rec['window_labs'])
json.dump(records, open('results/dup_diag_v2.json', 'w'), default=float)
