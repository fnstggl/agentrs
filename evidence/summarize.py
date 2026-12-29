"""Combine paired development records. Usage: python evidence/summarize.py rec*.log"""
import sys
import json
from pathlib import Path
import numpy as np


def paired(diff, seed=233, n=5000):
    r = np.random.default_rng(seed)
    draws = r.choice(diff, (n, len(diff))).mean(1)
    return np.round([np.mean(diff), *np.quantile(draws, [.025, .975])], 6).tolist()


def summary(paths):
    ref = json.loads(Path(__file__).with_name('replay.json').read_text())
    parts = sorted([json.loads(line) for p in paths for line in Path(p).read_text().splitlines()],
                   key=lambda q: q["first"])
    start = 0
    for p in parts:
        assert p['first'] == start
        start += len(p['map'])
        assert all(len(p[k]) == len(p['map']) for k in ('pooled','mix','always','edit'))
    assert start == len(ref['rows']) == 256
    tab = dict(zip(ref['columns'], np.array(ref['rows']).T))
    x = {k: np.concatenate([p[k] for p in parts]) for k in ('map','pooled','mix','always','edit')}
    diff = {}
    for before, after in [('map','map'),('pooled','pooled'),('top6_mixture','mix'),
                          ('force_edit','always'),('sharper_all','map')]:
        d = tab[before]-x[after]
        diff[before+' minus repaired '+after] = paired(d.reshape(-1,2).mean(1))
    return dict(note="Development replay. Same 128 donors as replay.json, 64 additional unlabeled historical banks. CPU process seconds include generation per shard and episode work, exclude imports, earlier runs and analysis.",
                mean={k: round(v.mean(),6) for k,v in x.items()}, paired_donor_95=diff,
                edits=int(x['edit'].sum()), old_nonedit_now_edit=int(x['edit'][tab['edit']==0].sum()),
                cpu_seconds=round(sum(p['cpu_s'] for p in parts)+sum(json.loads(Path(q).read_text().splitlines()[0])['prepare_s'] for q in paths),3),
                columns=list(x),rows=np.array(list(x.values())).T.round(6).tolist())


if __name__ == '__main__':
    print(json.dumps(summary(sys.argv[1:]),separators=(',',':'),allow_nan=False))
