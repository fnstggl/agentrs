"""Exploratory paired decomposition into initial error and later learning. No frozen decisions change."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).parent

def rows(name):
    return [json.loads(s) for s in (ROOT/name).read_text().splitlines()]

def draws(n):
    z = (83751 + np.arange(1, 10000*n+1, dtype=np.uint64)*0x6d2b79f5).astype(np.uint32)
    t = (z ^ (z >> 15)) * (z | 1)
    t ^= t + (t ^ (t >> 7)) * (t | 61)
    p = (t ^ (t >> 14)).reshape(-1, n).astype(float)/2**32
    return 2*np.floor(n*p/2).astype(int)+np.arange(n)%2

def ci(x):
    lo,hi=np.sort(x[D].mean(axis=1))[[249,9750]]
    return [float(v) for v in (x.mean(),lo,hi)]

def contrasts(orig,full):
    gap=orig-full
    return dict(initial=ci(gap[:,0]),eight=ci(gap[:,4]),cold=ci(gap[:,5]),
        more_gain_to_eight=ci(gap[:,4]-gap[:,0]),more_gain_to_cold=ci(gap[:,5]-gap[:,0]),
        after_eight=ci(gap[:,5]-gap[:,4]),initial_to_eight=ci(full[:,0]-full[:,4]),
        initial_to_cold=ci(full[:,0]-full[:,5]))
D=draws(96)
output={}
for case in ['hinge','corner','smooth']:
    tag='hinge' if case=='hinge' else 'span'
    H=sum((rows(f'{tag}_{j}.jsonl') for j in range(24)),[])
    r=[v['record'] if tag=='hinge' else v['data'][case]['record'] for v in H]
    assert len({v['id'] for v in H})==96
    output[case]={}
    for name,keys in [('related',['familiar','changed']),('misleading',['misleading']),('stable',['stable'])]:
        def data(a):
            return np.array([[v[k][a]['loss']+[v[k][a]['cold']] for k in keys] for v in r]).mean(axis=1)
        output[case][name]={a:contrasts(data('original'),data(a)) for a in ['full','fixed']}
print(json.dumps(output,indent=2))
