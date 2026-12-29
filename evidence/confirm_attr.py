"""Independently recover the deployment contrasts and paired intervals."""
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

J=sum((rows(f'confirm_{j}.jsonl') for j in range(24)),[])
assert [h['id'] for h in J]==list(range(7100,7196))
V=rows('confirm_check.jsonl')
assert [r['id'] for r in V]==[h['id'] for h in J]
out={'checks':sum(r['checks'] for r in V),'deep':sum(r['deep'] for r in V)}
for tag,ks in [('all',[0,1,2]),('unchanged',[0]),('shift',[1,2])]:
    z=[h['results'][k] for h in J for k in ks]
    missing=np.array([not any(a['accuracy']) for a in z])
    right=np.array([a['accuracy'][a['weights']['vote']] for a in z])
    replay=np.array([a['accuracy'][a['weights']['replayVote']] for a in z])
    saved=np.array([a['accuracy'][0] for a in z])
    L=np.array([a['losses']['32']['vote'] for a in z])
    best=np.array([min(a['losses']['32'][n] for n in ('live','best')) for a in z])
    group=out[tag]=dict(n=len(z),missing=int(missing.sum()),wrong_choice=int((~missing&~right).sum()),new_errors_vs_cautious=int((~right&saved).sum()),corrected_vs_cautious=int((right&~saved).sum()),corrected_vs_replay=int((right&~replay).sum()),lost_vs_replay=int((~right&replay).sum()),hindsight_loss=float(best.mean()),relative_to_hindsight=float((L.mean()-best.mean())/L.mean()))
    for name,m in [('missing_coverage',missing),('wrong_choice_if_available',~missing&~right),('right_choice',right)]:
        group[name]=dict(fraction_of_mse=float(L[m].sum()/L.sum()),mean=float(L[m].mean()) if m.sum() else None)
print(json.dumps(out,indent=1))
