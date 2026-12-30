"""Exact consistency check on the one failed live case with full projected coverage."""
import itertools
from audit import *
b=next(b for b in load_data('proofs') if b['seed']==90511)
r=next(r for r in b['rows'] if r['system']=='sum' and r['kind']=='range')
tape=r['prefix']+[e[1:] for e in r['logs']['live']['events']]
# Find forced addresses without assuming a particular branch sequence.
def addresses(w,y):
    for bits in itertools.product([0,1],repeat=len(w)-1):
        seq=(0,)+bits
        if len(set(zip(w,seq)))>len(set(w)):
            continue
        if all(sum(j+1 for j in range(i+1) if seq[j]==seq[i])==y[i] for i in range(len(w))):
            yield seq
rows=[(w,list(addresses(w,y))) for w,y in tape[8:]]
print('hidden routes per stream',[len(s) for w,s in rows])
for mask in r['logs']['live']['masks']:
    possible=[{}]
    for w,routes in rows:
        next_set=[]
        for seq in routes:
            for mapping in possible:
                trial=mapping.copy()
                if all(trial.setdefault(x&mask,b)==b for x,b in zip(w,seq)):
                    next_set.append(trial)
        possible=next_set
    keys={q&mask for q in range(1024)}
    print('mask',mask,'legal projected assignments',sum(2**(len(keys)-len(m)) for m in possible))
    for m in possible[:2]:
        print('branch one',sorted(x for x in m if m[x]),'free',sorted(keys-set(m)))
actual=[w for w,y in tape]
print('export missed paid readings',int((np.array(answers(r,actual,r['trees']['live']))!=np.array([y for w,y in tape])).sum()))
