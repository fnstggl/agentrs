"""Audit all replay responses, including each certificate, without native search.
Compute durations by event scheduling, independently of the graph learner."""
import json,base64,gzip
from pathlib import Path
from itertools import combinations
from project import inputs
from certify import certify,orientation
from audit import subsets,read
from emit import emit
from screen import fresh
import numpy as np

def finish(graph,word):
    # Enumerate completions in chronological order. Direction is immaterial
    # if these relations admit a topological extension.
    order=orientation(graph)
    assert order is not None
    before=[set() for _ in word]
    for b,(i,j) in enumerate(combinations(range(10),2)):
        if graph&(1<<b):
            if order.index(i)>order.index(j):i,j=j,i
            before[j].add(i)
    ends={}
    for i in order:
        ends[i]=max([ends[j] for j in before[i]] or [0])+word[i]
    return max(ends.values())

def unpack(name):
    return [json.loads(z) for z in gzip.decompress(base64.b64decode(''.join(
        p.read_text() for p in sorted(Path().glob(name))))).splitlines()]

def main():
    old=[r for r in unpack('measure??.txt') if r['kind'] in ('relay','fork')]
    n=proofs=acted=0
    for r,s in zip(old,unpack('active.txt'),strict=True):
        i,k=r['seed'],r['kind']
        assert (i,k,r['posthoc']['pair_graph'])==(s['seed'],s['kind'],s['true_graph'])
        t=r['first'].copy()
        gt=s['true_graph']
        for e in s['events']:
            if e['proved']:
                _,gs=certify(t)
                assert gs==[gt]==e['bank'] and not e['censored']
                proofs+=1
            if len(t)<16:
                assert e['actual']==finish(gt,e['x'])
                assert e['predicted']==[finish(h,e['x']) for h in e['bank']]
                t.append([e['x'],e['actual']])
                acted+=1
        q=inputs(i)[-1]
        histories=[x for x,y in t+r['extra']]
        truth=[finish(gt,x) for x in histories+q]
        assert truth[:32]==[y for x,y in t+r['extra']]
        terms={a:subsets(v['bank'][0]) for a,v in s['cold'].items()}
        terms.update({a:s['terms'] for a in ['live','cut','sham','restore']})
        bodies=[emit(u,a) for a,u in terms.items()]
        outputs=fresh(bodies,histories+q)
        for (a,u),z in zip(terms.items(),outputs):
            used=u[1:] if a=='cut' and len(u)>1 else u
            assert z.tolist()==[read(used,x) for x in histories+q]
            scores=[sum(int(z[j])+truth[:m][0]-int(z[:m][0])==truth[j] for j in range(32,len(truth))) for m in (16,32)]
            assert scores==s['score'][a]
            n+=1
    print('programs',n,'new measurements',acted,'verified prefix proofs including repeats',proofs)
if __name__=='__main__':main()
