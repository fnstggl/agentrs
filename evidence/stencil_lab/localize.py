"""Offline attribution. Uses truth after deployment. Never imported during search."""
import json,sys,math
from itertools import combinations
from collections import Counter
from pathlib import Path
import numpy as np
from .audit import bits,inputs,require

def canonical(g):
    return sorted(sorted(r) for r in g)

def covers(truth,rank,X,y):
    # Necessary conditions for the true graph to be available to join.
    # There may be nonidentical programs with equal held accuracy.
    pos={j:i+1 for i,j in enumerate(rank)}
    allowed=[r for r in truth if math.prod(pos[j] for j in r)<=400000]
    if int(y.sum())<42:return 'few positives'
    if len(allowed)<2:return 'missing pair'
    if len(truth)==2:return 'reachable'
    for g,h in combinations(allowed,2):
        med=lambda g:X[:,g].sum(1)>=3
        same=med(g)==med(h)
        wanted=(med(g)==y.astype(bool))[same]
        # Exactly the original tie break, increasing site index.
        order=sorted(set(range(169))-set(g+h),key=lambda j:(int((X[same,j]!=wanted).sum()),j))
        if (set(sum(truth,[]))-set(g+h)).issubset(order[:24]):
            return 'reachable'
    return 'third excluded'

def diagnose(row):
    seed,kind=row['seed'],row['kind']
    k={'two':2,'three':3}[kind]
    truth=np.random.default_rng([99381,seed]).permutation(169)[:5*k].reshape(k,5).tolist()
    X=inputs(seed,0)
    Q=np.concatenate([inputs(seed,i) for i in (1,2)])
    y,w=bits(X,truth),bits(Q,truth)
    out={}
    for key in ['lock','learn16','plain16','updated','learn32','plain32']:
        n=16 if key=='lock' or key.endswith('16') else 32
        rec=row['search'][key]
        g,b=rec['graph'],rec['bill']
        rank=b['rank']
        exact=canonical(g)==canonical(truth)
        cut=covers(truth,rank,X[:n*16],y[:n*16])
        z=bits(Q,g)
        # Even an oracle binary readout chosen on these SAME goals has
        # to miss the minority label of every occupied feature value.
        irreducible=sum(min(np.bincount(w[z==j],minlength=2)) for j in (0,1))
        if exact:
            require(not irreducible)
            if b['loss']>0:require(cut=='reachable')
            result='local exact' if b['loss']==0 else 'join exact'
        elif not b['final']:result='consistent wrong'
        else:result=cut
        out[key]=(result,int(irreducible),int(b.get('join',{}).get('overflow',False)))
    return out

def report(rows):
    result={}
    for kind in ('two','three'):
        sel=[r for r in rows if r['kind']==kind]
        require(len(sel)==16)
        audit=[diagnose(r) for r in sel]
        result[kind]={}
        for key in audit[0]:
            result[kind][key]=dict(reasons=dict(Counter(r[key][0] for r in audit)),
                min_errors=sum(r[key][1] for r in audit),overflow=sum(r[key][2] for r in audit))
        for k,keys in [('continued16',['prefix','lock']),('continued32',['prefix','lock','updated']),
                       ('cold16',['learn16']),('cold32',['learn32']),('plain16',['plain16']),('plain32',['plain32'])]:
            bills=[r['search'][a]['bill'] for r in sel for a in keys]
            result[kind][k+'_bill']=dict(cpu_ns=sum(b['total_ns'] for b in bills),
                local_evaluations=sum(b['tests'] for b in bills),
                candidate_votes=sum(b.get('join',{}).get('votes',0) for b in bills),
                completions=sum(b.get('join',{}).get('completions',0) for b in bills))
        a=Counter()
        for r in sel:
            equal=lambda k,h:canonical(r['search'][k]['graph'])==canonical(r['search'][h]['graph'])
            a['same_16']+=equal('lock','learn16')
            a['same_32']+=equal('updated','learn32')
            a['revised']+=not equal('lock','updated')
            a['head_changed']+=r['scores']['16']['cold']['lock']['head']!=r['scores']['32']['cold']['lock']['head']
        result[kind]['changes']=dict(a)
    return result

if __name__=='__main__':
    with open(sys.argv[1]) as f:
        next(f)
        print(json.dumps(report(list(map(json.loads,f))),indent=1))
