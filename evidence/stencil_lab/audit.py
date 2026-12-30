"""Separate reconstruction. No solver, deployment or simulator calls for scoring."""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from hashlib import sha256
import json,sys
from .fit import compile_groups  # only for identity, never for outcomes

def require(test):
    if not test:raise ValueError("invalid receipt")

def inputs(seed,block):
    rng=np.random.default_rng([13057,block,seed])
    i,j=np.indices((13,13))
    out=[]
    for _ in range(32 if block==0 else 8):
        raw=rng.standard_normal((13,13))
        if block==2:raw=gaussian_filter(raw,1.12,mode='wrap')
        rows,cols=divmod(rng.choice(169,size=16,replace=False),13)
        out.append((raw[(rows[:,None]+i.flatten()-6)%13,
                        (cols[:,None]+j.flatten()-6)%13]>=0).astype(int))
    return np.concatenate(out)

def bits(x,g):
    if not g:return x[:,84]
    require(len(g) in (2,3) and all(len(r)==5 for r in g))
    require(len(set(sum(g,[])))==5*len(g) and all(0<=j<169 for r in g for j in r))
    levels=x[:,np.array(g)].sum(2)>=3
    return (levels.all(1)|~levels.any(1)).astype(int)

def mask(v):return int(''.join(map(str,v[::-1])),2)

def cut(g):
    if not g:return []
    j=min(set(range(169))-set(sum(g,[])))
    return [[j]+g[0][1:]]+g[1:]

def verify(row):
    seed,kind=row['seed'],row['kind']
    taps=np.random.default_rng([99381,seed]).permutation(169)
    k={'keep':0,'relabel':0,'two':2,'three':3}[kind]
    truth=taps[:5*k].reshape(k,5).tolist()
    X=inputs(seed,0)
    Q=np.concatenate([inputs(seed,i) for i in (1,2)])
    y=bits(X,truth)^int(kind=='relabel')
    w=bits(Q,truth)^int(kind=='relabel')
    require(mask(y)==row['responses'] and mask(w)==row['truth'])
    logs=row['search']
    expected={'prefix','lock','repeat','updated'}|{a+str(i) for i in (16,32)
              for a in ['learn','plain','random','shuffled']}
    require(expected==set(logs))
    checked=0
    for key,z in logs.items():
        m=128 if key=='prefix' else (512 if key=='updated' or key.endswith('32') else 256)
        ix=np.arange(m)%(128 if key=='repeat' else m)
        def cost(g):
            v=int((bits(X[ix],g)!=y[ix]).sum())
            return min(v,m-v)
        b=z['bill']
        require(sorted(b['rank'])==list(range(169)))
        require(cost(z['graph'])==b['final'])
        best=cost([])
        for start,L,end,F in b['attempts']:
            require(cost(start)==L and cost(end)==F and F<=L)
            best=min(F,best)
            checked+=1
        require(best==b['loss'])
        if b['final']!=best:require(b['final']==0 and b['join']['disjoint']>=1)
    cold=0
    for n in ('16','32'):
        z=row['scores'][n]
        A=z['graphs']
        require(set(A)==set(z['correct'])==set(z['cold']))
        require(len(A)==13+int(n=='32'))
        for a in ['prefix','lock','repeat']+(['updated'] if n=='32' else []):
            require(A[a]==logs[a]['graph'])
        for a in ('learn','plain','random','shuffled'):
            require(A[a]==logs[a+n]['graph'])
        for a in ('learn','plain'):
            choices=[(e[3],e[2]) for e in logs[a+n]['bill']['attempts']]
            m=int(n)*16
            d=int((X[:m,84]!=y[:m]).sum())
            require(A[a+'_local']==min(choices+[(min(d,m-d),[])])[1])
        require(A['sham']==A['lock'][::-1] and A['cut']==cut(A['lock']))
        require(A['lock']==A['restore'] and A['fixed']==[])
        for a,g in A.items():
            v=z['cold'][a]
            m=int(n)*16
            u=bits(X[:m],g)
            counts=np.bincount(u*2+y[:m],minlength=4).reshape(2,2)
            h=counts.argmax(1)
            p=h[bits(Q,g)]
            require(v['counts']==counts.tolist() and v['head']==h.tolist())
            require(v['mask']==mask(p) and z['correct'][a]==(p==w).reshape(2,128).sum(1).tolist())
            require(sha256(compile_groups(g).encode()).hexdigest()==v['sha'])
            cold+=1
    return checked,cold

def totals(rows):
    require([(r['seed'],r['kind']) for r in rows]==[(s,k) for s in range(2000,2016)
                 for k in ('two','three','keep','relabel')])
    counts=np.array([verify(r) for r in rows]).sum(0).tolist()
    result=dict(cases=len(rows),checked_starts=counts[0],clean_fits=counts[1],
                search_ns=sum(r['search_ns'] for r in rows),
                deploy_ns=sum(z['deploy_ns'] for r in rows for z in r['scores'].values()))
    for k in ('two','three','keep','relabel'):
        group=[r for r in rows if r['kind']==k]
        result[k]={}
        for n in ('16','32'):
            values={a:np.array([r['scores'][n]['correct'][a] for r in group])
                    for a in group[0]['scores'][n]['correct']}
            summary={}
            for a,q in values.items():
                diff=(values['lock']-q).sum(1)
                summary[a]=dict(total=int(q.sum()),perfect=int((q.sum(1)==256).sum()),
                    by_source=q.sum(0).tolist(),lock_wtl=[int((np.sign(diff)==t).sum()) for t in (1,0,-1)])
            result[k][n]=summary
    return result

if __name__=='__main__':
    if not __debug__:raise ValueError('debug required')
    with open(sys.argv[1]) as f:
        setup=json.loads(next(f))
        require(setup['shared_candidates']==1536555)
        print(json.dumps(totals(list(map(json.loads,f))),indent=1))
