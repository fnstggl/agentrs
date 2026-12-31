"""Fresh, unrelated engineering fixtures. No host or grade imports."""
import hashlib
import json
import random
import resource
import sys
import time

import numpy as np
if __package__:
    from . import solver
else:
    import solver

def sample(seed,m):
    r=random.Random(seed)
    width=r.choice([4,5,6,7,9,10,11,12])
    d=r.randrange(2)
    sites=[0]
    while len(sites)<8:
        q=r.randrange(256)
        if all((s%16-q%16)**2+(s//16-q//16)**2>=(9 if s else 16)for s in sites):sites.append(q)
    labels=r.sample([0]*3+[1]*4,7)
    rows=[[0,0]]+sorted([q,k]for q,k in zip(sites[1:],labels))
    if m<2:return [8,0,[]],m
    if m==2:return [width,0,[]],d
    return [0,16 if m==4 else 0,rows],d


def labels(s,paths):
    b,c,handles=s
    q=np.asarray(paths)
    if b:return (q%16>=b).astype(int)
    p,v=np.asarray(handles).T
    z=np.arange(256)[:,None]
    d=(p%16-z%16)**2+(p//16-z//16)**2
    current=np.zeros(len(paths),dtype=int)
    out=[]
    for u in q.T:
        gap=d[u]
        gap[np.arange(len(gap)),current]-=c
        current=gap.argmin(1)
        out.append(v[current])
    return np.array(out).T


def valid(s):
    b,c,row=s
    if b:
        assert 1<=b<=15 and c==0 and row==[]
    else:
        assert 0<=c<=16 and 1<=len(row)<=8 and row[0]==[0,0]
        assert [q for q,v in row]==sorted(set(q for q,v in row))
        assert all(0<=q<256 and v in (0,1) for q,v in row)
    assert json.loads(json.dumps(s,allow_nan=False))==s


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def orders(seed,m,active):
    target,inv=sample(seed,m)
    rng=random.Random(992113+seed)
    history=[]
    def ask(w):
        assert type(w) is list and len(w)==4 and all(type(u)is int and 0<=u<=255 for u in w)
        reply=[int(a)^inv^int(rng.random()<.05) for a in labels(target,[w])[0]]
        history.append((w[:],reply[:]))
        return reply
    if active:
        receipt=solver.buyer(ask)
        x,y,events=(receipt[k] for k in ('x','y','events'))
        assert list(zip(x,y))==history and len(events)==32
        for n,e in enumerate(events):
            assert e['n']==n and e['before']==digest([x[:n],y[:n],x[n]])
            assert len(e['forecast'])==4 and all(.05-1e-10<=f<=.95+1e-10 for f in e['forecast'])
            if n>=2:
                assert e['benefit']>=-1e-10 and e['information']>=-1e-10
                assert e['information']<2.855 and abs(sum(e['law_mass'])-1)<1e-9
        assert receipt['work']['query_scores']==30*(192+1024+1)
    else:
        r=random.Random(335694+seed)
        x=[[0]*4,[1,16,17,0]]+[r.choices(range(256),k=4) for i in range(30)]
        receipt={'x':x,'y':[ask(u) for u in x]}
    assert len(x)==32 and x[:2]==[[0]*4,[1,16,17,0]]
    return receipt


def trial(seed,m,active,times):
    start=time.process_time()
    tape=orders(seed,m,active)
    if active:
        times['buyer'].append(time.process_time()-start)
    x,y=tape['x'],tape['y']
    result=dict(seed=seed,law=m,active=active,receipt=digest(tape))
    models={}
    for n in (16,32):
        begin=time.process_time()
        s,w=solver.solve(x[:n],y[:n])
        times[str(n)].append(time.process_time()-begin)
        for model in (s,w['medoid'],w['peak']):
            valid(model)
        assert w['utility']==sorted(w['utility'])
        assert w['color_terms']==140*w['likelihoods'] and w['winner_pairs']==4*n*w['likelihoods']
        assert w['proposals']==2048*11*18
        assert w['likelihoods']==4096+w['proposals']-w['invalid']
        assert abs(sum(w['law_mass'])-1)<1e-9
        models[n]=[s,w['medoid'],w['peak']]
        result[str(n)]=dict(digest=digest([s,w]),law=int(np.argmax(w['law_mass'])),
                            tries=w['nominees'],likelihoods=w['likelihoods'])
    target,inv=sample(seed,m)
    rg=np.random.default_rng(773294+seed)
    jumps=rg.integers(256,size=(128,12))
    moves=[rg.integers(16,size=(128,2))]
    for shift in rg.integers(-3,4,size=(11,128,2)):
        moves.append(np.clip(moves[-1]+shift,0,15))
    walks=np.stack(moves,axis=1)@[1,16]
    q=np.vstack([jumps,walks])
    true=labels(target,q)^inv
    for key,fit,cap in (('16',16,16),('32',32,32),('frozen',16,32)):
        def hits(s):
            error=np.count_nonzero(labels(s,x[:cap])!=y[:cap])
            flipped=int(error>2*cap)
            ok=((labels(s,q)^flipped)==true)
            return [int(ok[:128].sum()),int(ok[128:].sum())]
        result.setdefault(key,{})['hits']=[hits(v) for v in models[fit]]
    return result


def run():
    times={key:[] for key in ('buyer','16','32')}
    rows=[trial(seed,m,active,times) for seed in range(7642,7648)
          for m in (3,4) for active in (False,True)]
    rows+=[trial(7642,m,True,times) for m in (0,1,2)]
    print(json.dumps(rows,separators=(',',':'),sort_keys=True))
    cost={k:dict(n=len(v),max=round(max(v),5),mean=round(sum(v)/len(v),5))
          for k,v in times.items()}
    cost.update(peak_kib=resource.getrusage(0).ru_maxrss)
    print(json.dumps(cost,sort_keys=True),file=sys.stderr)


if __name__=='__main__':
    run()
