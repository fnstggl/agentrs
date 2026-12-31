"""Deterministic synthetic inputs separate from the registered installations."""
import json
from hashlib import sha256
import random
import resource
import time
import numpy as np

if __package__:
    from . import rival
else:
    import rival


def seal(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def canonical(mode,rows):
    def one(r):
        return sorted(r) if mode!=3 else [r[0]]+sorted(r[1:])
    return [mode,[one(r) for r in rows] if mode else []]


def generate(seed,mode):
    g=random.Random(seed)
    rows=[g.sample([j for j in range(12) if j!=i],3) for i in range(12)]
    return canonical(mode,rows),4095 if seed%2 else 0


def runs(spec,x):
    m,rows=spec
    now=((np.asarray(x)[:,None]>>np.arange(12))%2).astype('i1')
    lag=now
    history=[]
    for step in range(5):
        if m>1 or (m==1 and not step):
            old=lag if m==3 else now
            head,left,right=np.asarray(rows).T
            after=old[:,head]+now[:,left]+now[:,right]>=2
            lag,now=now,after.astype('i1')
        history.append(now)
    return np.stack(history)


def observe(graph,mask):
    def step(a,b):
        return sum(int(((a>>i&1)+(b>>j&1)+(b>>k&1))>=2)<<site
                   for site,(i,j,k) in enumerate(graph[1]))
    m=graph[0]
    if m==0:
        return mask
    first=step(mask,mask)
    return first if m==1 else step(mask if m==3 else first,first)


def passive(seed,design):
    g=random.Random(seed)
    for i in range(12):
        g.sample([j for j in range(12) if j!=i],3)
    x=[0,4095]
    while len(x)<32:
        if design in ('plain','balanced'):
            v=g.randrange(4096)
            if design=='balanced' and (v.bit_count()!=6 or v in x or 4095-v in x):
                continue
        elif design=='repeated':
            v=0
        else:
            v=sum(1<<j for j in g.sample(range(12),3))
        x.append(v)
    return x


def trial(seed,mode,design='active'):
    graph,flip=generate(seed,mode)
    x,y,history=[],[],[]
    def ask(mask):
        assert type(mask) is int and mask in range(4096)
        history.append(seal([x,y,mask]))
        reply=observe(graph,mask)^flip
        x.append(mask)
        y.append(reply)
        return reply
    report=dict(seed=seed,mode=mode,inverted=bool(flip),design=design,fits=[])
    if design=='active':
        start=time.process_time()
        output=rival.buyer(ask)
        cpu=time.process_time()-start
        assert [v['before'] for v in output['events']]==history
        assert output['x']==x and output['y']==y
        assert all(len(v['p'])==12 and min(v['p'])>=0 and max(v['p'])<=1024
                   for v in output['events'])
        report.update(buy_cpu=cpu,bytes=len(json.dumps(output)),purchase=seal(output),work=output['work'])
    else:
        for w in passive(seed,design):
            ask(w)
    assert len(x)==32 and x[:2]==[0,4095]
    report['tape']=seal([x,y])
    full=np.arange(4096)
    expected=runs(graph,full)[[2,4]]
    for n in (16,32):
        start=time.process_time()
        chosen,log=rival.solve(x[:n],y[:n])
        elapsed=time.process_time()-start
        check=[observe(chosen,v)^w for v,w in zip(x[:n],y[:n])]
        mistakes=sum(z.bit_count() for z in check)
        h=4095 if mistakes>6*n else 0
        assert log['disagreements']==sum((z^flip).bit_count() for z in check)
        model=runs(chosen,full)[[2,4]]
        gap=(model^(1 if h!=flip else 0))!=expected
        measured=1-float(gap.mean())
        if log['complete']:
            assert not mistakes or mistakes==12*n
            allgraphs,proof=rival.census(x[:n],y[:n])
            assert proof['complete'] and graph in allgraphs and chosen in allgraphs
            assert len(allgraphs)==len(set(map(seal,allgraphs)))==sum(log['counts'])
            assert proof['bank']==log['bank']
        report['fits'].append(dict(n=n,cpu=elapsed,mode=chosen[0],match=chosen==graph,
            full_population_bit=measured,board=1-float(gap.any(2).mean()),
            bit_errors_3_5=gap.sum((1,2)).tolist(),program=seal(chosen),
            counts=log['counts'],resolved=log['complete'],counts_exact=log['counts_complete'],
            attempts=log['attempts'],error=log['disagreements'],bill=seal(log),
            mean=log['conditional_mean'],bound=log['conditional_upper'],scope=log['forecast_scope']))
    report['peak_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return report


def examples():
    entries=[trial(s,m) for s in range(127318,127326) for m in (2,3)]
    entries+=[trial(s,m) for s in (127318,127319,127320) for m in (1,0)]
    entries+=[trial(34580,m,'plain') for m in (2,3,1)]
    entries+=[trial(34596,m,'sparse') for m in (2,3)]
    entries+=[trial(34580,1,'repeated'),trial(34578,3,'balanced')]
    return entries


if __name__=='__main__':
    print(json.dumps(examples(),sort_keys=True,separators=(',',':')))
