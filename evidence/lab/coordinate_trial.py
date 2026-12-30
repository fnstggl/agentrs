"""Development only. A host with many binary sensors over a previously learned circuit."""
import sys,json,time,resource
from collections import Counter
from itertools import product,combinations
import numpy as np
from . import coordinates as C
from .logic_basis import emit,discover
from .graph import check,Program
from random import Random
from test_logic_basis import measure,apply,truth


def source():
    rng=Random(410)
    prompts=[()]+[tuple(rng.choices(range(4),k=18)) for _ in range(256)]
    raw,bill=discover(prompts,measure,4)
    e,u,w=C.topology(emit(raw).dump())
    check(len(e)==64 and len({truth(x) for x in w})==64)
    for i,x in enumerate(w):
        for a in range(4):
            check(truth(x+(a,))==truth(w[e[i,a]]))
    return e,u,w,bill


def host(h,words):
    rng=np.random.default_rng(h)
    # Hidden code is a random bijection of physical states, with no
    # relationship to action IDs, previous graph or query order.
    code=rng.permutation(np.array(list(product((0,1),repeat=6))))
    physical=lambda x:sum(q<<j for j,q in enumerate(truth(x)))
    z=code[[physical(w) for w in words]]
    sensors=[]
    for i,j in combinations(range(6),2):
        for a,b in product((0,1),repeat=2):
            sensors.append(((z[:,i]==a)&(z[:,j]==b)).astype(int)^int(rng.integers(2)))
    rng.shuffle(sensors)
    practice=np.stack(sensors,axis=1)
    i,j,k=rng.permutation(6)[:3]
    a,b,c=z[:,i],z[:,j],z[:,k]
    targets=dict(single=a,relabel=1-a,pair=a^b,three=a^b^c,
                 switch=np.where(a,b,c),majority=((a+b+c)>1).astype(int),
                 unrelated=rng.permutation(a))
    return practice,targets,z


def fit_check(e,X,use,rows,y):
    head=C.fit(X,use,rows)
    prog=C.synthesize(e,X,use,head)
    p=Program.load(prog.dump())
    # All reachable state/action pairs, including cycles. Deploy from
    # the reset state and compare the pre-action output at each state.
    match={0:p.initial}
    queue=[0]
    codes=X[:,use]@(1<<np.arange(len(use)))
    result=np.array(head)[codes]
    for i in queue:
        for token,j in enumerate(e[i]):
            dest,seen=p.step(match[i],token)
            check(result[i]==seen)
            if j not in match:
                match[j]=dest
                queue.append(int(j))
            check(dest==match[j])
    check(len(queue)==len(e))
    return dict(score=float((result==y).mean()),head=head,use=use,nodes=len(p.ops),bytes=len(p.dump()))


def kernel(Y,rows,y):
    # Frozen conventional fit on every past response, including interactions.
    i,a=np.array(rows).T
    X=Y*2.-1
    K=(1+X@X.T/X.shape[1])**2
    pred=K[:,i]@np.linalg.solve(K[i][:,i]+.001*np.eye(len(i)),a*2.-1)
    return float(((pred>0)==y).mean())


def panel(h):
    t0=time.process_time()
    e,u,w,bill=source()
    Y,targets,z=host(h,w)
    t=time.process_time()
    X,report=C.recover(Y)
    alternative=C.unions(Y)
    check(X is not None and alternative is not None)
    alt=C.canonical(alternative)
    report.update(same_basis=bool(np.array_equal(X,alt)),true_basis=bool(np.array_equal(X,C.canonical(z))))
    # Control with shuffled associations, keeping state coverage and all degree counts.
    shuffled=X[np.random.default_rng([h,21]).permutation(len(X))]
    practice=time.process_time()-t
    records=[]
    for j in range(4):
        order=np.random.default_rng([h,j,44]).permutation(len(u)).tolist()
        for kind,y in targets.items():
            start=[(i,int(y[i])) for i in order[:8]]
            probes=C.script(X,start)
            resp=lambda i:int(y[i])
            rows,trace,chosen=C.acquire(X,start,resp)
            other,_,fixed=C.acquire(X,start,resp,probes)
            check(chosen==C.batch(X,rows))
            active16=rows[:]
            def extend(r):
                return r+[(i,resp(i)) for i in order if i not in {x for x,b in r}][:16]
            rows=extend(rows)
            other=extend(other)
            check(len(set(i for i,b in rows))==32)
            arms={}
            for n in (16,32):
                prefix=rows[:n]
                def test(U,use,training=prefix):
                    return fit_check(e,U,use,training,y)
                # Lock alternative architectures at 16, then freshly refit.
                jobs={'live':test(X,chosen),'blind':test(X,fixed,other[:n]),
                      'raw':test(u,C.batch(u,active16)),'shuffled':test(shuffled,C.batch(shuffled,active16)),
                      'union':test(alt,C.batch(alt,active16)),'restart':test(X,C.batch(X,prefix)),
                      'cut':test(X,chosen[1:]),'restore':test(X,chosen)}
                check(jobs['live']==jobs['restore'])
                arms[n]=dict(programs=jobs,kernel=kernel(Y,prefix,y))
            records.append(dict(j=j,kind=kind,rows=rows,log=trace,other=other,arms=arms))
    return dict(h=h,source=bill,words=w,practice=Y.tolist(),map=X.tolist(),edges=e.tolist(),check=report,
        cases=records,training=practice,cpu=time.process_time()-t0,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    with open(sys.argv[2],'x') as f:
        print(json.dumps(panel(int(sys.argv[1])),separators=(',',':')),file=f)
