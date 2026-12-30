from .host import *
from .expert import monoid,bind,graphs,ALPH,predict_all
from .merge import evidence
from lab.merge_transducer import learn,predict
from lab.constrained_merge import compact
from time import process_time_ns as clock
from collections import Counter
from itertools import product
import json

def witness(base,f):
    # Same old state and two observable completions. Count diagnostic
    # queries separately and never give these measurements to the learner.
    count=0
    observed={}
    for n in range(1,5):
        for w in product(range(A),repeat=n):
            p=w[:-1]
            i=0
            for x in p:i=base[i][x][1]
            key=(i,w[-1])
            reply=f(w)[-1]
            count+=1
            if key in observed and observed[key][1]!=reply:
                return [observed[key][0],w],count
            observed[key]=(w,reply)
    return None,count

def score(g,W,Y):
    q=[tuple(predict(g,w)) for w in W]
    return dict(whole=sum(x==y for x,y in zip(q,Y)),final=sum(x[-1]==y[-1] for x,y in zip(q,Y)),
                correct=sum(i==j for q1,y in zip(q,Y) for i,j in zip(q1,y)),size=len(g))

def fast(data,old,schemas):
    t=clock()
    for z in (0,1):
        h=[[(y^z,j) for y,j in row] for row in old]
        if all(predict(h,w)==list(y) for w,y in data):
            return h,dict(elapsed=clock()-t,prior=True)
    winners=[]
    bill=Counter()
    for model in schemas.values():
        options,cost=bind(model,data,old)
        winners+=options
        bill.update(cost)
    if not winners:return None,dict(elapsed=clock()-t,work=bill,survivors=0)
    _,g=next(graphs([max(winners,key=lambda v:v[0])]))
    return g,dict(elapsed=clock()-t,work=bill,survivors=len(winners))

def row(seed,kind,schemas):
    f=service(seed,kind)
    old=prior(seed)
    data=[(w,list(f(w))) for w in samples(seed)]
    records={}
    for n in (16,32):
        d=data[:n]
        out={}
        for name,call in [('merge',lambda:learn(d,A)),('evidence',lambda:evidence(d,A)),
                          ('bounded',lambda:compact(d,A,12,500))]:
            start=clock()
            g,cost=call()
            out[name]=dict(graph=g,work=cost,elapsed=clock()-start)
        g,stats=fast(d,old,schemas)
        out['library']=dict(graph=g,**stats)
        records[n]=out
    # Evaluate after lock.
    W=goals(seed)
    Y=[f(w) for w in W]
    for n,r in records.items():
        for name,v in r.items():
            g=v['graph']
            if g is not None:
                assert all(predict(g,w)==y for w,y in data[:n])
            v['score']=score(g or r['merge']['graph'],W,Y)
    probe,cost=witness(old,f)
    return dict(seed=seed,kind=kind,records=records,paid=data,ones=sum(sum(y) for y in Y),
                witness=probe,witness_calls=cost,old=score(old,W,Y))
if __name__=='__main__':
    t=clock()
    schemas={k:monoid(k) for k in KINDS[:2]}
    bill=clock()-t
    check={}
    for k,m in schemas.items():
        texts=[''.join(w) for w in product(ALPH,repeat=5)]
        actual=[read(k,'x'+w) for w in texts]
        assert list(predict_all(m,texts))==actual
        check[k]=[m['calls'],len(m['Y']),len(m['T']),len(texts)]
    print(json.dumps(dict(compile_ns=bill,checks=check)),flush=True)
    for seed in range(101,109):
        for k in KINDS:
            print(json.dumps(row(seed,k,schemas),separators=(',',':')),flush=True)
