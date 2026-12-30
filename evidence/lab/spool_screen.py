"""Development host and post-deployment measurement."""
import sys,json
from collections import Counter
from random import Random
from time import process_time_ns
from .worlds.spool import device
from .spool import flatten,prior,generate,rank,interact,refit,batch,compile_graph,fit_all,start
from .stream_verify import _score,_fit
from .stream_crosscheck import count
from .stream_session import randoms
from .graph import Program
from test_stream_edit import trace

def learn(h):
    t=process_time_ns()
    found=[]
    bill=Counter()
    for j in range(16):
        seed=59100000+100*h+j
        b,u,w=device(seed,'practice')
        d=[(x,trace(u,x)) for x in w+randoms('demo/%d'%seed,8,10)]
        z=rank(generate(d,Counter(),str(seed),bill),Counter(),bill)
        if z:found.append(z[0])
    bill['cpu_ns']=process_time_ns()-t
    return prior(found),dict(history=h,memory=found,bill=dict(bill))

def grade(m,d,t):
    g,s=flatten(m)
    l=refit(m,d)
    y=[l[z[0]] for z in s]
    flat=count(g,d,t)
    assert flat[:2]==_score(g,_fit(g,d),t)
    return dict(shared=_score(g,y,t),flat=flat,states=len(g))

def pilot(seed,k,p):
    b,t,w=device(seed,k)
    first=[(x,trace(t,x)) for x in w]
    a=interact(first,lambda w:trace(t,w),p,seed)
    d=a['data']
    z=batch(d,p,str(seed))
    scores={}
    for name,m in [('live',a['winner']),('batch',z[0])]:
        scores[name]=grade(m,d,t)
        prog=Program.load(compile_graph(m,refit(m,d)))
        if a['finalists'] and name=='live':
            assert fit_all(m,d,start(d)[0])
            assert all(prog.run(list(x)+[0])==list(y) for x,y in d)
    return dict(seed=seed,kind=k,live=a,batch=z,scores=scores)
if __name__=='__main__':
    p,u=learn(833)
    print(json.dumps(u),flush=True)
    for j in range(5):
        for k in ('short','long','splice','keep','relabel'):
            print(json.dumps(pilot(59900000+j,k,p),separators=(',',':')),flush=True)
