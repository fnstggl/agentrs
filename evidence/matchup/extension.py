"""Paired conditional comparison. Real later response bits never enter this test."""
from collections import Counter
from math import log,sqrt
from pathlib import Path
import json
import resource
import sys
from time import process_time,monotonic

import numpy as np
from lab.graph import check
from work.route import canonical,commit_once,digest
from .archive import read
from .compile import encode
from .duo_inverse import draw
from .features import matrix,weights
from .project import LIMIT,WIDTH,build,quantize

N=M=8192
ROOT=Path(__file__).parent
TMP=ROOT/'.cache'
PANELS=('pilot','rivals')


def sample(label,h):
    rows=[]
    for row in read(label,h):
        if row['kind'] in ('keep','recode'):
            continue
        path=row['paths']['active'] if label=='pilot' else row
        paid=path['paid']
        rows.append((paid[:16],[z[:2] for z in paid[16:]]))
    return sorted(rows,key=canonical)


def hash_array(x):
    return digest(np.ascontiguousarray(x).tobytes())


def seed(rows,tag):
    return int(digest(canonical(['future-ordinal-1',tag,rows]))[:16],16)


def support(rows,tag,n):
    pool,info=draw(rows,size=n,seed=seed(rows,tag),shortcut=False)
    check(len(pool)==n and not info['flip'])
    w=np.stack([weights(g) for g in pool])
    a,x=matrix([z[:2] for z in rows])
    check(((a+w@x.T>=0)==[y for u,v,y in rows]).all())
    return w,info


def train(prior,questions):
    a,x=matrix(questions)
    y=(a+prior@x.T>=0).astype(float)
    center=y.mean(0)
    avg=prior.mean(0)
    delta=y-center
    cov=delta.T@delta/len(y)+np.eye(len(questions))*.001
    gain=np.linalg.solve(cov,delta.T@(prior-avg)/len(y))
    return gain,center,avg


def coefficients(fit,answers):
    gain,center,avg=fit
    w=avg+(answers-center)@gain
    # Apply project.quantize to every possible emitted row in a batch.
    norm=80.5+10*np.abs(w).sum(1)
    scale=np.minimum(16384,((LIMIT-5*WIDTH-1)/norm).astype(np.int64))
    edge=np.rint(w*scale[:,None]).astype(np.int64)
    bias=np.rint(.5*scale).astype(np.int64)
    check(np.min(scale)>0 and np.max(80*scale+10*np.abs(edge).sum(1)+bias)<=LIMIT)
    for i in [0,len(w)//2,len(w)-1]:
        check(quantize(w[i])==dict(base=int(scale[i]),edges=edge[i].tolist(),bias=int(bias[i])))
    return np.column_stack([scale,edge,bias])


def compare(worlds,rule,queries):
    a,x=matrix(queries)
    design=np.column_stack([a,x,np.ones(len(x))]).astype('f')
    # All integer terms and absolute intermediate sums fit in exact float32.
    theta=worlds.astype('f')
    decision=rule.astype('f')
    errors=minor=0
    for j in range(0,len(design),512):
        t=design[j:j+512]
        yes=theta@t[:,1:-1].T+t[:,0]>=0
        vote=yes.sum(0)
        minor+=int(np.minimum(vote,len(worlds)-vote).sum())
        errors+=int(((decision@t.T>=0)!=yes).sum())
    for i in [0,len(worlds)//2,len(worlds)-1]:
        spec=dict(base=int(rule[i,0]),edges=rule[i,1:-1].tolist(),bias=int(rule[i,-1]))
        vm=build(spec)
        for j in [0,len(queries)//2,len(queries)-1]:
            check(vm.run(encode(*queries[j].tolist()))[-1]==int(rule[i]@design[j]>=0))
    return minor,errors


def case(rows,later,n=N,m=M):
    start,wall=process_time(),monotonic()
    prior,stats=support(rows,'fit',n)
    fit=train(prior,later)
    training=process_time()-start
    worlds,test=support(rows,'world',n)
    check(test['direct']==stats['direct'] and test['delayed']==stats['delayed'])
    a,x=matrix(later)
    answers=a+worlds@x.T>=0
    values=coefficients(fit,answers)
    queries=np.random.default_rng(seed(rows,'questions')).integers(256,size=(m,2,10),dtype=np.int16)
    minor,loss=compare(worlds,values,queries)
    return dict(prefix=digest(canonical(rows)),design=digest(canonical(later)),n=n,m=m,
                fit=stats,world=test,inputs=hash_array(queries),predictions=hash_array(answers),
                coefficients=hash_array(values),regression=list(map(hash_array,fit)),
                minority=minor,error=loss,train_cpu=training,cpu=process_time()-start,
                wall=monotonic()-wall,peak=resource.getrusage(0).ru_maxrss)


def report(label,data):
    k=len(data)
    check(k==(16 if label=='pilot' else 64))
    # Exact transcript collisions reuse every random stream. Preserve all
    # registered rows and add their influences before squaring.
    counts=Counter(r['prefix'] for r in data)
    blocks=k*k/sum(m*m for m in counts.values())
    check(len({(r['prefix'],r['design']) for r in data})==len(counts))
    for key in counts:
        check(len({(r['minority'],r['error'],r['coefficients']) for r in data if r['prefix']==key})==1)
    check(all(r['n']==N and r['m']==M for r in data))
    low=sum(r['minority'] for r in data)/(N*M*k)
    cold=sum(r['error'] for r in data)/(N*M*k)
    radius=sqrt((4/N+2.25/M)*log(80)/(2*blocks))
    gap=low-cold
    return dict(label=label,count=k,distinct=len(counts),effective=blocks,minority=low,cold=cold,
        gain=[gap,gap-radius,gap+radius+1/(2*sqrt(N))],old=sum(r['fit']['old'] for r in data),
        cpu=sum(r['cpu'] for r in data),rows=data)


def main(args):
    if args==['report']:
        result=[]
        for label in PANELS:
            rows=[]
            for h in range(8):
                rows.extend(json.loads((TMP/f'future-{label}-{h}.json').read_bytes()))
            result.append(report(label,rows))
        commit_once(ROOT/'extension.json',canonical(result)+b'\n')
        return
    for h in map(int,args):
        check(0<=h<8)
        for label in PANELS:
            p=TMP/f'future-{label}-{h}.json'
            if not p.exists():
                data=[case(a,b) for a,b in sample(label,h)]
                commit_once(p,canonical(data))
            data=json.loads(p.read_bytes())
            check([d['prefix'] for d in data]==[digest(canonical(a)) for a,b in sample(label,h)])
            print(h,label,round(sum(d['cpu'] for d in data),2),flush=True)


if __name__=='__main__':
    main(sys.argv[1:])
