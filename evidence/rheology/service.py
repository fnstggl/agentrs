"""Cumulative service workload including compilation, VM execution and calibration."""
from time import process_time_ns,monotonic_ns
from random import Random
import json
import resource
import sys
import numpy as np
import torch
from lab.path_baseline import normalize,fit,fit_sparse,admissible
from lab.path_memory import compile_graph,encode,design,STATIC
from lab.path_conditional import compress
from lab.graph import check
from work.route import canonical,commit_once,digest
from .challenge import archive,records
from .child import grade
from .host import goals,reading,system,GROUPS,KINDS
from .pilot import TMP
from .teach import load

METHODS=('retained','memo','remove','fresh','sufficient','separate')
STREAMS={'multi':(4,8,16,32),'final':(32,)}


def fresh_rows(part):
    return design([w for w,_ in part])


def update_gram(prev,x,old):
    z=x[:,:STATIC]
    new=z[old:]
    cross=z[:old]@new.T
    return np.block([[prev,cross],[cross.T,new@new.T]])


def ridge(x,y,gram):
    if admissible(x,y)=='static':
        return [(STATIC,1.)]
    theta=np.linalg.solve(gram+.01*np.eye(len(y)),y)
    coef=x[:,:STATIC].T@theta
    ids=np.argsort(-coef,kind='stable')[:16]
    return fit_sparse(x,y,ids,reg=.001)


def recurrent(net,x,y,old,state):
    a=torch.tensor(x[None,:,:STATIC],dtype=torch.float32)
    z=torch.tensor(y[None],dtype=torch.float32)
    events=net.event(net.events(a[:,old:],z[:,old:]))
    state=net.encoder(events,state)[1]
    token=net.summary(state[-1])
    u,du=net.update(a[:,:,:468],z,token)
    v,dv=net.update(a[:,:,468:],z,token)
    w=torch.sigmoid(net.mix(torch.cat([state[-1],du,dv],-1)))
    p=torch.cat([w*u,(1-w)*v],1)[0].double().numpy()
    return np.r_[p/p.sum(),0.],state


@torch.inference_mode()
def service(h,requests,mode):
    tic,tock=process_time_ns(),monotonic_ns()
    x=np.empty((0,569))
    gram=np.empty((0,0))
    state=None
    memo={}
    old=0
    words=events=0
    net=load(h) if mode not in ('sufficient','separate') else None
    model_bytes=sum(p.numel()*p.element_size() for p in net.parameters()) if net else 0
    load_ns=process_time_ns()-tic
    outputs=[]
    for prefix,tests in requests:
        n=len(prefix)
        extra=fresh_rows(prefix[old:] if mode!='fresh' else prefix)
        words+=extra.size
        x=extra if mode=='fresh' else np.vstack([x,extra])
        y=normalize(prefix)
        if mode=='sufficient':
            gram=update_gram(gram,x,old)
            spec=ridge(x,y,gram)
            words+=49*n
        elif mode=='separate':
            spec=fit(x,y,'separate')
            words+=4*49*n
        else:
            if mode=='memo':
                key=canonical(prefix[:old])
                cached=memo.get(key)
                p,updated=recurrent(net,x,y,old if cached is not None else 0,cached)
                events+=n-old if cached is not None else n
                memo={canonical(prefix):updated}
            elif mode=='retained':
                p,state=recurrent(net,x,y,old,state)
                events+=n-old
            else:
                p=net.infer(x,y)
                events+=n
            spec=compress(x,y,p)
            words+=128*569+52*(n+128)
        old=n
        raw=compile_graph(spec)
        paid=[[encode(w),v] for w,v in prefix]
        solve_ns=process_time_ns()-tic
        result=grade(raw,paid,list(map(encode,tests)))
        # Measure the retained numerical state, excluding the shared model
        # and solver temporaries. Include request and response encoding.
        cache=(x.nbytes if mode!='fresh' else 0)+gram.nbytes
        if state is not None:
            cache+=state.numel()*state.element_size()
        cache+=sum(len(key)+v.numel()*v.element_size() for key,v in memo.items())
        used=len(raw.encode())+len(canonical(result))
        cpu=process_time_ns()-tic
        outputs.append(dict(n=n,cpu=cpu,wall=monotonic_ns()-tock,solve=solve_ns,words=words,events=events,
            stored=cache,encoded=used,paid=digest(canonical(paid)),output=result,
            missed=cpu>2000000000 or cache>1000000 or words>10000000))
    return dict(load=load_ns,prior=model_bytes,output=outputs)


def run_one(r):
    h,k=r['group'],r['kind']
    law=system(h,k)
    held=goals(1200000+h)
    batches={n:held[8*j:8*j+8]+held[64+8*j:72+8*j] for j,n in enumerate(STREAMS['multi'])}
    runs={}
    for name,points in STREAMS.items():
        order=list(METHODS)
        Random(84122+h*4+KINDS.index(k)).shuffle(order)
        block={}
        for method in order:
            # Generator yields only the prefix at a real request.
            stream=((r['paid'][:n],batches[n]) for n in points)
            report=service(h,stream,method)
            for row in report['output']:
                labels=[reading(law,w) for w in batches[row['n']]]
                row['correct']=0 if row['missed'] else sum(abs(y-p)<=20
                                     for y,p in zip(labels,row['output'][3],strict=True))
            block[method]=report
        for a,b in [('retained','memo'),('remove','fresh')]:
            for left,right in zip(block[a]['output'],block[b]['output'],strict=True):
                check(left['output']==right['output'])
        runs[name]=dict(order=order,block=block)
    return dict(group=h,kind=k,paid=digest(canonical(r['paid'])),runs=runs,
             peak=resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    out=[]
    for r in records('study-live'):
        h,k=r['group'],r['kind']
        f=TMP/f'service-{h}-{k}.json'
        if not f.exists():
            commit_once(f,canonical(run_one(r)))
        result=json.loads(f.read_bytes())
        check((h,k)==(result['group'],result['kind']))
        out.append(result)
        print(h,k,flush=True)
    archive('service',out)
