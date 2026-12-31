"""Independent reconstruction of paid contact-edit practice and cumulative fits."""
from collections import Counter
from ctypes import CDLL,c_int,c_void_p
from hashlib import sha256
import gzip
from itertools import combinations
import json
from pathlib import Path
import sys
import time
import numpy as np

CUTS=(0,1,10,100)
EDGES=[(0,0)]+[a for a in combinations(range(6),2) for _ in (1,2)]
PAIR=np.asarray([(i,j) for i in range(1,31) for j in range(i+1,31) if EDGES[i]!=EDGES[j]],np.int8)
B=np.arange(100)
I=B[:,None]


def ensure(cond,label):
    if not cond:
        raise ValueError(label)


def digest(s):
    if not isinstance(s,bytes):
        s=json.dumps(s,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return sha256(s).hexdigest()


def ashex(state):
    return {k:v.tobytes().hex() for k,v in state.items()}


def read_kernel(path):
    fn=CDLL(str(Path(path).resolve())).evaluate
    fn.argtypes=[c_int]*4+[c_void_p]*4
    fn.restype=None
    def predict(steps,edges,words):
        cases,models,arity=edges.shape
        nw=words.shape[1]
        nt=steps.shape[1]
        ensure(0<cases<=100 and 0<models<=63 and 0<nw<=24 and nt in (1,models),'batch')
        ensure(arity==2 and words.shape==(cases,nw,6) and steps.shape==(cases,nt,6,7),'shape')
        ensure(all(x.dtype==np.int8 for x in (steps,edges,words)),'dtype')
        ensure(steps.min()>=-1 and steps.max()<=1 and edges.min()>=0 and edges.max()<=30,'bounds')
        ensure(words.min()>=0 and words[...,:5].max()<8 and words[...,5].max()<13,'words')
        z=np.empty((cases,models,nw),np.int8)
        args=[np.ascontiguousarray(a) for a in (steps,edges,words,z)]
        fn(cases,models,nw,nt,*(a.ctypes.data for a in args))
        return z
    return predict


def inputs(h,b):
    # Sample in the public order, then simulate all 2,400 observations.
    gen=np.random.default_rng([748213,h,b])
    shifts=np.zeros((100,5,6),np.int8)
    codes=np.empty(100,int)
    kinds=np.empty(100,int)
    x=np.zeros((100,24,6),np.int8)
    x[:,1,5]=9
    for i in B:
        shifts[i,1:]=gen.integers(-1,2,(6,4)).T
        kinds[i]=gen.integers(2,5)
        codes[i]=gen.integers(7)
        for t in range(2,24):
            if b%2 and t<16:
                cmd=gen.integers(1,5)
                x[i,t,:5]=cmd*((gen.integers(1,32)>>np.arange(5))%2)
            else:
                x[i,t,:5]=gen.integers(5,size=5)
            x[i,t,5]=gen.integers(13)
    p=np.arange(0,12,2,dtype=np.int8)
    stopped=False
    for tick in x[...,:5].transpose(2,0,1):
        dest=(p+np.where(stopped,0,shifts[I,tick]))%13
        collide=np.zeros_like(dest,bool)
        for i,j in combinations(range(6),2):
            a=dest[...,i]==dest[...,j]
            collide[...,i]|=a
            collide[...,j]|=a
        p=np.where((kinds[:,None,None]==3)&collide,p,dest)
        stopped=(kinds[:,None,None]==4)&collide&np.logical_not(stopped)
    y=((((p-x[...,5:])%13)<4).sum(-1)+codes[:,None])%7
    ensure(np.all((y[:,0]-y[:,1])%7==1),'opening')
    return x,y.astype(np.int8)


def features(e,p,y):
    # Per candidate exact prefix comparison after independent display refit.
    d=(p.astype(int)-y[:,None])%7
    a=d==0
    a0=a[:,:1]
    hit=a.mean(-1)
    orig=hit[:,:1]
    old=p[:,:1]
    u,v=e.transpose(2,0,1)
    first=p[I,u]
    last=p[I,v]
    gu=hit[I,u]-orig
    gv=hit[I,v]-orig
    kind=np.where(e==0,0,2-(e%2))
    cancel=(kind==1).sum(-1)
    wait=(kind==2).sum(-1)
    length=np.asarray([min(2*(j-i),13-2*(j-i))/6 for i,j in EDGES])[e]
    neighbor=np.array([[int(bool(set(q)&set(r))) for r in EDGES] for q in EDGES],bool)
    shared=neighbor[u,v]&(v>0)
    residual=(p+old-first-last)%7
    shift=hit-orig
    q=np.empty((*hit.shape,39))
    q[...,0]=1
    q[...,1]=orig
    q[...,2]=hit
    q[...,3]=shift
    q[...,4]=np.minimum(d,7-d).mean(-1)
    q[...,5]=(p!=old).mean(-1)
    q[...,6]=(a&~a0).mean(-1)
    q[...,7]=(~a&a0).mean(-1)
    q[...,8]=cancel
    q[...,9]=wait
    q[...,10]=length.sum(-1)
    q[...,11]=(length*(kind==2)).sum(-1)
    q[...,12]=(v>0)&((cancel==2)|(wait==2))
    q[...,13]=shared
    q[...,14]=np.minimum(gu,gv)
    q[...,15]=np.maximum(gu,gv)
    q[...,16]=gu*gv
    q[...,17]=((first!=old)&(last!=old)).mean(-1)
    q[...,18]=((first!=p)&(last!=p)).mean(-1)
    q[...,19]=(residual!=0).mean(-1)
    q[...,20]=shift-gu-gv
    for k in range(3):
        q[...,21+6*k:27+6*k]=q[...,[3,5,10,13,19,20]]*(wait==k)[...,None]
    return q


def propose(kernel,h,b,x,paid):
    gen=np.random.default_rng([674128,h,b])
    candidates=gen.integers(-1,2,size=(100,32,6,7),dtype=np.int8)
    prefix=kernel(candidates,np.zeros((100,32,2),np.int8),x[:,:16])
    pred=(prefix+paid[:,None,:1]-2)%7
    hits=(pred==paid[:,None]).sum(-1)
    idx=hits.argmax(1)
    anchors=candidates[B,idx][:,None]
    e=np.zeros((100,63,2),np.int8)
    e[:,:31,0]=np.arange(31)
    e[:,31:]=PAIR[gen.integers(420,size=(100,32))]
    raw=kernel(anchors,e,x)
    prefix=raw[...,:16]
    residues=(paid[:,None]-prefix)%7
    votes=(residues[...,None]==np.arange(7)).sum(axis=2)
    rot=votes.argmax(-1).astype(np.int8)
    shifted=(raw+rot[...,None])%7
    current=shifted[...,:16]
    f=features(e,current,paid)
    future=shifted[...,16:]
    event=dict(b=b,paid=paid.tobytes().hex(),x=x.tobytes().hex(),
               starts=digest(pred.tobytes()+hits.tobytes()+idx.tobytes()))
    for name,tensor in [('anchors',anchors),('links',e),('feature',f),('shift',rot),
                        ('prefix',current),('forecast',future)]:
        event[name]=digest(tensor.tobytes())
    event['pre']=digest(event)
    return event,e,f,future


def outcomes(forecast,y):
    count=(forecast==y[:,None]).sum(-1)
    return (count-count[:,:1])/8


def compare(expected,actual,label):
    for k,v in expected.items():
        ensure(k in actual and actual[k]==v,f'{label} {k}')


def batch(kernel,h,b,receipt):
    x,y=inputs(h,b)
    log,links,f,future=propose(kernel,h,b,x,y[:,:16])
    compare(log,receipt,f'pre {h} {b}')
    # The lookahead outcomes enter only after checking forecasts.
    later=y[:,16:]
    t=outcomes(future,later)
    s=outcomes(future,later[(B+1)%100])
    log.update(reply=later.tobytes().hex(),credit=digest(t.tobytes()),swap=digest(s.tobytes()))
    compare(log,receipt,f'reward {h} {b}')
    return f,t,s,links,log


def accumulate(state,design,label,shifted):
    for key,start,end in [('single',1,31),('joint',31,63)]:
        a=np.ascontiguousarray(design[:,start:end]).reshape(-1,39)
        obs=np.stack((label[:,start:end],shifted[:,start:end]),axis=-1).reshape(-1,2)
        state[key][:,:39]+=a.T@a
        state[key][:,39:]+=a.T@obs


def solve(state):
    return {k:np.linalg.solve(v[:,:39]+np.eye(39),v[:,39:]) for k,v in state.items()}


def valid(model,test):
    f,t,_,links,_=test
    result={}
    pair=f[:,31:]@model['joint']
    single=(f@model['single'])[...,0]
    u,v=links[:,31:].transpose(2,0,1)
    scores={'learned':pair[...,0],'exchange':pair[...,1],
            'marginal':single[I,u]+single[I,v],'paid':f[:,31:,3]}
    d=t[:,31:]
    for label,q in scores.items():
        top=np.column_stack([np.zeros(100),q.round(decimals=12)]).argmax(1)
        idx=top+30*(top!=0)
        gain=t[B,idx]
        result[label]=dict(count=int(np.count_nonzero(top)),chosen=idx.tolist(),hits=(8*gain).astype(int).tolist(),
                           gain=float(gain.sum()/100),loss=float(np.square(q-d).sum()/d.size))
    return dict(rows=result,ceiling=float(np.maximum(0,d.max(1)).mean()),zero=float((d*d).mean()))


def diagnostics(acc,t,links):
    target=t[:,31:]
    one,two=links[:,31:].transpose(2,0,1)
    g=t[I,one]
    z=t[I,two]
    acc.update(offers=int(target.size),nonadditive=int((target!=g+z).sum()),
               positive=int((target>0).sum()),negative=int((target<0).sum()),
               joint_only=int(((target>0)&(g<=0)&(z<=0)).sum()),
               positive_episodes=int((target.max(1)>0).sum()))


def run_one(root,kernel,h):
    r=json.loads(gzip.decompress((root/f'practice-{h}.json.gz').read_bytes()))
    ensure((r['h'],r['orders'],r['moves'])==(h,242400,1939200),'charges')
    ensure(len(r['events'])==100 and len(r['bills'])==101,'batches')
    all_cost=[r['setup']]+r['bills']
    ensure(all(all(l[k]>=0 for k in ('cpu','wall','kib')) for l in all_cost),'timer signs')
    ensure(r['cost']==dict(cpu=sum(l['cpu'] for l in all_cost),wall=sum(l['wall'] for l in all_cost),
                           kib=max(l['kib'] for l in all_cost)),'cost')
    evaluation=batch(kernel,h,100,r['valid'])
    parent=digest(evaluation[-1])
    s={name:np.zeros((39,41)) for name in ('single','joint')}
    diagnostics_training=Counter()
    stats={}
    for j in range(101):
        log={}
        if j:
            observed=r['events'][j-1]
            f,t,other,links,log=batch(kernel,h,j-1,observed)
            diagnostics(diagnostics_training,t,links)
            accumulate(s,f,t,other)
        theta=solve(s)
        stat=digest(ashex(s))
        params=digest(ashex(theta))
        if j:
            log.update(stat=stat,parameter=params)
            compare(log,observed,f'snapshot {h} {j}')
        assessed={}
        if j in CUTS:
            assessed=valid(theta,evaluation)
            ensure(assessed==r['validation'][str(j)],f'validation {h} {j}')
            ensure(params==r['params'][str(j)],'checkpoint')
            stats[str(j)]={key:sum(val['hits']) for key,val in assessed['rows'].items()}
            stats[str(j)]['best_available']=int(assessed['ceiling']*800+0.5)
        # Recreate the entire checkpoint record only in memory.
        parent=digest(dict(parent=parent,h=h,b=j,state=ashex(s),event=log,
                           stat=stat,parameter=params,validation=assessed,bill=r['bills'][j]))
        if j in (1,10):
            s={key:np.frombuffer(bytes.fromhex(v),dtype='<f8').reshape(39,41).copy()
               for key,v in ashex(s).items()}
    ensure(parent==r['end'],'history seal')
    return dict(end=parent,train=diagnostics_training,valid_hits=stats,cost=r['cost'])


def run(root,kernel):
    out=[]
    total=Counter()
    gain={str(k):Counter() for k in CUTS}
    for h in range(8):
        start=time.process_time()
        a=run_one(root,kernel,h)
        print('history',h,'CPU seconds',time.process_time()-start,file=sys.stderr)
        out.append(a)
        total.update(a['train'])
        for cut,words in a['valid_hits'].items():
            gain[cut].update(words)
    return dict(samples=80800,training=80000,validation=800,orders=8*242400,moves=8*1939200,
                forecasts=80800*63*8,anchors_screened=80800*32,model_states=8*101,
                history=out,observed_train=total,validation_hits_over_6400=gain)


if __name__=='__main__':
    library=sys.argv[1]
    root=Path(sys.argv[2]) if len(sys.argv)>2 else Path('carousel')
    print(json.dumps(run(root,read_kernel(library)),sort_keys=True,separators=(',',':')))
