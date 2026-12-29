"""Does changing which evidence we buy improve unrelated recipient fits?"""
import json
import sys
import time
import numpy as np
import torch
from compose_study import A,B,C,r,make,history,memory,law,paired,task,switched,conventional
from swm2.v3gpu import conventions as CV, probe as P


def practice(seed,g,method,i,budget=8):
    # A new anonymous two-input measurement in a four-dimensional context.
    # Replay gets only old rows from the same initial training tasks.
    if method=='replay':
        x,y,_=task(seed+100+i*2,g,4,2,32)
        x,y=x[:24],y[:24]
    else:
        x,y,_=task(seed+400+i,g,4,2,1040)
    seen=set()
    def observe(k):
        if k in seen or not 0<=k<len(x)-16:
            raise ValueError('invalid purchase')
        seen.add(k)
        return y[16+k]
    return A.Host(x[:16],y[:16],x[16:],observe)


def path(seed,g,prior,method,n,forced=None,corrupt=False):
    start=time.process_time()
    mem=prior
    log=[]
    checkpoints=[]
    for i in range(n):
        h=practice(seed,g,method,i)
        if corrupt:
            h.reveal=practice(seed+10000000,g,method,i).reveal
        policy=P.Probe(method,() if forced is None else tuple(forced[i]))
        mem,tr,info=r.E.research_episode(mem,h,8,None,policy=policy)
        assert len(h.y)==24
        log.append(dict(**info,ids=[s['row'] for s in tr],trace=tr if i==0 else []))
        checkpoints.append(mem.export())
    return checkpoints,log,time.process_time()-start


def measure(seed,i,n,m):
    t=time.process_time()
    rng=np.random.default_rng(seed+400)
    f=law(rng,[0,2,3][i%3])
    g=switched(rng,False)
    old=memory(seed,f)[0]
    op,_,_,info=memory(seed+100,g)
    if not isinstance(op,B.Piece):
        raise ValueError('initial representation did not yield a conditional')
    train=time.process_time()-t
    mem=P.start(op,seed+345)
    banks={'initial':op,'sharp':mem.export()}
    logs={}
    for name in ['adaptive','random','replay','nearest','open','cross','restore']:
        force=[z['ids'] for z in logs['adaptive']['tasks']] if name in ('cross','restore') else None
        items,log,sec=path(seed,g,mem,'adaptive' if force else name,n,force,name=='cross')
        logs[name]=dict(seconds=sec,tasks=log)
        if name=='restore':
            torch.testing.assert_close(items[-1].weights,banks['adaptive'].weights,rtol=0,atol=0)
        else:
            banks[name]=items[-1]
            if name=='adaptive':
                banks['after_one']=items[0]
    X,Y=history(seed+100,g)
    t2=time.process_time()
    for key in ('initial','adaptive','random','open','replay','nearest','cross'):
        banks['cal_'+key]=P.calibrate(banks[key],X,Y)
    cal=time.process_time()-t2
    banks={key:value for key,value in banks.items()
           if key.startswith('cal_') or key in ('initial','adaptive','after_one')}
    rows=[]
    for j,case in enumerate(('compose','switch','old')):
        for k in range(m if case!='old' else 1):
            ident=seed+600+j*50+k
            x,y,_=make(ident,f,g,case)
            # Common random support. No dependence on any policy's purchases.
            # The queries are distinct and remain judge-only.
            mse={key:[] for key in [*banks,'kernel']}
            for count in (8,16,32):
                h=A.Host(x[:count],y[:count],x[:0],None)
                for name,b in banks.items():
                    pool=(old,b)
                    art,_,_=r.E.research_episode(pool,h,0,None,policy=CV.conventions(pool))
                    out=r.E.deploy(art,h,None,None,x[56:])
                    mse[name].append(round(float((out-y[56:]).square().mean()),7))
                out=conventional(h.X,h.y,x[56:])
                mse['kernel'].append(round(float((out-y[56:]).square().mean()),7))
            rows.append(dict(seed=ident,case=case,mse=mse))
    return dict(seed=seed,idx=i,training=train,cal=cal,init=info,logs=logs,rows=rows,cpu=time.process_time()-t)


if __name__=='__main__':
    origin,n,m=map(int,sys.argv[1:4])
    for i in map(int,sys.argv[4:]):
        d=measure(origin+2000*i,i,n,m)
        print(json.dumps(d,separators=(',',':'),allow_nan=False),flush=True)
