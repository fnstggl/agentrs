"""Predict which dependencies help on later paid scripts using observed replies."""
import io
import json
import sys
import numpy as np
from .records import CACHE,commit_once,digest,require,measure,canonical,path,pack
from . import partial,practice
from intensity.train import signature

N=50
RIDGE=.05


def predict(h,start):
    g=10000+h
    x=practice.orders(g,start,N)
    y=practice.reply(g,start,x,0)
    u=np.random.default_rng([89234,h,start]).integers(20,size=(N,32,18))
    design=[]
    before=[]
    offers=[]
    for i,(a,b,words) in enumerate(zip(x,y,u,strict=True)):
        spec,paid=partial.candidate(a,b,931241+1000*h+start+i)
        bank=partial.evaluate(spec,a)
        f,loss=partial.features(spec[0],bank,b)
        require(round(loss[-1]*a.size)==paid,'proposal loss')
        offers.append([spec,paid])
        design.append(f)
        before.append(partial.evaluate(spec,words)^int(b[:2].mean()>.5))
    out=np.stack(before)
    design=np.stack(design)
    log=dict(h=h,start=start,n=x.shape[1],support=signature(x,y),offers=offers,
             trials=N*2048,features=signature(design),actions=signature(u),
             forecasts=digest(out.tobytes()))
    return u,design,out,log


def step(h,start,folder):
    (u,f,out,log),charge=measure(predict,h,start)
    commit_once(folder/f'{start}-before.json',canonical(log))
    def settle():
        reports=practice.reply(10000+h,start,u,1)
        err=(reports[:,None]!=out).mean((2,3))
        credit=err[:,:1]-err
        return credit,signature(reports)
    (credit,bits),fee=measure(settle)
    return f,credit,dict(log,charge=charge,fee=fee,answers=bits,credit=signature(credit))


def update(f,t):
    X=f.reshape(-1,f.shape[-1])
    Y=np.stack([t.ravel(),np.roll(t,1,axis=1).ravel()],1)
    return np.linalg.solve(X.T@X+RIDGE*np.eye(X.shape[1]),X.T@Y)


def folder(h):
    return CACHE/'gate-train'/str(h)


def advance(h,stop=1000,root=None):
    require(0<=h<8 and stop in range(50,1001,50),'practice')
    dst=folder(h) if root is None else root
    dst.mkdir(exist_ok=True,parents=True)
    fs,ts,logs,snapshots=[],[],[],{}
    prev=None
    for start in range(0,stop,N):
        p=dst/f'{start}.npz'
        if not p.exists():
            f,t,log=step(h,start,dst)
            buf=io.BytesIO()
            np.savez(buf,f=f,t=t,log=canonical(dict(log,prev=prev)))
            commit_once(p,buf.getvalue())
        with np.load(p,allow_pickle=False) as panel:
            f,t=panel['f'],panel['t']
            log=json.loads(panel['log'].item())
        require((log['h'],log['start'],log['prev'])==(h,start,prev) and
                signature(f)==log['features'] and signature(t)==log['credit'],'restart')
        prev=digest(p.read_bytes())
        fs.append(f)
        ts.append(t)
        logs.append(log)
        n=start+N
        if n in (100,1000):
            z=dst/f'fit-{n}.json'
            if not z.exists():
                w,c=measure(update,np.stack(fs),np.stack(ts))
                commit_once(z,canonical(dict(weights=w.tolist(),cost=c,data=prev)))
            result=json.loads(z.read_bytes())
            require(result['data']==prev,'stale fit')
            w=np.array(result['weights'])
            snapshots[n]=dict(weights=signature(w),cost=result['cost'])
    return dict(h=h,logs=logs,snapshots=snapshots,ridge=RIDGE,
                moves=N*20*sum(v['n']+32 for v in logs))


def prior(h,n=1000):
    import gzip
    log=json.loads(gzip.decompress(path('gate-practice').read_bytes()))[h]
    w=np.array(json.loads((folder(h)/f'fit-{n}.json').read_bytes())['weights'])
    require(log['h']==h and signature(w)==log['snapshots'][str(n)]['weights'],'practice identity')
    return w


if __name__=='__main__':
    if sys.argv[1]=='collect':
        commit_once(path('gate-practice'),pack([advance(h) for h in range(8)]))
    else:
        for h in map(int,sys.argv[1].split(',')):
            run=advance(h,int(sys.argv[2]))
            print(h,run['moves'],run['snapshots'],flush=True)
