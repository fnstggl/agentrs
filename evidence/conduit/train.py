"""Paired credit learning. Save a prediction before collecting the payoff panel."""
import sys,json
import numpy as np
from .records import FIRST,CACHE,measure,commit_once,require,digest,canonical,pack,path
from .effects import model,train,predict,draw_pairs,evidence,offers,targets
from .practice import support,payoff
from intensity.train import plain,decode,signature

MODES=('true','shift','repeat')
N=20
RELEASES=(0,100,1000,10000)


def step(g,start,src,remember):
    def observe():
        x,y,d=support(g,start,N)
        i,j=draw_pairs(g,start,N,d)
        f=offers(evidence(x,y,d),i,j)
        return x,y,d,i,j,f
    (x,y,d,i,j,f),cost=measure(observe)
    before,fc=measure(lambda:signature(*predict(f,src['true'][0])))
    def settle():
        u,v=payoff(g,start,N)
        t=targets(u,v,d,i,j,y[:,:1,:1])
        return t,signature(x,y,u,v),signature(i,j,*f,*t)
    (t,tape,stamp),bill=measure(settle)
    if start<100:
        remember[start]=(f,t)
    log={}
    for m in MODES:
        a,b=(f,t) if m=='true' else ((f,tuple(np.roll(z,1,axis=0) for z in t))
                                    if m=='shift' else remember[start%100])
        def update():
            return [train(a,b,*src[m],start//N*2+1+k) for k in range(2)]
        losses,fee=measure(update)
        log[m]=dict(cost=fee,loss=losses,weights=signature(*src[m][0]))
    return dict(start=start,d=d,tape=tape,binding=stamp,cost=cost,forecast=before,fc=fc,
                settle=bill,mode=log)


def folder(g):
    return CACHE/'practice'/str(g)


def frozen(g,n):
    if n==0:
        return {m:model(g)[0] for m in MODES}
    obj=json.loads((folder(g)/f'{n}.json').read_bytes())
    require(obj['n']==n and obj['g']==g,'weight identity')
    return {m:decode(obj['src'][m])[0] for m in MODES}


def save_pairs(remember):
    return {j:[[v.tolist() for v in t] for t in pair] for j,pair in remember.items()}


def advance(g,stop=10000,root=None):
    target=folder(g) if root is None else root
    target.mkdir(parents=True,exist_ok=True)
    src={m:model(g) for m in MODES}
    remember={}
    prev=None
    for n in range(100,stop+1,100):
        p=target/f'{n}.json'
        if p.exists():
            out=json.loads(p.read_bytes())
            require((out['g'],out['n'],out['prev'])==(g,n,prev),'bad resume')
            src={m:decode(out['src'][m]) for m in MODES}
            if n==100 and stop>100:
                remember={int(j):tuple(tuple(np.asarray(v) for v in t) for t in pair)
                          for j,pair in out['memory'].items()}
        else:
            logs=[step(g,j,src,remember) for j in range(n-100,n,N)]
            out=dict(g=g,n=n,prev=prev,logs=logs,src={m:plain(src[m]) for m in MODES})
            if n==100:
                out['memory']=save_pairs(remember)
            commit_once(p,canonical(out))
        prev=digest(p.read_bytes())
        if n in RELEASES:
            print(g,n,prev[:12],flush=True)
    return src


def collect(g):
    o=[]
    for n in range(100,10001,100):
        v=json.loads((folder(g)/f'{n}.json').read_bytes())
        o.extend(v['logs'])
    require([z['start'] for z in o]==list(range(0,10000,N)),'missing steps')
    snapshots={n:{m:signature(*w) for m,w in frozen(g,n).items()} for n in RELEASES}
    return dict(g=g,log=o,snapshots=snapshots,orders=800000,moves=20800000,
                replies=6400000,bits=192000000)


if __name__=='__main__':
    if sys.argv[1]=='collect':
        if path('practice').exists():
            import gzip
            require(gzip.decompress(path('practice').read_bytes())==canonical(
                [collect(g) for g in range(FIRST,FIRST+8)]),'practice changed')
        else:
            commit_once(path('practice'),pack([collect(g) for g in range(FIRST,FIRST+8)]))
    else:
        stop=int(sys.argv[2])
        for i in map(int,sys.argv[1].split(',')):
            require(0<=i<8,'group')
            advance(FIRST+i,stop)
