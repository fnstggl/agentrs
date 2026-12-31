"""Fit joint survival. Save a prediction before collecting the payoff panel."""
import sys,json
import numpy as np
from .records import FIRST,CACHE,measure,commit_once,require,digest,canonical,pack,path
from .effects import model,train,predict
from .strip import settle,context
from intensity.train import plain,decode,signature

MODES=('true','shift','repeat')
N=20
RELEASES=(0,100,1000)


def step(g,start,src,remember):
    (f,support,fhash,d,i,j,h),cost=measure(context,g,start,N)
    before,fc=measure(lambda:signature(*predict(f,src['true'][0])))
    (t,tape,stamp,witness),bill=measure(settle,g,start,N,d,i,j,h)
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
    return dict(start=start,d=d,support=support,inputs=fhash,terminal=witness,tape=tape,binding=stamp,cost=cost,forecast=before,fc=fc,
                settle=bill,mode=log)


def folder(g):
    return CACHE/'deletion'/str(g)


def frozen(g,n):
    if n==0:
        return {m:model(g)[0] for m in MODES}
    obj=json.loads((folder(g)/f'{n}.json').read_bytes())
    require(obj['n']==n and obj['g']==g,'weight identity')
    return {m:decode(obj['src'][m])[0] for m in MODES}


def save_pairs(remember):
    return {j:[[v.tolist() for v in t] for t in pair] for j,pair in remember.items()}


def advance(g,stop=1000,root=None):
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
    for n in range(100,1001,100):
        v=json.loads((folder(g)/f'{n}.json').read_bytes())
        o.extend(v['logs'])
    require([z['start'] for z in o]==list(range(0,1000,N)),'missing steps')
    snapshots={n:{m:signature(*w) for m,w in frozen(g,n).items()} for n in RELEASES}
    orders=sum(N*(1+2*z['d']) for z in o)
    return dict(g=g,log=o,snapshots=snapshots,orders=orders,moves=orders*26,
                replies=orders*8,bits=orders*240,replayed=16000)


if __name__=='__main__':
    if sys.argv[1]=='collect':
        if path('deletion').exists():
            import gzip
            require(gzip.decompress(path('deletion').read_bytes())==canonical(
                [collect(g) for g in range(FIRST,FIRST+8)]),'practice changed')
        else:
            commit_once(path('deletion'),pack([collect(g) for g in range(FIRST,FIRST+8)]))
    else:
        stop=int(sys.argv[2])
        for i in map(int,sys.argv[1].split(',')):
            require(0<=i<8,'group')
            advance(FIRST+i,stop)
