"""Only issued training scripts and reports enter the forecast update."""
import sys,json
import numpy as np
from .records import CACHE,measure,commit_once,require,digest,canonical,pack,path
from . import practice,forecast
from intensity.train import plain,decode,signature

FIRST=0
MODES=('true','shift','repeat','blind')
N=50
RELEASES=(0,100,1000,10000)


def step(g,start,src,remember):
    def support():
        x=practice.orders(g,start,N)
        y=practice.reply(g,start,x,0)
        keys=practice.pairs(g,start,N)
        f=forecast.features(x,y,keys,20)
        blind=forecast.features(x,np.zeros_like(y),keys,20)
        return x,y,keys,f,blind
    (x,y,keys,f,blind),cost=measure(support)
    def predict():
        return {m:forecast.forward((blind if m=='blind' else f).reshape(-1,80),s[0])[2]
                for m,s in src.items()}
    before,fc=measure(predict)
    pred={m:signature(q) for m,q in before.items()}
    def settle():
        offered=practice.probes(keys)
        reports=practice.reply(g,start,offered,1)
        likelihood=forecast.likelihood(y,reports)
        return likelihood,signature(offered,reports)
    (w,answers),fee=measure(settle)
    if start<100:
        remember[start]=(f,w)
    log={}
    for m in MODES:
        v,t=(blind if m=='blind' else f,w)
        if m=='repeat':
            v,t=remember[start%100]
        if m=='shift':
            t=np.roll(w,1,axis=0)
        def update():
            return [forecast.update(v.reshape(-1,80),t.reshape(-1,4),src[m],start//N*2+1+j)
                    for j in range(2)]
        values,bill=measure(update)
        pred_loss=-float(np.log((before[m]*w.reshape(-1,4)).sum(1)).mean())
        log[m]=dict(cost=bill,loss=values,predictive=pred_loss,weights=signature(*src[m][0]))
    return dict(start=start,support=signature(x,y,keys),features=signature(f,blind),
                before=pred,probes=answers,mass=signature(w),cost=cost,fc=fc,fee=fee,mode=log)


def price():
    # Practice batches alternate 16 and 32 orders of width 18.
    main=10000*24
    probes=10000*20*23
    return dict(devices=10000,initial_orders=main,paired_orders=probes,
                replies=main*18+probes*3,moves=main*20+probes*5)


def folder(g):
    return CACHE/'practice'/str(g)


def frozen(g,n):
    if n==0:
        return {m:forecast.start(g)[0] for m in MODES}
    obj=json.loads((folder(g)/f'{n}.json').read_bytes())
    require(obj['n']==n and obj['g']==g,'weight identity')
    return {m:decode(obj['src'][m])[0] for m in MODES}


def advance(g,stop=10000,root=None):
    target=folder(g) if root is None else root
    target.mkdir(parents=True,exist_ok=True)
    src={m:forecast.start(g) for m in MODES}
    remember={}
    prev=None
    for n in range(100,stop+1,100):
        p=target/f'{n}.json'
        if p.exists():
            out=json.loads(p.read_bytes())
            require((out['g'],out['n'],out['prev'])==(g,n,prev),'bad resume')
            src={m:decode(out['src'][m]) for m in MODES}
            if n==100 and stop>100:
                a=target/'first.npz'
                with np.load(a,allow_pickle=False) as panel:
                    for j in range(0,100,N):
                        u,v=panel[f'x{j}'],panel[f'y{j}']
                        require(signature(u,v)==out['remember'][str(j)],'repetition')
                        remember[j]=(u,v)
        else:
            logs=[step(g,j,src,remember) for j in range(n-100,n,N)]
            out=dict(g=g,n=n,prev=prev,logs=logs,src={m:plain(src[m]) for m in MODES})
            if n==100:
                import io
                out['remember']={j:signature(u,v) for j,(u,v) in remember.items()}
                f=io.BytesIO()
                np.savez(f,**{key+str(j):v for j,pair in remember.items() for key,v in zip('xy',pair)})
                commit_once(target/'first.npz',f.getvalue())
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
    return dict(g=g,log=o,snapshots=snapshots,bill=price())


if __name__=='__main__':
    if sys.argv[1]=='collect':
        commit_once(path('practice'),pack([collect(g) for g in range(FIRST,FIRST+8)]))
    else:
        stop=int(sys.argv[2])
        for i in map(int,sys.argv[1].split(',')):
            require(0<=i<8,'group')
            advance(FIRST+i,stop)
