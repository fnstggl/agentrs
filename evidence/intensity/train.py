"""Checkpoints include optimizer state. Only released weights enter deployment."""
import sys,json,gzip
import numpy as np
from .records import FIRST,CACHE,measure,commit_once,require,digest,canonical,pack,path
from .practice import buy
from .port import price
from .axis import practice
from .learn import model,train,estimate

MODES=('true','shift','repeat')
N=20
RELEASES=(0,100,1000,10000)


def signature(*arrays):
    return digest(b''.join(np.ascontiguousarray(x,dtype='<f8').tobytes() for x in arrays))


def plain(obj):
    return [[a.tolist() for a in row] for row in obj]


def decode(obj):
    return [[np.array(a,float) for a in row] for row in obj]


def step(g,start,src,remember):
    def data():
        x,y=buy(g,start,N)
        f,t,r=practice(x,y)
        return f,t,signature(x,y),signature(f,t,r)
    (f,t,tape,stamp),cost=measure(data)
    if start<100:
        remember[start]=(f,t)
    log={}
    for m in MODES:
        u,v=(f,t) if m=='true' else ((f,np.roll(t,1,axis=0)) if m=='shift' else remember[start%100])
        def update():
            return [train(u,v,*src[m],start//N*2+1+i) for i in range(2)]
        losses,bill=measure(update)
        log[m]=dict(cost=bill,loss=losses,weights=signature(*src[m][0]))
    return dict(start=start,tape=tape,binding=stamp,cost=cost,mode=log)


def folder(g):
    return CACHE/'practice'/str(g)


def frozen(g,n):
    if n==0:
        return {m:model(g)[0] for m in MODES}
    obj=json.loads((folder(g)/f'{n}.json').read_bytes())
    require(obj['n']==n and obj['g']==g,'weight identity')
    return {m:decode(obj['src'][m])[0] for m in MODES}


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
    return dict(g=g,log=o,snapshots=snapshots,bill=price(10000*32))


if __name__=='__main__':
    if sys.argv[1]=='collect':
        commit_once(path('practice'),pack([collect(g) for g in range(FIRST,FIRST+8)]))
    else:
        stop=int(sys.argv[2])
        for i in map(int,sys.argv[1].split(',')):
            require(0<=i<8,'group')
            advance(FIRST+i,stop)
