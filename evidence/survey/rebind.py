"""Transfer four selectors only. No donor surface or model weights enter a recipient."""
from numpy import indices
from lab.recipient import build
from lab.traverse import build as base,STEP
from .records import FIRST,read,archive,measure,digest,canonical,require
from .port import OPEN,prices,history
from .grammar import derive
from .links import simple
from .paths import fixed

START=FIRST+20000
LIFT=canonical(STEP).decode()


def transform(env,t,display):
    h,u,_=env
    if h=='key':
        u=(u-t)%4
    if h in ('lag','run'):
        r,c=indices((24,24))
        for _ in range(t):
            r,c=c,-r
        u=u[(r+7)%24,(c+11)%24]
    return h,u,display


def receiver(g,k):
    from .host import install
    sign=-install(g-20000,k)[2]
    return transform(install(g,k),1+g%3,sign)


def orders():
    paths=[w.copy() for w in OPEN]
    for j,row in enumerate((0,12,6,18,3,15)):
        paths.append([row*24]+[2*(j%2)]*12)
    paths.extend(w.copy() for w in fixed()['scatter'][:8])
    return paths


def acquire(g,k):
    from .host import device
    sensor=device(receiver(g,k))
    x=orders()
    y=[sensor(w) for w in x]
    history(x,y,16)
    return dict(x=x,y=y,sha=digest(canonical([x,y])),prices=prices(16))


def send(source):
    return source['spec'].get('code')


def prepare(g,k,donors):
    source=donors[g,k]['arms']['live']
    wire,c=measure(send,source)
    other='Run' if k=='Lag' else 'Lag'
    misleading=send(donors[g,other]['arms']['live'])
    arms=dict(intact=wire,deleted=None,wrong=None if wire is None else
              ([0,1,1,0] if k=='Lag' else [1,1,1,1]),restored=wire,misleading=misleading)
    return dict(g=g+20000,k=k,donor=source['sha'],arms=arms,charge=source['cost'],
        admission=c,wire_bytes={m:len(canonical(z)) if z else 0 for m,z in arms.items()})


def receive(x,y,code):
    direct=simple(x,y)
    if direct:
        vm=base(**direct)
        info=dict(selected=None,offers=0,used=False)
    else:
        bank=derive(x,y)
        candidates=[v['code'] for v,_,_ in bank]
        weight=[v['energy'] for v,_,_ in bank]
        if code in candidates:
            i=candidates.index(code)
        else:
            i=min(range(len(weight)),key=weight.__getitem__)
        args=candidates[i]
        vm=build(args,(bank[i][2]>0).astype(int).tolist())
        info=dict(selected=args,offers=len(bank),used=code in candidates,
                         candidates=candidates,weights=weight)
    raw=vm.dump()
    return dict(raw=raw.replace(LIFT,'@move@'),sha=digest(raw.encode()),info=info,
          nodes=len(vm.ops),cells=len(vm.initial),
          units=len(vm.ops)+sum(len(v[2]) for v in vm.ops if v[0]=='gather'))


def unit(g,k,deliver):
    t,c=measure(acquire,g,k)
    fits={}
    for n in (4,8,16):
        out={}
        for m,code in deliver['arms'].items():
            graph,fee=measure(receive,t['x'][:n],t['y'][:n],code)
            out[m]=dict(graph,cost=fee)
        require(out['intact']['raw']==out['restored']['raw'],'restore')
        require(len({(a['nodes'],a['cells'],a['units']) for a in out.values()})==1,'capacity')
        fits[str(n)]=out
    return dict(g=g,k=k,**t,cost=c,stages=fits)


if __name__=='__main__':
    donors=read('learn-rival')
    archive('send',lambda g,k:prepare(g-20000,k,donors),first=START)
    sent=read('send',START)
    archive('recipient',lambda g,k:unit(g,k,sent[g,k]),first=START)
