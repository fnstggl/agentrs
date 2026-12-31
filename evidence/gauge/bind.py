"""Only typed connections travel to an independently trained recipient."""
import json
import numpy as np
from .port import OPEN,history,price
from .buyer import patterns,inflate
from .records import FIRST,measure,read,archive,digest,canonical,require
from .later import prior
from .generate import infer
from .edits import TOKENS,explore
from .rank import predict
from .preserve import emit
from .solve import total

START=FIRST+20000


def recipient(g,k):
    from .host import install
    q=install(g,k)
    q['b']=-install(g-20000,k)['b']
    ids=q['gains'][:8]
    shift=1+g%7
    q['gains'][:8]=ids[shift:]+ids[:shift]
    return q


def acquire(g,k):
    from .host import port
    sensor=port(recipient(g,k),np.random.default_rng(g+100000).random((32,8)))
    x=OPEN+[inflate(patterns()[11 if i<8 else 10],i%8) for i in range(14)]
    y=[sensor(w) for w in x]
    history(x,y,16)
    return dict(x=x,y=y,prices=price(16),sha=digest(canonical([x,y])))


def send(donors,i,k):
    source=donors[i,k]['arms']['both']
    other='Filter' if k=='Flux' else 'Flux'
    bad=donors[i,other]['arms']['both']
    act=source['edit']
    a,b,f,c=act
    packets=dict(intact=act,deleted=None,base=[0,0,0,0],wrong=[a,2-b,1-f,c],
                 misleading=bad['edit'],restored=list(act))
    wires={m:None if p is None else canonical(p).decode() for m,p in packets.items()}
    sizes={m:0 if packet is None else len(packet.encode()) for m,packet in wires.items()}
    require(len(set(sizes.values()))==2 and sizes['deleted']==0,'capacity')
    return dict(wires=wires,bytes=sizes,origin=source['sha'],misleading=bad['sha'],
                original=source['cost'],other=bad['cost'])


def donor(donors,g,k):
    p,c=measure(send,donors,g-20000,k)
    return dict(g=g,k=k,**p,cost=c)


def local(x,y,models):
    (net,h),sel=models
    w,d=infer(net,x,y)
    bank,mask,f,_,_,_,_=explore([w],[x],[y])
    scores=predict(f,sel)[0]
    ids=np.flatnonzero(mask[0])
    j=int(ids[scores[ids].argmax()])
    return bank[0],dict(default=j,local=h,selector=sel[3],proposals=digest(bank.tobytes()),
          estimate=digest(scores.tobytes()),prefix=digest(canonical([x,y])),points=w)


def wire(grid,j,packet):
    code=TOKENS[j] if packet is None else tuple(json.loads(packet))
    i=TOKENS.index(code)
    return dict(emit(grid[i].astype(int).tolist()),choice=i)


def unit(g,k,t):
    data,bill=measure(acquire,g,k)
    # Rotate the training history as well. No model is shared with the donor.
    receiver=(g-START+1)%8
    models,opening=prior(receiver)
    fits={}
    for n in (4,8,16):
        (grid,q),fee=measure(local,data['x'][:n],data['y'][:n],models)
        arms={}
        for m,p in t['wires'].items():
            v,c=measure(wire,grid,q['default'],p)
            arms[m]=dict(v,cost=total(opening,fee,c),emission=c)
        require(arms['intact']['raw']==arms['restored']['raw'],'reinsert')
        fits[str(n)]=dict(common=fee,details=q,arms=arms)
    return dict(g=g,k=k,**data,cost=bill,receiver=receiver,load=opening,fits=fits)


if __name__=='__main__':
    donors=read('preserve-horizon')
    archive('send',lambda g,k:donor(donors,g,k),start=START)
    outgoing=read('send',START)
    archive('recipient',lambda g,k:unit(g,k,outgoing[g,k]),start=START)
