"""Only a one-byte anonymous-slot fragment crosses to a new editor."""
import sys
import numpy as np
from .records import archive,read,measure,total,eligible,require
from . import host,port,grade,buy,partial,follow,gates

START=773500


def fragment(spec):
    return bytes([1+64*(spec[0]-6)+spec[2] if len(spec)==3 else 0])


def bind(x,y,layout,w,packet):
    require(isinstance(packet,bytes) and len(packet)<=1 and (not packet or packet[0]<=128),'packet')
    if layout[0]<2:
        return layout,{}
    if not packet or not packet[0]:
        z=gates.menu(layout,x,y,w)
        return gates.edit(layout,z,'gate'),z
    law,pattern=divmod(packet[0]-1,64)
    target=[law+2,layout[1]]
    z=gates.menu(target,x,y,w)
    masks=[k for k in range(64) if k.bit_count()==pattern.bit_count()]
    mask=max(masks,key=lambda k:z['value'][k][0])
    return [law+6,layout[1],mask],z


def draw(g,k):
    spec,_=host.device(g,k)
    return spec,1-host.device(g-100,k)[1]


def acquire(g,k):
    x=port.OPEN+buy.WITNESS+np.random.default_rng(g+740000).integers(30,size=(4,24)).tolist()
    return follow.purchase(x,*draw(g,k),host.noise(g))


def unit(g,k,params,donors):
    t,c=measure(acquire,g,k)
    x,y=t['x'],t['y']
    (theta,w),load=params
    (layout,log),fee=measure(follow.infer,x,y,theta)
    other='Promote' if k=='Protect' else 'Protect'
    def tx(d):
        z=donors[g-100,d]['arms']['gate']
        p,a=measure(fragment,z['spec'])
        return p,dict(g=g-100,k=d,sha=z['sha'],cost=z['cost'],moves=416,encode=a)
    p,donor=tx(k)
    q,misleading=tx(other)
    wrong=bytes([1+((p[0]-1)^64)]) if p[0] else p
    packets=dict(intact=p,none=b'',deleted=b'\0',wrong=wrong,restore=bytes.fromhex(p.hex()),mislead=q)
    arms={}
    for m,packet in packets.items():
        (spec,menu),bill=measure(bind,x,y,layout,w,packet)
        z,price=measure(partial.issue,spec,True)
        arms[m]=dict(z,packet=packet.hex(),size=len(packet),menu=menu,bind=bill,emit=price,
                     cost=total(load,fee,bill,price),prefix=t['sha'])
    require(arms['intact']['raw']==arms['restore']['raw'] and
            arms['none']['raw']==arms['deleted']['raw'] and
            arms['intact']['charge']==arms['wrong']['charge'],'intervention')
    return dict(t,g=g,k=k,arms=arms,layout=layout,work=log,prior=load,fit=fee,donor=donor,
                misleading=misleading,cost=c,ok=eligible(c))


def evaluate(t):
    g,k=t['g'],t['k']
    x=host.goals(g)
    gold=host.goal_bits(*draw(g,k),x)
    a={m:{8:grade.grade_one(t,z,8,x,gold)} for m,z in t['arms'].items()}
    return dict(g=g,k=k,sha=t['sha'],arms=a)


if __name__=='__main__':
    if sys.argv[1]=='fit':
        donors=read('gates-plain')
        cache={}
        def do(g,k):
            if g not in cache:
                cache[g]=follow.priors(g-START)
            return unit(g,k,cache[g],donors)
        archive('receive',do,start=START)
    elif sys.argv[1]=='grade':
        data=read('receive',START)
        archive('grade-receive',lambda g,k:evaluate(data[g,k]),start=START)
    else:
        raise ValueError('action')
