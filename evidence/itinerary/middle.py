"""Complete joins at service deadlines. Preserve the locked 16/32 entry point."""
from .review import join
from .records import require,read,measure,canonical,digest,archive
from . import port
from .compile import emit


def inputs(x,y):
    port.check(x,y)
    offset,handoff,first=join._inputs(x[:16],y[:16])
    for (a,b),v in zip(x[16:],y[16:]):
        require(a==[0]+port.IDENTITY and b[0]==0 and
                all(sorted(b[i:i+4])==[0,1,2,3] for i in range(1,25,4)),'permutation')
        first.append([(q-offset)%4 for q in v])
    return offset,handoff,first


def decide(off,thread,options,mass):
    require(len(options)>0,'support')
    best,rule=join._choice(options,mass,thread)
    z=emit([thread,options[best]])
    return dict(z,selected=best,decision=rule,calibration=off)


def fresh(x,y):
    off,h,v=inputs(x,y)
    short=[]
    if not h:
        if off<2 and all(q==[0,1]for q in v):
            short.append([])
        for field in range(6):
            if all(b[1+4*field:3+4*field]==q for (_,b),q in zip(x[3:],v)):
                short.append([field])
    bank,charges=join._join(x,v)
    require(charges['exhausted'] and len(bank)==charges['observed_long'],'middle join')
    options=short+bank
    mass=[4*6**18 if not w else 6**17 if len(w)==1 else 1 for w in options]
    result=decide(off,h,options,mass)
    return dict(result,merge=charges,options=options,mass=mass,
                diagnostic=join._separate(options),prefix=digest(canonical([x,y])))


def unit(t):
    fits={}
    for n in (20,24):
        a,c=measure(fresh,t['x'][:n],t['y'][:n])
        fits[n]=dict(a,cost=c)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],fits=fits)


if __name__=='__main__':
    tapes=read('buy-isolate')
    archive('middle',lambda g,k:unit(tapes[g,k]))
