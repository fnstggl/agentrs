"""Examiner-only paid drawings with no access from a fitting or buying process."""
from lab.reservation import build
from .port import prices,ORIGINAL,OPEN
from .host import device,world
from .records import archive,measure,require
from .review import hall


def state(vm,history):
    v = vm.initial
    for token in history:
        v,_ = vm.step(v,token)
    return v


def check(g,k):
    env = world(g,k)
    buy = device(env)
    actual = hall.model(*env[:2])
    law = env[0]
    # Preplanned probes. Idle distinguishes neither twin and a single job
    # always succeeds. The repeat that follows its acceptance separates them.
    a,b = ([1,1],[1,0]) if law=='fill' else ([1],[11])
    x = OPEN+[[1,1]+[0]*12]+[u+[1]+[0]*(13-len(u)) for u in (a,b)]
    y = [buy(w) for w in x]
    require(bytes(v^env[2] for w in y for v in w)==hall.evaluate(x,actual),'Hall')
    require(y[2][1]^env[2]==int(law=='fill'),'policy probe')
    base = build('single',ORIGINAL)
    oracle = build(*env[:2])
    old = [state(base,w) for w in (a,b)]
    new = [state(oracle,w) for w in (a,b)]
    reply = [v[len(a)] for v in y[-2:]]
    require(old[0]==old[1],'expected collision')
    require([oracle.step(v,1)[1]^env[2] for v in new]==reply,'reference')
    if law!='single':
        require(reply[0]!=reply[1] and new[0]!=new[1],'lost distinction')
    # Test any shorter equal-length prefixes and one common next token.
    if law=='fill':
        for t in range(25):
            for u in range(25):
                require(hall.play([t,u],actual)[1]==int(u>0),'shorter distinction')
    return dict(x=x,y=y,prices=prices(len(x)),histories=[a,b],continuation=[1],
                start=old,reference=new,reply=reply,conflict=reply[0]!=reply[1])


def unit(g,k):
    row,cost = measure(check,g,k)
    return dict(g=g,k=k,cost=cost,**row)


if __name__=='__main__':
    archive('witness',unit)
