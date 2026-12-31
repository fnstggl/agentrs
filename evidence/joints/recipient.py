"""Eight paid tests on a new two-position catalog, without any donor input."""
import sys
import numpy as np
from .review.ident import guard_next,guard_decision
from .seek import init, prior
from lab.joints import LEVELS
from .predicate import GROUPS
from .infer import design,forecast,update
from .records import (archive,read,require,digest,canonical,setup,receipt,measure,
                      path,eligible)
from .interface import costs, history,validate
from . import host

FIRST = 341200
POLICIES = ('guard','flat')


def policy(b,model,ask):
    x,y,events = [],[],[]
    w = np.repeat(prior('flat',dict(uniform=[1/len(GROUPS)]*len(GROUPS)))[:,None]
                  /len(LEVELS),len(LEVELS),axis=1)
    for n in range(8):
        if b=='guard':
            q = guard_next(y)
            col = design(model.tokens,[q])[0]
            event = dict(p=float(forecast(col[None,:],w)[0]),options=1)
        else:
            p,gain,risk = model.value(w)
            j = n if n<2 else int(np.argmax(np.round(gain,13)))
            q = model.words[j]
            col = model.a[j]
            event = dict(p=float(p[j]),gain=float(gain[j]),index=j,risk=risk,options=len(p),
                         proposals=digest(p.tobytes()+gain.tobytes()))
        validate(q)
        event['state'] = digest(w.tobytes())
        events.append(dict(event,prefix=digest(canonical([x,y,q,event]))))
        x.append(q.copy())
        y.append(ask(q.copy()))
        w = update(w,col,y[-1])
    history(x,y,8)
    return dict(x=x,y=y,events=events,call=guard_decision(y) if b=='guard' else None)


def row(g,k,b,model):
    sensor = host.sensor(g,k)
    ledger = []
    def ask(q):
        require(len(ledger)<8,'cap')
        answer = sensor(q)
        ledger.append((q,answer))
        return answer
    data,cost = measure(policy,b,model,ask)
    x,y = data['x'],data['y']
    require(ledger==list(zip(x,y)),'chronology')
    return dict(g=g,k=k,cost=cost,data=data,within=eligible(cost),
                bill=costs(x),sha=digest(canonical([x,y])))


def main(b):
    require(b in POLICIES,'policy')
    tag = 'recipient-'+b
    if path(tag).exists():
        read(tag,FIRST)
        return
    model = setup(tag,init)
    archive(tag,lambda g,k:row(g,k,b,model),first=FIRST)
    receipt(tag)


def goals():
    from .goals import pool
    tapes = {p:read('recipient-'+p,FIRST) for p in POLICIES}
    archive('goals-reuse',lambda g,k:pool(g,k,tapes),first=FIRST)


if __name__=='__main__':
    if len(sys.argv)>1:
        main(sys.argv[1])
    else:
        goals()
