"""Change only reuse of the surviving rules. Immutable measured prefix calls."""
import json
from itinerary import port
from .review.rival import _program,_without,_fresh_choice
from .compile import emit
from .records import (read,measure,canonical,total,eligible,require,archive,digest)
from . import grade,host

TIMES=(16,20,24,32)


def encode(v,n):
    w=v['work']
    require(w['complete'],'support')
    if w['short']:
        require(w['count']==1,'unique direct')
        return canonical([n,[v['spec']]])
    return canonical([n,w['offered']]) if w['full_bank'] else b''


def update(stored,x,y,rolling):
    n,bank=json.loads(stored)
    tests=0
    kept=[]
    for s in bank:
        if len(bank)>1:
            for page,reply in zip(x[n:],y[n:],strict=True):
                tests+=1
                if _program(*s,page)!=_without(y[0][0],reply):
                    break
            else:
                kept.append(s)
        else:
            kept.append(s)
    require(kept,'empty')
    j,detail=_fresh_choice(kept)
    v=emit(kept[j])
    new=canonical([len(x),kept]) if rolling else stored
    return v,new,dict(start=n,inspected=len(bank),tests=tests,survivors=len(kept),
                      decision=detail,selected=j)


def stream(t,a,m):
    require(t['sha']==a['sha']==m['sha'],'buyer')
    x,z=host.goals(t['g'],t['k'])
    goal=port.stream(x),z
    steps={}
    caches={}
    sums={}
    for n in TIMES:
        x,y=t['x'][:n],t['y'][:n]
        full=a['arms']['rival' if n==16 else 'rival-cold'] if n in (16,32) else m['fits'][str(n)]
        require(full['prefix']==digest(canonical([x,y])),'paid')
        encoded,write=measure(encode,full,n)
        row={}
        for method in ('fresh','cache','increment'):
            if method=='fresh' or not caches.get(method):
                v=full
                cost=full['cost'] if method=='fresh' else total(full['cost'],write)
                log=dict(rebuilt=n,encoded=0 if method=='fresh' else len(encoded))
                if method!='fresh':
                    caches[method]=encoded
            else:
                before=caches[method]
                (v,new,log),cost=measure(update,before,x,y,method=='increment')
                caches[method]=new
                if method=='increment':
                    require(new==encoded,'filtered support')
            require(v['raw']==full['raw'],'answer parity')
            result=grade.one(t,dict(v,cost=cost),n,goal)
            billed=total(cost,result['fee'])
            spent=total(billed,sums[method]) if n>16 else billed
            sums[method]=spent
            ok=bool(result['ok'] and eligible(spent,20))
            result.update(ok=ok,q=result['q'] if ok else 0.)
            data=caches.get(method,b'')
            row[method]=dict(log=log,work=cost,cost=billed,cumulative=spent,
                             retained=len(data),state=digest(data),result=result)
        require(len({v['result']['prediction']for v in row.values()})==1,'prediction parity')
        steps[n]=row
    return dict(g=t['g'],k=t['k'],sha=t['sha'],steps=steps,
                final=steps[32]['fresh']['cost'],buyer=t['cost'])


if __name__=='__main__':
    tapes=read('buy-rival')
    fit=read('challenge-rival')
    mid=read('middle')
    archive('service',lambda g,k:stream(tapes[g,k],fit[g,k],mid[g,k]))
