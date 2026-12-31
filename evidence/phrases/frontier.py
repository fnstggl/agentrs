"""Excess-price constructive identification. Purchases share no state with other buyers."""
from .port import OPEN,model,word,prices
from .design import separate
from .records import archive,read,measure,digest,canonical,require
from .grade import scores
from lab.phrase_cost import build,execute
import numpy as np


def elicit(submit):
    x,y=[],[]
    def ask(w):
        word(w)
        x.append(w.copy())
        y.append(submit(w.copy()))
        return y[-1]
    for w in OPEN:
        ask(w)
    sign = y[0][0]//4
    rel = [[0]*24 for _ in range(24)]
    discount = set()
    pairs = [(i,j) for i in range(1,25) for j in range(1,25)]
    for n in range(0,576,9):
        block = pairs[n:n+9]
        d = ask(separate(block))
        for t,(i,j) in enumerate(block):
            if sign*d[t*3]==3:
                discount.add(i)
            rel[i-1][j-1] = int(sign*d[t*3+1]==1)
    a,b=next(((i,j) for i,j in pairs if rel[i-1][j-1] and rel[j-1][i-1]),(0,0))
    cost = sign*sum(ask([a,b,a,b]+[0]*24)[:4])
    if a:
        require(not discount and cost in (10,12) and all(sum(r)==12 for r in rel),'structural')
        spec = model('optimal' if cost==10 else 'suffix',rel)
    else:
        require(len(discount)<=1 and not any(map(any,rel)) and cost==16,'ordinary')
        spec = model('key',glyph=min(discount)) if discount else model('line')
    return dict(x=x,y=y,spec=spec,sha=digest(canonical([x,y])))


def run(g,k,goal,reference):
    from .host import install,device
    clones = [device(install(g,k)) for _ in range(3)]
    use = [0,0,0]
    def submit(w):
        i=sum(use)//32
        use[i]+=1
        return clones[i](w)
    fit,buy = measure(elicit,submit)
    require(use==[32,32,3],'frontier payment')
    bills=[prices(n) for n in use]
    bill={j:sum(b[j] for b in bills) for j in bills[0]}
    raw,emit = measure(lambda:build(**fit['spec']).dump())
    require(raw==reference['arms']['oracle']['raw'],'recovery')
    train,paid = measure(execute,raw,fit['x'])
    z,fresh = measure(execute,raw,goal['x'])
    score,fee = measure(scores,train,z,fit['y'],np.asarray(goal['y']),True)
    require(score['hits']==5632 and score['paid_wrong']==score['inverse']==0,'perfect')
    return dict(g=g,k=k,**fit,clones=use,prices=bill,raw=raw,artifact=digest(raw.encode()),
        score=score,costs=dict(buy=buy,emit=emit,paid=paid,fresh=fresh,score=fee))


if __name__=='__main__':
    ref=read('base-rival')
    goals=read('goals')
    archive('frontier',lambda g,k:run(g,k,goals[g,k],ref[g,k]))
