"""Run a supplied adaptive acquisition policy without supplying any installation information."""
from .records import archive,read,measure,require,digest,canonical
from .host import port
from .port import price,check
from .review.identify import probe,fit
from .logic import expression,choose


def unit(g,k):
    r,c=measure(probe,port(g,k))
    x,y=r['x'],r['y']
    check(x,y)
    require(len(x)==len(r['events'])==32,'orders')
    for i,z in enumerate(r['events']):
        require(z['prefix']==digest(canonical([x[:i],y[:i]])) and z['order']==x[i],'prefix')
    return dict(g=g,k=k,**r,sha=digest(canonical([x,y])),cost=c,
                prices={str(n):price(n) for n in (16,32)})


def replay(t):
    j=0
    def answer(w):
        nonlocal j
        require(w==t['x'][j],'decision '+str(j))
        j+=1
        return t['y'][j-1].copy()
    r,fee=measure(probe,answer)
    require(j==32 and all(v==t[k] for k,v in r.items()),'determinism')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],seal=digest(canonical(r)),cost=fee,actions=0)


def decode(x,y):
    q=fit(x,y)
    ids=q['assignment']
    tree=(expression([int(q['law']=='Concurrent'),*ids]) if q['law'] in ('Sequence','Concurrent')
          else ids[-1])
    return choose(tree,x,y)


if __name__=='__main__':
    archive('tapes-adaptive',unit)
    data=read('tapes-adaptive')
    archive('check-adaptive',lambda g,k:replay(data[g,k]))
