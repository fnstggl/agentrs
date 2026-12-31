"""Change only reuse of the surviving rules. Immutable measured prefix calls."""
from .middle import decide
from .records import (read,measure,canonical,total,eligible,require,archive,digest)
from . import grade,host,port

TIMES=(16,20,24,32)


def encode(v,n):
    # Each entry is one code, with no inputs or fitted head weights.
    if n in (16,32):
        a=v['work']
        require(a['full_bank'] and a['complete'],'uncached full join needed')
        return canonical([n,a['thread'],a['candidates'],a['mass']])
    return canonical([n,v['spec'][0],v['options'],v['mass']])


def survivor(w,pages,responses,offset):
    count=0
    for (_,p),z in zip(pages,responses,strict=True):
        left,right=0,1
        for j in w:
            left=p[1+4*j+left]
            right=p[1+4*j+right]
            count+=2
        if [(left+offset)%4,(right+offset)%4]!=z:
            return False,count
    return True,count


def update(stored,x,y,rolling):
    import json
    n,h,options,mass=json.loads(stored)
    offset=y[0][0]
    kept=[]
    weights=[]
    lookups=0
    for word,weight in zip(options,mass,strict=True):
        if len(options)==1:
            keep,count=True,0
        else:
            keep,count=survivor(word,x[n:],y[n:],offset)
        lookups+=count
        if keep:
            kept.append(word)
            weights.append(weight)
    out=decide(offset,h,kept,weights)
    new=canonical([len(x),h,kept,weights]) if rolling else stored
    return out,new,dict(start=n,inspected=len(options),lookups=lookups,survivors=len(kept))


def stream(t,a,m):
    require(t['sha']==a['sha']==m['sha'],'buyer')
    x,z=host.goals(t['g'],t['k'])
    goal=port.stream(x),z
    steps={}
    caches={}
    sums={}
    for n in TIMES:
        x,y=t['x'][:n],t['y'][:n]
        full=a['arms']['join' if n==16 else 'join-cold'] if n in (16,32) else m['fits'][str(n)]
        require(full['prefix']==digest(canonical([x,y])),'paid')
        encoded,write=measure(encode,full,n)
        row={}
        for method in ('fresh','cache','increment'):
            if n==16 or method=='fresh':
                v=full
                cost=total(full['cost'],write)
                log=dict(join=n,encoded=len(encoded))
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
    tapes=read('buy-isolate')
    fit=read('challenge-isolate')
    mid=read('middle')
    archive('service',lambda g,k:stream(tapes[g,k],fit[g,k],mid[g,k]))
