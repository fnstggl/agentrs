"""D04. Future-only scoring of a frozen beam. One prior per behavior.
Use separate generation and likelihood observations. Callers enforce the split.
"""
from math import log,exp
from .graph import check,index
from .export import compile_table


def signature(model):
    """Merge equivalent states, remove unreachable ones and number by BFS."""
    t,y=model['graph'],model['labels']
    compile_table(t,y)
    codes=y[:]
    while True:
        lookup={}
        new=[]
        for i,row in enumerate(t):
            key=(codes[i],*(codes[j] for j in row))
            new.append(lookup.setdefault(key,len(lookup)))
        if codes==new:
            break
        codes=new
    queue=[0]
    numbering={codes[0]:0}
    result=[]
    for i in queue:
        dest=[]
        for j in t[i]:
            if codes[j] not in numbering:
                numbering[codes[j]]=len(queue)
                queue.append(j)
            dest.append(numbering[codes[j]])
        result.append((y[i],*dest))
    return tuple(result)


def predict(model,word):
    p=compile_table(model['graph'],model['labels'])
    return tuple(p.run([index(u,4) for u in word]+[0]))


def revise(initial,beam,pool,future,meter,reserve=4):
    check(type(reserve) is int and 0<reserve<=256)
    seen={signature(initial):initial}
    for m in beam:
        seen.setdefault(signature(m),m)
    remaining=reserve
    for m in pool:
        key=signature(m)
        if key not in seen:
            seen[key]=m
            remaining-=1
            if not remaining:
                break
    observations=list(future)
    def likelihood(m,eps):
        val=0.
        for w,obs in observations:
            pred=predict(m,w)
            check(len(pred)==len(obs))
            for p,q in zip(pred,obs):
                val+=log(1-eps if index(q,4)==p else eps/3)
            meter.add('deployment',calls=1,simulations=len(w))
        return val
    result=[]
    def put(kind,m,mass,ll):
        result.append(dict(kind=kind,model=m,logw=log(mass)+ll))
    put('keep',initial,.5,likelihood(initial,.02))
    put('noise',initial,.05,likelihood(initial,.35))
    put('scratch',None,.05,-sum(len(z)*log(4) for _,z in observations))
    others=list(seen.items())[1:]
    if others:
        complexity=[-.2*len(key)*log(4*len(key)) for key,_ in others]
        weights=[exp(x-max(complexity)) for x in complexity]
        for (_,m),w in zip(others,weights):
            put('edit',m,.4*max(w,1e-300)/sum(weights),likelihood(m,.02))
    result.sort(key=lambda r:-r['logw'])
    z=sum(exp(r['logw']-result[0]['logw']) for r in result)
    for r in result:
        r['p']=exp(r['logw']-result[0]['logw'])/z
    return result
