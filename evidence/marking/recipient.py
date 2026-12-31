"""Score the six delivered bindings, with every no-edit and missed case."""
from .transfer import START,instance
from .host import goals,marks
from .records import archive,read,eligible,measure,require,canonical,digest
from .logic import fit,restore
from .grade import quality
from lab.integer_batch import run


def assess(t):
    g,k=t['g'],t['k']
    ids,flip=instance(g,k)
    words=goals(g,k)['x']
    target=[marks(k,ids,flip,w) for w in words]
    output={}
    for p,f in t['fits'].items():
        n=int(p)
        x,y=t['x'][:n],t['y'][:n]
        require(f['prefix']==digest(canonical([x,y])),'scope')
        scores={}
        for name,d in f['arms'].items():
            head=fit(d,x,y)
            require(head==d['head'],'binding')
            predicted=run(restore(d),words)^head['flip']
            z=quality(predicted,target)
            ok=eligible(d['cost']) and eligible(t['cost'],10)
            scores[name]=dict(z,ok=ok,q=z['equal']/3072 if ok else 0,artifact=d['sha'])
        require(scores['intact']==scores['restored'],'restore')
        output[p]=scores
    return dict(records=output,targets=digest(canonical([words,target])))


def unit(t):
    data,c=measure(assess,t)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],cost=c,**data)


if __name__=='__main__':
    t=read('recipient',START)
    archive('transfer',lambda g,k:unit(t[g,k]),start=START)
