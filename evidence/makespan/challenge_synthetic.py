"""Independent fixture simulator for an off-panel regression of the rival."""
from hashlib import sha256
from itertools import combinations
from random import Random
import json
import numpy as np

if __package__:
    from . import challenge as c
else:
    import challenge as c


def terminal(k,pairs,bit,word):
    events=[]
    def finish(r):
        return max([s for u,s in events if u==r],default=0)
    for e in word:
        i,t=divmod(e,8)
        d=t+1
        if k=='Coupled':
            a,b=pairs[i]
            end=max(finish(a),finish(b))+2*d
            events.extend([(a,end),(b,end)])
        elif k=='Handoff':
            a,b=pairs[i]
            first=finish(a)+d
            events.append((a,first))
            events.append((b,max(first,finish(b))+d))
        else:
            r=i>>bit&1 if k=='Lane' else 0
            events.append((r,finish(r)+2*d))
    return max([s for _,s in events],default=0)


def signature(kind,v):
    if kind=='Coupled':
        return tuple(bool(set(a)&set(b)) for a,b in combinations(v,2))
    return tuple(tuple(p==q for p in a for q in b) for a,b in combinations(v,2))


def trial(seed,k,forced=None):
    r=Random(seed)
    pairs=[r.sample(range(8),2) for _ in range(24)]
    b=r.randrange(5)
    if forced is not None:
        b=forced
    zero,rate=r.uniform(10,18),r.uniform(1,1.25)
    sign=r.choice([1,-1])
    if k in ('Serial','Invert'):
        sign=1 if k=='Serial' else -1
    def clean(q):
        return sign*(zero+rate*terminal(k,pairs,b,q))
    tape=[]
    def ask(q):
        assert len(tape)<32 and len(q)<=10 and all(type(t) is int and 0<=t<192 for t in q)
        result=clean(q)+r.gauss(0,.09)
        tape.append((q.copy(),result))
        return result
    out=c.probe(ask)
    x,y=out['x'],out['y']
    assert x[:2]==[[],[7]] and tape==list(zip(x,y)) and len(tape)==32
    actions=sum(map(len,x))
    assert out['work']['jobs']==actions and out['work']['actions']==64+actions
    assert out['work']['duration']==sum(1+t%8 for v in x for t in v)
    assert [o['word'] for o in out['events']]==x
    assert [o['prior'] for o in out['events']]==list(range(32))
    models={n:c.fit(x[:n],y[:n]) for n in (16,32)}
    json.dumps([models,out],allow_nan=False)
    locked=next((i+1 for i,e in enumerate(out['events'])
                 if e.get('introduced')==24 and e.get('after')==1),None)
    result=dict(seed=seed,kind=k,bit=b if k=='Lane' else 0,actions=actions+64,
                history=sha256(json.dumps(tape,separators=(',',':')).encode()).hexdigest(),
                structural=locked)
    gen=Random(49230001+seed)
    goals=[[gen.randrange(192) for _ in range(gen.randint(14,20))] for _ in range(128)]
    gold=np.array(list(map(clean,goals)))
    for n,(law,v,idx,work) in models.items():
        assert len(v)==24 and all(len(set(z))==2 and len(z)==2 and
            all(type(q) is int and 0<=q<8 for q in z) for z in v)
        observed=[terminal(law,v,idx,t) for t in x[:n]]
        assert observed==work['decoded']
        ticks=np.asarray(observed,float)
        data=np.asarray(y[:n])
        s=ticks-ticks.mean()
        slope=(s@(data-data.mean())+np.sign(data[0]))/(s@s+1)
        bias=data.mean()-ticks.mean()*slope
        pred=bias+slope*np.array([terminal(law,v,idx,t) for t in goals])
        error=abs(pred-gold)
        result[str(n)]=dict(hits=int((error<=.45).sum()),mae=round(float(error.mean()),8),
            max_error=round(float(error.max()),8),canonical=work['canonical'],
            known=work['introduced'],structural_signature=(law==k and (idx==b if k=='Lane'
            else signature(k,v)==signature(k,pairs) if k in ('Coupled','Handoff') else True)),
            meter_errors=sum(terminal(k,pairs,b,w)!=t for w,t in zip(x[:n],observed)))
    return result


def run():
    cases=[trial(seed,k) for seed in [250719,*[8904107+101*j for j in range(8)]]
           for k in ('Coupled','Handoff')]
    cases.extend(trial(250719,k) for k in ('Serial','Invert'))
    cases.extend(trial(250719+j,'Lane',j) for j in range(5))
    return cases


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,allow_nan=False,separators=(',',':')))
