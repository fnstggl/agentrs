"""Engineering cases independent of the pilot, with a direct alternate simulator."""
from hashlib import sha256
import json
from random import Random

import numpy as np

if __package__:
    from . import challenge as c
else:
    import challenge as c


def cost(law,v,centre,word):
    recent={j:[0,0] for j in range(6)}
    n=0
    for t in word:
        i,x=divmod(t,16)
        prior=recent[v[i]]
        p=prior[-1] if law=='Delta' else (2*prior[-1]-prior[-2] if law=='Trend' else centre)
        residual=x-p
        index=2*residual if residual>=0 else -2*residual-1
        n+=2*(index+1).bit_length()-1
        prior.append(x)
    return n


def same_partition(v,w):
    return all((v[i]==v[j])==(w[i]==w[j]) for i in range(36) for j in range(i))


def signature(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def trial(seed,law,level=0):
    gen=Random(seed)
    v=gen.sample([i%6 for i in range(36)],36)
    a,b=gen.uniform(24,40),gen.uniform(.9,1.1)
    sign=gen.choice([-1,1])
    if law in ('Raw','Reverse'):
        sign=1 if law=='Raw' else -1
    def clean(w):
        return sign*(a+b*cost(law,v,level,w))
    paid=[]
    def ask(q):
        assert len(paid)<32 and len(q)<=10 and all(type(t) is int and 0<=t<576 for t in q)
        response=clean(q)+gen.gauss(0,.12)
        paid.append((q.copy(),response))
        return response
    arm=c.probe(ask)
    x,y=arm['x'],arm['y']
    assert paid==list(zip(x,y)) and x[:2]==[[],[15]] and len(paid)==32
    assert [o['prior'] for o in arm['events']]==list(range(32))
    assert [o['word'] for o in arm['events']]==x
    assert arm['work']['actions']==sum(map(len,x))+64
    assert arm['work']['settings']==sum(map(len,x))*2
    models=[c.fit(x[:n],y[:n]) for n in (16,32)]
    json.dumps([arm,models],allow_nan=False)
    held=Random(113901+seed)
    questions=[[held.randrange(576) for _ in range(held.randint(18,24))] for _ in range(128)]
    targets=np.array([clean(t) for t in questions])
    result=dict(seed=seed,law=law,level=level,history=signature(paid),actions=arm['work']['actions'],
                guard=arm['work']['guard'],closed=next((i+1 for i,e in enumerate(arm['events'])
                  if e.get('channels')==36 and e['after']==1),None))
    for n,(kind,w,m,bill) in zip((16,32),models,strict=True):
        assert sorted(w)==sorted(v) and type(m) is int
        counts=[cost(kind,w,m,t) for t in x[:n]]
        if 'decoded' in bill:
            assert counts==bill['decoded']
        data=np.asarray(counts,float)
        display=np.asarray(y[:n])
        col=data-data.mean()
        slope=(col@(display-display.mean())+np.sign(y[0]))/(1+col@col)
        intercept=display.mean()-slope*data.mean()
        pred=intercept+slope*np.asarray([cost(kind,w,m,t) for t in questions])
        error=abs(pred-targets)
        result[str(n)]=dict(hits=int((error<=.8).sum()),mae=round(float(error.mean()),8),
          worst=round(float(error.max()),8),worlds=bill.get('worlds'),
          correct=kind==law and level==m and (kind not in c.DYNAMIC or same_partition(v,w)),
          decoded_errors=sum(u!=cost(law,v,level,t) for u,t in zip(counts,x[:n])))
    return result


def run():
    seeds=[7722061,*[9012010+117*j for j in range(9)]]
    return [trial(s,k) for s in seeds for k in c.DYNAMIC]+[trial(810091,k) for k in
        ('Raw','Reverse')]+[trial(810091+m,'Level',m) for m in range(1,16)]


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':'),allow_nan=False))
