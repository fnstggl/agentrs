"""Off-panel engineering checks. No pilot or generator dependencies."""
import hashlib
import json
from random import Random

import numpy as np

if __package__:
    from . import challenge as c
else:
    import challenge as c


def raw(law,sets,j,word):
    if not word:
        return 0
    if law in ('Plain','Flip'):
        return word[0]&1
    actual=sets[0] if law=='Solo' else sets[j]
    for token in word:
        chosen=token//2
        if chosen in actual:
            if law!='Revise':
                return token&1
            return next(t&1 for t in reversed(word) if t//2==chosen)
    return 0


def member(rule):
    method,formats=rule
    assert formats==sorted(set(formats)) and all(0<=i<10 for i in formats)
    if method=='Plain':
        assert not formats
        return 1023
    assert method in ('Choose','Revise')
    return sum(1<<i for i in formats)+(1024 if method=='Revise' else 0)


def population(law,sets,votes):
    if law in ('Plain','Flip'):
        truth=[1023]
    elif law=='Solo':
        truth=[member(['Choose',sets[0]])]
    else:
        truth=[member([law,t]) for t in sets]
    exact=np.array(truth)
    guessed=np.array([member(r) for r in votes])
    gram=c.gram()[0]
    def dot(i,j):
        return float(gram[i[:,None],j[None]].mean())
    return max(0.,dot(exact,exact)+dot(guessed,guessed)-2*dot(exact,guessed))


def fixture(seed,law,duplicate=False):
    gen=Random(seed)
    sets=[sorted(gen.sample(range(10),3)) for _ in range(3)]
    if duplicate:
        sets[1]=sets[0]
    flip=int(law=='Flip') if law in ('Plain','Flip') else gen.randrange(2)
    paid=[]
    def ask(w):
        assert len(paid)<32 and len(w)<=8 and all(type(t) is int and 0<=t<20 for t in w)
        bit=raw(law,sets,gen.randrange(3),w)^flip
        paid.append((w.copy(),bit))
        return bit
    output=c.probe(ask)
    x,y=output['x'],output['y']
    assert x[0]==[] and y[0]==flip and len(paid)==32 and paid==list(zip(x,y))
    assert all(0<=v['raw_probability']<=1 for v in output['events'])
    assert [v['word'] for v in output['events']]==x
    assert [v['prior'] for v in output['events']]==list(range(32))
    assert output['work']['actions']==sum(map(len,x))+64
    result=dict(seed=seed,law=law,sets=sets,coding=flip,work=output['work'],
        purchase_sha=hashlib.sha256(json.dumps(paid,separators=(',',':')).encode()).hexdigest())
    for n in (16,32):
        rules,bill=c.fit(x[:n],y[:n])
        assert len(rules)==6
        result[str(n)]=dict(rules=rules,bill=bill,population_mse=population(law,sets,rules))
    return result


def run():
    return [fixture(89200,k) for k in ('Plain','Flip','Solo','Choose','Revise')]+[
            fixture(65071,k,True) for k in ('Choose','Revise')]


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':'),allow_nan=False))
