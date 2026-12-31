"""Deterministic synthetic trace commitments across build variants."""
if __package__:
    from . import atlas, test_rival as f
else:
    import atlas, test_rival as f
from random import Random
import json,hashlib


def sha(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def check(seed):
    model=f.fixture(seed,'fill')
    flip=Random(371000091+seed).randrange(2)
    x=[[0]*14,[1]+[0]*13]
    y=[f.observed(model,w,flip) for w in x]
    offers=[]
    fits={}
    free=0
    while len(x)<32:
        word,row=atlas.buy(x,y)
        for j,q in enumerate(word):
            if q==0:
                assert row['p'][j]==float(flip)
                free+=1
        offers.append(sha([word,row]))
        x.append(word)
        y.append(f.observed(model,word,flip))
        if len(x) in (16,32):
            fits[str(len(x))]=sha(atlas.solve(x,y))
    return dict(seed=920000009+seed,idle=free,offers=offers,history=sha([x,y]),fits=fits)


if __name__=='__main__':
    print(json.dumps([check(k) for k in range(14)],sort_keys=True,separators=(',',':')))
