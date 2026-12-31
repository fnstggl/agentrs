"""Synthetic pages. A cursor follows outgoing references in the page it is visiting."""
import numpy as np


def device(g,k):
    r=np.random.default_rng(g)
    word=r.integers(6,size=18).tolist()
    alias=int(r.integers(6))
    code=int(r.integers(4))
    return dict(rule=k,fields={'Keep':[],'Code':[],'Alias':[alias]}.get(k,word),
                offset={'Keep':0,'Code':1}.get(k,code))


def destination(d,history,shift=0):
    cursor=None
    for page in history:
        rows=[tuple(int(a) for a in page[1+i::4]) for i in range(4)]
        if d['rule']!='Thread' or cursor is None:
            cursor=(int(page[0])+shift)%4
        for f in d['fields']:
            cursor=rows[cursor][f]
    return (cursor+d['offset'])%4


def answer(d,trial):
    return [destination(d,trial,i) for i in range(2)]


def reference(d):
    return [int(d['rule']=='Thread'),d['fields'].copy()]


def pages(g):
    r=np.random.default_rng(g+100000)
    roots=r.integers(4,size=(256,4))
    links=r.integers(4,size=(256,4,6,4))
    links[:128]=r.random((128,4,6,4)).argsort(axis=-1)
    return np.concatenate([roots[:,:,None],links.reshape(256,4,-1)],axis=2)


def goals(g,k):
    d=device(g,k)
    x=pages(g)
    return x,np.array([destination(d,w) for w in x])
