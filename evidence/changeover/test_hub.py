"""Invented regression fixtures. No pilot host or receipts."""
from collections import Counter
import json
from random import Random
import unittest
import numpy as np
try:
    from . import hub,challenge
except ImportError:
    import hub,challenge


def direct(recipe,kind,word):
    if kind in ('Immediate','Confirm'):
        return [challenge.events((2 if v[i]<0 else v[i] for i in word),kind=='Confirm')
                for v in recipe]
    return [sum(recipe[j]==p for j in word) for p in range(3)]


def run(seed,kind):
    gen=Random(6475011+seed)
    q=[]
    while len(q)<3:
        t=[gen.randrange(-1,2) for _ in range(10)]
        if min(map(t.count,(-1,0,1)))>=2 and t not in q:
            q.append(t)
    z=[j%3 for j in range(10)]
    if kind=='Rebind':
        gen.shuffle(z)
    price=[gen.uniform(1.5,5.5) for _ in range(3)]
    base=gen.uniform(8,12)
    sign=-1 if kind=='Recode' else 1
    def ask(w):
        assert len(w)<=8 and all(type(x) is int and x in range(10) for x in w)
        counts=direct(q if kind in ('Immediate','Confirm') else z,kind,w)
        return sign*(base+sum(v*n for v,n in zip(price,counts)))+gen.gauss(0,.25)
    tape=hub.probe(ask)
    x,y=tape['x'],tape['y']
    assert x[:2]==[[],[0,0]] and len(x)==len(y)==len(tape['events'])==32
    assert tape['work']['tokens']==sum(len(w)+1 for w in x)
    totals={}
    for n in (16,32):
        (law,recipe),stats=hub.fit(x[:n],y[:n])
        if law in ('Immediate','Confirm'):
            assert len(recipe)==len(set(tuple(u) for u in recipe))==3
            for u in recipe:
                assert len(u)==10 and min(map(u.count,(-1,0,1)))>=2
            assert hub.features(np.array([recipe]),x,law)[0].tolist()==[direct(recipe,law,w) for w in x]
        else:
            assert sorted(Counter(recipe).values())==[3,3,4]
        json.dumps((law,recipe,tape,stats),allow_nan=False)
        totals[n]=dict(kind=law,exact=kind==law and sorted(recipe)==sorted(q),
                       states=stats.get('ridge_updates',0),models=stats.get('models',0))
    return totals


class TestHub(unittest.TestCase):
    def test_types_and_budgets(self):
        for k in ('Original','Recode','Rebind','Immediate','Confirm'):
            summary=run(0,k)
            if k in ('Immediate','Confirm'):
                self.assertTrue(summary[32]['exact'])
            else:
                self.assertEqual(summary[32]['kind'],k)

    def test_moments(self):
        self.assertEqual(challenge.identities()['mixed'],81)
        self.assertEqual(challenge.anchors()['fills'],516)
        self.assertEqual(challenge.examples()['aliases'][-1][1],[7,2])
        self.assertEqual(challenge.ranks()['settings'],40950)

    def test_malformed(self):
        with self.assertRaises(ValueError):
            hub.fit([[1]]*16,[10]*16)


if __name__=='__main__':
    print(json.dumps({k:[run(i,k) for i in range(7)] for k in ('Immediate','Confirm')},
                     sort_keys=True,indent=2))
