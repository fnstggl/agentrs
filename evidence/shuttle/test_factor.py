"""Synthetic membership and differential tests outside the development panel."""
from collections import Counter
from itertools import permutations,product
from random import Random
import unittest

import numpy as np

from shuttle import coverage as c
from shuttle import factor
from shuttle.device import operate,OPENING


def sample(kind,seed=33435,buyer=c.fixed):
    rng=Random(seed)
    maps=tuple(tuple(rng.sample(range(8),8)) for _ in range(3))
    s,t=rng.sample(range(3),2)
    if kind=="plain":
        s=t=-1
    if kind=="load":
        t=rng.randrange(8)
    rule=(kind,maps,s,t,rng.randrange(2))
    data=[]
    while len(data)<32:
        u,w=OPENING[len(data)] if len(data)<2 else buyer(data)
        data.append((u,w,operate(rule,u,w)))
    return rule,data


def spaces(data):
    # Independently classify first-step survivors using every actual map.
    table=np.array(list(permutations(range(8))),dtype=np.int16)
    inv=table.argsort(axis=1)
    branches={}
    for kind,s,t in [(0,-1,-1),*((1,i,j) for i,j in permutations(range(3),2)),
                     *((2,i,j) for i in range(3) for j in range(8))]:
        buckets=[]
        for button in range(3):
            ok=np.ones(len(table),bool)
            for u,w,reply in data:
                if w[0]==button:
                    maps=inv if kind==2 and s==button and u>>t&1 else table
                    ok &= ((u>>maps[:,0])&1)==reply[0]
            ids=np.flatnonzero(ok)
            key=8*table[ids,0]+(inv[ids,0] if s==button else 0)
            buckets.append([(int(k),ids[key==k]) for k in np.unique(key)])
        for group in product(*buckets):
            origin=tuple(k//8 for k,_ in group)
            back=group[s][0]%8 if kind else -1
            domains=[ids for k,ids in group]
            for u,(x,y,_,_),reply in data:
                ids=domains[x]
                motion=inv if kind==2 and x==s and u>>t&1 else table
                new=(u>>motion[ids])&1
                predicted=new[:,origin[y]]
                if s==y:
                    reverse=np.full(len(ids),x==t) if kind==1 else new[:,t]==1
                    predicted=np.where(reverse,new[:,back],predicted)
                domains[x]=ids[predicted==reply[1]]
                if len(domains[x])==0:
                    break
            else:
                branches[kind,s,t,origin,back]=[v.tolist() for v in domains]
    return branches


class Factor(unittest.TestCase):
    def test_complete_domains(self):
        for mode in ("plain","memory","load"):
            truth,rows=sample(mode)
            flip,data=c._data(rows)
            expected=spaces(data)
            raw=c._space(data,Counter(),2048)
            actual={(k,s,t,o,i):[c._decode(v).tolist() for v in groups]
                    for k,s,t,o,i,groups,m in raw}
            self.assertEqual(expected,actual)
            models,stats=factor.solve(rows)
            self.assertTrue(stats["complete"])
            self.assertIn(truth,models)
            self.assertEqual(len(models),len(set(models)))
            self.assertEqual(stats["models"],len(models))
            self.assertEqual(stats["work"],sum(stats[k] for k in ("unary","pairs","triples")))
            self.assertTrue(all(operate(v,u,w)==y for v in models for u,w,y in rows))

    def test_all_combinations(self):
        # Compare all syntactically distinct surviving pairs, including
        # multiple gate positions that can have the same later behavior.
        for mode in ("plain","memory","load"):
            _,rows=sample(mode)
            flip,data=c._data(rows)
            labels=("plain","memory","load")
            maps=list(permutations(range(8)))
            winners=set()
            for k,s,t,o,i,groups,mass in c._space(data,Counter(),2048):
                for ids in product(*(c._decode(v) for v in groups)):
                    rule=(labels[k],tuple(maps[j] for j in ids),s,t,flip)
                    if all(operate(rule,u,w)==y for u,w,y in rows[2:]):
                        winners.add(rule)
            found,stats=factor.solve(rows)
            self.assertTrue(stats["complete"])
            self.assertEqual(set(found),winners)

    def test_design(self):
        for fn in (c.fixed,c.buy):
            _,rows=sample("load",buyer=fn)
            for length,n in ((1,11),(2,29)):
                for prefix in product(range(3),repeat=length):
                    codes=[u for u,w,y in rows[2:n] if w[:length]==prefix]
                    self.assertEqual(len(codes),3)
                    words={tuple((u>>k)&1 for u in codes) for k in range(8)}
                    self.assertEqual(len(words),8)
            self.assertTrue(all(len(w)==4 and u.bit_count()==4 for u,w,y in rows[2:]))
            self.assertEqual(len({(u,w) for u,w,y in rows}),32)
        stable=rows[:16]
        changed=[(u,w,tuple(1-z for z in y)) for u,w,y in stable]
        self.assertEqual(c.buy(stable),c.buy(changed))

    def test_no_overclaim(self):
        _,rows=sample("plain")
        for kwargs,reason in ((dict(count=1),"count"),(dict(budget=1),"work")):
            models,stats=factor.solve(rows,**kwargs)
            self.assertEqual(stats["stop"],reason)
            self.assertFalse(stats["complete"])
        m,w,y=rows[-1]
        for j in range(4):
            wrong=tuple(v^(i==j) for i,v in enumerate(y))
            failed=rows[:30]+[(m,w,y),(m,w,wrong)]
            models,stats=factor.solve(failed)
            self.assertTrue(stats["complete"])
            self.assertFalse(models)


if __name__=="__main__":
    unittest.main()
