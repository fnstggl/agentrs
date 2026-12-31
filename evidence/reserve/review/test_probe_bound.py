"""Combinatorial and simulator checks without development installations."""
from collections import Counter
from itertools import combinations, product
import json
from math import comb
from pathlib import Path
from random import Random
import unittest
if __package__:
    from . import probe_bound as info, mix, mix_aliases as aliases
else:
    import probe_bound as info, mix, mix_aliases as aliases


def connected(edges,labels):
    reach={min(labels)}
    while True:
        nxt=reach|{j for i,j in edges if i in reach and j in labels}|{
                   i for i,j in edges if j in reach and i in labels}
        if reach==nxt:
            return reach==labels
        reach=nxt


def matching(rule,word,fill):
    kept=[]
    obs=[]
    def fit(chosen,missing):
        taken={missing}
        def place(j):
            if j==len(chosen):
                return True
            for seat in rule[chosen[j]-1]:
                if seat not in taken:
                    taken.add(seat)
                    if place(j+1):
                        return True
                    taken.remove(seat)
            return False
        return place(0)
    for k in word:
        yes=bool(k) and all(fit(kept+[k],i) for i in ([-1] if fill else range(10)))
        if yes:
            kept.append(k)
        obs.append(int(yes))
    return obs


class Check(unittest.TestCase):
    def test_labeled_counts(self):
        t,b=info.connectivity.count(6)
        for n in (4,5,6):
            v=set(range(n))
            edges=list(combinations(range(n),2))
            counts=[Counter(),Counter()]
            for m in range(n,len(edges)+1):
                for es in combinations(edges,m):
                    if not all(connected(es,v-{i}) for i in v):
                        continue
                    counts[0][m]+=1
                    if all(connected(es,v-{i,j}) for i,j in edges):
                        counts[1][m]+=1
                self.assertEqual(counts[0][m],b[n][m])
                self.assertEqual(counts[1][m],t[n][m])

    def test_matching(self):
        # Distinct and repeated jobs, idle, and rejection with later recovery.
        graph=[(0,1),(0,2),(1,2),(2,3)]
        for word in product(range(5),repeat=5):
            for fill in (False,True):
                self.assertEqual(matching(graph,word,fill),aliases.response(graph,word,fill))

    def test_degree_two_and_star(self):
        a=[(0,1),(0,2),(1,3)]
        a.extend([e for e in aliases.K if 0 not in e and e not in a][:21])
        b=[a[1],a[0],*a[2:]]
        self.assertEqual(len(set(a)),24)
        self.assertIsNone(aliases.split(a,b,False))
        for g,expected in ((a,[1,1,1,0]),(b,[1,1,1,1])):
            self.assertEqual(aliases.response(g,[1,1,3,3],True),expected)
        star=[(0,1),(0,2),(0,3)]
        triangle=star[:2]+[(1,2)]
        for i,j in combinations((1,2,3),2):
            w=[i,i,j,j]
            self.assertEqual(aliases.response(star,w,True),aliases.response(triangle,w,True))
        self.assertNotEqual(aliases.response(star,[1,1,2,2,3],True),
                            aliases.response(triangle,[1,1,2,2,3],True))

    def test_mix(self):
        for f in (True,False):
            graph=Random(812456723).sample(aliases.K,24)
            direct=aliases.probe(graph,f)
            self.assertEqual(direct,aliases.probe(graph,f,True))
            x,y=direct
            self.assertEqual(mix.plan(x[:5],y[:5])[0],'double' if f else 'forest')
        for seed in range(88141602,88141622):
            r=Random(seed)
            labels=[-1]+[r.randrange(10) for _ in range(24)]
            x,y=[],[]
            for i in range(5):
                w=aliases.OPEN[i] if i<2 else mix.buy(x,y)[0]
                seen={-1}
                line=[]
                for v in w:
                    line.append(int(labels[v] not in seen)^(seed%2))
                    seen.add(labels[v])
                x.append(w)
                y.append(line)
            self.assertEqual(mix.plan(x,y)[0],'single')

    def test_32_counterexamples(self):
        fixture=json.loads(Path(__file__).with_name('mix_aliases.json').read_text())
        for f,data in [(True,fixture['extra']),(False,fixture['reserve']['witnesses']['32'])]:
            a,b,w=data['assignment'],data['alternate'],data['separating']
            self.assertEqual(aliases.probe(a,f),aliases.probe(b,f))
            self.assertNotEqual(matching(a,w,f),matching(b,w,f))

    def test_entropy(self):
        report=info.report()
        self.assertEqual(report['fill']['patterns'],comb(14,7))
        self.assertEqual(report['reserve']['fixed']['min_purchases'],17)
        self.assertEqual(report['fill']['all_distinct_fixed']['min_purchases'],25)
        self.assertEqual(report['graph']['three'],2326956936165)
