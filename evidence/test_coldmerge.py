"""Independent Moore-machine tests, generated without benchmark imports."""
import json
from copy import deepcopy
from itertools import product
from random import Random
import unittest

from lab.coldmerge import solve


def run(graph, labels, word):
    s=0
    out=[labels[s]]
    for a in word:
        s=graph[s][a]
        out.append(labels[s])
    return tuple(out)


def samples(graph, labels, n=16):
    rng=Random(291)
    words=[tuple(rng.randrange(4) for _ in range(5+i%2)) for i in range(n)]
    return [(w,run(graph,labels,w)) for w in words]


def fit(graph, records):
    labels={}
    for w,y in records:
        for s,lamp in zip(run(graph,range(len(graph)),w),y):
            if labels.setdefault(s,lamp)!=lamp:
                raise AssertionError('inconsistent training fit')
    return [labels.get(i,0) for i in range(len(graph))]


class Cold(unittest.TestCase):
    def setUp(self):
        self.base={'graph':[[1,2,3,0],[2,0,3,1],[1,0,2,0],[0,2,3,1]],'labels':[0,1,2,3]}

    def test_nochange_and_relabel(self):
        for labels in ([0,1,2,3],[2,1,0,3]):
            records=samples(self.base['graph'],labels)
            graph,bill=solve(self.base,records,21)
            self.assertEqual(self.base['graph'],graph)
            self.assertEqual(fit(graph,records),labels)
            self.assertEqual(bill['edits'],0)
            self.assertEqual(bill['new_states'],0)

    def test_multiple_changes_and_replay(self):
        t=deepcopy(self.base['graph'])
        t[0][2]=2
        t[1][0]=0
        data=samples(t,self.base['labels'])
        copy=deepcopy((self.base,data))
        graph,bill=solve(self.base,data,62)
        self.assertEqual(t,graph)
        self.assertEqual(bill['edits'],2)
        self.assertEqual((graph,bill),solve(self.base,list(reversed(data)),62))
        self.assertEqual((self.base,data),copy)
        json.dumps([graph,bill])

    def test_split_required(self):
        t=deepcopy(self.base['graph'])
        t[0][3]=4
        t.append([1,0,0,0])
        labels=[0,1,2,3,0]
        data=[(w,run(t,labels,w)) for w in product(range(4),repeat=2)]
        graph,bill=solve(self.base,data,22)
        self.assertGreaterEqual(bill['new_states'],1)
        fitted=fit(graph,data)
        self.assertEqual(len(graph),5)
        self.assertTrue(all(run(graph,fitted,w)==y for w,y in data))

    def test_prefix_conflict(self):
        with self.assertRaises(ValueError):
            solve(self.base,[((0,),(0,2)),((0,1),(0,1,0))],5)

    def test_unstructured(self):
        # A prefix tree is always a feasible fallback for deterministic labels.
        r=Random(839)
        for _ in range(12):
            t=[[r.randrange(10) for _ in range(4)] for j in range(10)]
            lab=[r.randrange(3) for _ in range(10)]
            data=samples(t,lab)
            graph,bill=solve(self.base,data,25)
            self.assertTrue(all(len(row)==4 and all(0<=x<len(graph) for x in row) for row in graph))
            fit(graph,data)


if __name__=='__main__':
    unittest.main()
