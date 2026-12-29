"""Independent state-pair distinguishability and rooted reachability checks."""
import unittest
from itertools import permutations
from lab.worlds.patchbay import device


def rooted(graph, start=0, columns=range(4)):
    order=[start]
    ids={start:0}
    table=[]
    for s in order:
        row=[]
        for k in columns:
            j=graph[s][k]
            if j not in ids:
                ids[j]=len(ids)
                order.append(j)
            row.append(ids[j])
        table.append(tuple(row))
    return tuple(table)


def unkeyed(graph):
    return min(rooted(graph,columns=p) for p in permutations(range(4)))


def distinguish(a,b,start=(0,0)):
    pairs=[start]
    seen={start}
    for i,j in pairs:
        if a['labels'][i]!=b['labels'][j]:
            return True
        for child in zip(a['graph'][i],b['graph'][j]):
            if child not in seen:
                seen.add(child)
                pairs.append(child)
    return False


def edits(x,y):
    return [(i,j) for i,row in enumerate(x) for j,v in enumerate(row) if y[i][j]!=v]


class Devices(unittest.TestCase):
    def test_invariants(self):
        train=set()
        held=set()
        for seed in range(24):
            reference=device(seed,'keep')[0]
            for kind in ('practice','compound','nested','keep','relabel'):
                base,target=device(seed,kind)
                self.assertEqual(device(seed,kind),(base,target))
                self.assertEqual(kind=='keep',base==target)
                self.assertIsNot(base['graph'][0],target['graph'][0])
                if kind!='practice':
                    self.assertEqual(reference,base)
                for m in (base,target):
                    g=m['graph']
                    n=len(g)
                    self.assertEqual(set(m),{'graph','labels'})
                    self.assertEqual(len(m['labels']),n)
                    self.assertIn(len(set(m['labels'])),(2,3))
                    self.assertTrue(set(m['labels'])<=set(range(4)))
                    self.assertTrue(all(len(row)==4 and set(row)<=set(range(n)) for row in g))
                    for i in range(n):
                        self.assertEqual(len(rooted(g,i)),n)
                        for j in range(i):
                            self.assertTrue(distinguish(m,m,(i,j)))
                    (train if kind=='practice' else held).add(unkeyed(g))
                old,new=base['graph'],target['graph']
                self.assertIn(len(old),range(5,9))
                self.assertEqual(len(new),len(old)+(kind=='nested'))
                if kind=='relabel':
                    self.assertEqual(old,new)
                    self.assertTrue(all(x!=y for x,y in zip(base['labels'],target['labels'])))
                if kind in ('practice','compound','nested'):
                    self.assertTrue(distinguish(base,target))
                    self.assertNotEqual(rooted(old),rooted(new))
                    changed=edits(old,new)
                    self.assertEqual(len(changed),1 if kind=='practice' else 2)
                    for i,j in changed:
                        broken=[row[:] for row in new]
                        broken[i][j]=old[i][j]
                        self.assertTrue(distinguish(dict(target,graph=broken),target))
                    if kind=='compound':
                        # A smaller machine cannot be equivalent to this minimal
                        # target. Exclude every single-edge rewiring, even if all
                        # output labels are refitted and state names are changed.
                        goal=rooted(new)
                        for i,row in enumerate(old):
                            for j,v in enumerate(row):
                                for z in range(len(old)):
                                    row[j]=z
                                    self.assertNotEqual(rooted(old),goal)
                                row[j]=v
                    if kind=='nested':
                        self.assertTrue(all(new[i][j]==len(old) for i,j in changed))
        self.assertFalse(train & held)

    def test_invalid(self):
        for seed,kind in [(None,'practice'),(True,'keep'),(3,'dev'),(1.2,'compound')]:
            with self.assertRaises(ValueError):
                device(seed,kind)
