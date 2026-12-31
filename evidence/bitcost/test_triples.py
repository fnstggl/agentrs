import unittest
from itertools import product
from random import Random
if __package__:
    from . import triples as t
else:
    import triples as t


def reference(k,groups,w,h=0):
    history=[[0,0] for _ in range(6)]
    bits=0
    for tok in w:
        c,v=divmod(tok,16)
        row=history[groups[c]]
        pred=row[-1] if k=='Delta' else 2*row[-1]-row[-2] if k=='Trend' else h
        r=v-pred
        positive_index=(2*r if r>=0 else -2*r-1)+1
        bits+=2*positive_index.bit_length()-1
        row.append(v)
    return bits


class Triples(unittest.TestCase):
    def test_scripts(self):
        tables=t.read_table()
        for law in ('Delta','Trend'):
            for m in range(1,6):
                groups=[list(range(m))]
                for j in range(3):
                    groups=[q+[a] for q in groups for a in range(min(6,max(q)+2))]
                script=tables[law][str(m)]
                seen=set()
                for vals in groups:
                    labels=list(range(6))+vals[-3:]
                    def exact(w):
                        return reference(law,labels,w)
                    b=exact(script['first'])
                    u=exact(script['after'][str(b)])
                    self.assertNotIn((b,u),seen)
                    seen.add((b,u))
                self.assertEqual(len(seen),[15,37,77,140,216][m-1])

    def test_rebuild(self):
        for seed in range(23):
            r=Random(seed)
            g=list(range(6))*6
            r.shuffle(g)
            for law in ('Delta','Trend'):
                def ask(w):
                    self.assertTrue(len(w)<=10 and all(0<=v<576 for v in w))
                    return (-1)**seed*(31+.97*reference(law,g,w))+r.gauss(0,.12)
                data=t.probe(ask)
                self.assertEqual(data['x'][:2],[[],[15]])
                self.assertEqual(data['work']['actions'],355)
                for n,v in ((16,19),(32,36)):
                    k,x,level,bill=t.fit(data['x'][:n],data['y'][:n])
                    self.assertEqual(k,law)
                    self.assertEqual(level,0)
                    self.assertEqual(sorted(x),sorted(g))
                    self.assertTrue(all((x[i]==x[j])==(g[i]==g[j]) for i,j in product(range(v),repeat=2)))
                    self.assertEqual(bill['groups_estimated'],v)
                data['x'][6]=[]
                with self.assertRaises(ValueError):
                    t.fit(data['x'],data['y'])

    def test_statics(self):
        for level,sign in product(range(16),(-1,1)):
            g=[0]*36
            law='Level' if level else ('Reverse' if sign<0 else 'Raw')
            data=t.probe(lambda w:sign*(40+.9*reference(law,g,w,level)))
            for n in (16,32):
                k,x,h,_=t.fit(data['x'][:n],data['y'][:n])
                self.assertEqual((k,h),(law,level))
                self.assertEqual(sorted(x),sorted(list(range(6))*6))

    def test_opposite(self):
        self.assertEqual([reference(k,[0],[6,4]) for k in ('Raw','Delta','Trend')],[14,12,16])
        for k in ('Delta','Trend'):
            self.assertEqual(reference(k,[0],[4,10]),reference(k,[0],[6,10]))
        self.assertEqual([reference('Trend',[0],[z,10,14]) for z in (4,6)],[17,13])


if __name__=='__main__':
    unittest.main()
