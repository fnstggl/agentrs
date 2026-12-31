"""Synthetic exercises of the independent buyer. No setup or goal imports."""
from itertools import permutations,product
import json
from random import Random
import unittest

if __package__:
    from . import challenge as c
else:
    import challenge as c


def value(row,byte):
    return sum(t if (byte>>i)&1 else -t for i,t in enumerate(row))


def tally(model,word):
    law,(r,s)=model
    first=[value(r,x) for x in word[0]]
    second=[value(s,x) for x in word[1]]
    if law=='Queue':
        t=0
        for z in second:
            t+=int(t<len(first) and first[t]<=z)
        return t
    if law=='Flexible':
        old=[0]*(len(second)+1)
        for z in first:
            new=[0]
            for j,u in enumerate(second):
                new.append(max(old[j]+int(z<=u),new[j],old[j+1]))
            old=new
        return old[-1]
    return sum(u<=v for u,v in zip(first,second))


def exercise(law,seed):
    # This draw is solely for a bounded engineering check.
    r=Random(351209+seed)
    weights=[[r.randint(-64,64) for _ in range(8)] for _ in range(2)]
    if law not in ('Queue','Flexible'):
        axes=(3,6) if law=='Binding' else (0,0)
        weights=[[int(i==j) for i in range(8)] for j in axes]
    b,a=r.uniform(6,10),r.uniform(2,3)
    model=(law,weights)
    paid=[]
    def ask(word):
        if len(paid)>=32 or any(len(v)>6 for v in word):
            raise ValueError('synthetic budget')
        paid.append(word)
        price=b+a*tally(model,word)
        return (-price if law=='Reverse' else price)+r.gauss(0,.18)
    records=c.probe(ask)
    if records['x']!=paid:
        raise ValueError('word order')
    return model,records


class TestStructured(unittest.TestCase):
    def test_syntax(self):
        self.assertEqual(c.decode([[],[]]),[0]*8)
        self.assertEqual(c.decode([[0],[0]])[:3],[1,0,255])
        for word in ([[0]*6,[0]*6],[[0,1],[0]],[[256],[0]],[[True],[1]],[[1]*7,[0]*7]):
            with self.assertRaises(ValueError):
                c.decode(word)
        with self.assertRaises(ValueError):
            c.fit([c.OPEN[0]]*16,[0.]*16)

    def test_tally_code(self):
        row=[1]+[0]*7
        for lengths in permutations((1,2,3)):
            for choices in product(range(2),repeat=3):
                yes=sum(x*n for x,n in zip(choices,lengths))
                ids=[2*j+choices[j] for j in range(3) for _ in range(lengths[j])]
                row_word=[[1]*6,ids]
                col_word=[[x^1 for x in ids],[0]*6]
                lead=next((i for i,t in enumerate(ids) if not (t&1)),6)
                for law in c.MODE:
                    model=law,[row,row]
                    self.assertEqual(tally(model,row_word),yes)
                    self.assertEqual(tally(model,col_word),lead if law=='Queue' else yes)
                self.assertEqual(c.decode(row_word)[:2],[3,0])
                self.assertEqual(c.decode(col_word)[:2],[3,1])

    def test_buyer(self):
        for law in ('Queue','Flexible'):
            model,z=exercise(law,0)
            self.assertEqual(json.loads(json.dumps(z,allow_nan=False)),z)
            self.assertEqual(z['x'][:2],c.OPEN)
            self.assertEqual(len(z['events']),32)
            self.assertEqual(len({str(v) for v in z['x']}),32)
            for i,event in enumerate(z['events']):
                self.assertEqual(event['before']['observations'],i)
                if i>=2:
                    self.assertAlmostEqual(sum(event['masses']),1.)
                    self.assertEqual(c.decode(z['x'][i])[0],3)
            for k in (16,32):
                chosen,bill=c.fit(z['x'][:k],z['y'][:k])
                self.assertEqual(chosen[0],law)
                self.assertTrue(all(len(v)==8 and all(type(q) is int and abs(q)<=64 for q in v)
                                    for v in chosen[1]))
                self.assertEqual(bill['observations'],k)
                self.assertEqual(bill['likelihoods'],k*(50+2*bill['particles_per_law']))
                self.assertEqual(bill['head_fits']+bill['duplicates'],bill['candidates'])
                self.assertEqual(bill['lines'],bill['steps_per_particle']*bill['resampled'])
                self.assertEqual(bill['total'],bill['truths'])
                self.assertGreaterEqual(bill['total'],bill['hits'])
                self.assertFalse(bill['complete'])

    def test_controls(self):
        for law in ('Binding','Aligned'):
            model,z=exercise(law,0)
            decision,bill=c.fit(z['x'][:16],z['y'][:16])
            self.assertEqual(decision,model)
            if law=='Aligned':
                negative=c.fit(z['x'][:16],[-y for y in z['y'][:16]])[0]
                self.assertEqual(negative,('Reverse',model[1]))


if __name__=='__main__':
    unittest.main()
