"""Invented examples, separate state arithmetic and invariance checks."""
from itertools import combinations, product
import json
from random import Random
import unittest

if __package__:
    from . import active
else:
    import active


ROWS=[[-1,-1,1,0,-1,1,-1,-1,0,-1],
      [-1,0,1,1,0,0,-1,-1,-1,1],
      [-1,-1,0,1,0,0,-1,0,-1,1]]
RATES=(3.36,4.58,3.85)


def event(row,jobs,confirm):
    # Replace each run by its demand when the run is long enough.
    from itertools import groupby
    accepted=[z for z,run in groupby(row[j] for j in jobs) if z>=0 and
              (not confirm or len(list(run))>=2)]
    states=[0]+accepted
    return sum(u!=v for u,v in zip(states,states[1:]))


def signal(rows,rates,jobs,confirm):
    return sum(cost*event(row,jobs,confirm) for cost,row in zip(rates,rows,strict=True))


def double(jobs):
    return [v for i in jobs for v in (i,i)]


class TestActive(unittest.TestCase):
    def test_finite_geometry(self):
        self.assertEqual(sum(min(row.count(x) for x in (-1,0,1))>=2
                             for row in product((-1,0,1),repeat=10)),40950)
        # Last two switches have identical silent regions and distinct demands.
        alternate=[ROWS[0],ROWS[1],[-1,1,0,1,0,1,-1,-1,-1,1]]
        for rows in (ROWS,alternate):
            for row in rows:
                self.assertGreaterEqual(min(row.count(x) for x in (-1,0,1)),2)
            rates=[3,3,3]
            def f(w):
                value=signal(rows,rates,double(w),True)
                self.assertEqual(value,signal(rows,rates,double(w),False))
                return value
            sets=[()]+[(k,) for k in range(10)]+list(combinations(range(10),2))
            for i,j in product(range(10),repeat=2):
                for w in sets:
                    mixed=f((i,*w,j))-f((i,*w))-f((*w,j))+f(w)
                    expected=sum(3*int(row[i]==1)*(1-int(row[j]==-1)-2*int(row[j]==1))
                                 for row in rows if all(row[z]==-1 for z in w))
                    self.assertEqual(mixed,expected)
        self.assertEqual(event(ROWS[0],[2],True),0)
        self.assertEqual(event(ROWS[0],[2],False),1)
        self.assertEqual(event(ROWS[0],[2,0,2],True),0)
        self.assertEqual(event(ROWS[0],[2,5],True),1)

    def test_api(self):
        with self.assertRaises(ValueError):
            active.fit([[]]*16,[0.]*16)
        with active.engine() as h:
            for word,price in (([False],7.),([0]*9,1.),([10],2.),([],float('nan'))):
                with self.assertRaises(ValueError):
                    active.append(h,word,price)
            self.assertEqual(active.stats(h)['observations'],0)

    def test_experiments(self):
        for law in ('Immediate','Confirm'):
            rng=Random(1279)
            queries=[]
            def ask(word):
                self.assertLess(len(queries),32)
                self.assertLessEqual(len(word),8)
                self.assertTrue(all(type(j) is int and 0<=j<10 for j in word))
                queries.append(word.copy())
                return 9.5+signal(ROWS,RATES,word,law=='Confirm')+rng.gauss(0,.25)
            record=active.probe(ask)
            self.assertEqual(queries,record['x'])
            self.assertEqual(queries[:2],[[],[0,0]])
            self.assertEqual(len(set(map(tuple,queries))),32)
            self.assertEqual(record['work']['draws'],30*(384+2048))
            self.assertEqual(record['work']['observations'],32)
            for i,evt in enumerate(record['events']):
                self.assertEqual(i,evt['before']['observations'])
                if i>=2:
                    self.assertAlmostEqual(sum(evt['masses']),1.)
            self.assertEqual(record,json.loads(json.dumps(record,allow_nan=False)))
            for n in (16,32):
                x,y=queries[:n],record['y'][:n]
                (choice,rows),bill=active.fit(x,y)
                self.assertEqual(choice,law)
                self.assertEqual(bill['observations'],n)
                self.assertEqual(bill['cartesian']>=bill['children'],True)
                self.assertEqual(bill['choices'],bill['head_fits']+bill['duplicate_choices'])
                self.assertEqual(len(set(map(tuple,rows))),3)
                self.assertTrue(all(row.count(k)>=2 for row in rows for k in (-1,0,1)))
                self.assertFalse(bill['complete'])
                self.assertGreater(bill['total'],0)
                if n==32:
                    self.assertEqual(sorted(rows),sorted(ROWS))
                    self.assertEqual(((choice,rows),bill),active.fit(x,[-v for v in y]))
            if law=='Immediate':
                y=[9.+sum(RATES[j%3] for j in w) for w in queries]
                self.assertEqual(active.fit(queries,y)[0],('Original',[j%3 for j in range(10)]))
                self.assertEqual(active.fit(queries,[-v for v in y])[0],
                                 ('Recode',[j%3 for j in range(10)]))
                bins=[0,1,2,2,0,1,2,1,0,0]
                y=[10.+sum((1.7,3.2,4.9)[bins[j]] for j in w) for w in queries]
                self.assertEqual(active.fit(queries,y)[0],('Rebind',bins))


if __name__=='__main__':
    unittest.main()
