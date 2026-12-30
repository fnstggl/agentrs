"""Independent checks use tables and observations only."""
from itertools import product
import unittest
from lab.worlds.rack import device, read


def support(column, bit):
    return {i for i in range(6)
            if any(((column[s] ^ column[s ^ (1 << i)]) >> bit) & 1
                   for s in range(64))}


def changed(a,b):
    return {(i,k) for i in range(4) for k in range(6)
            if any(((x[i] ^ y[i]) >> k) & 1 for x,y in zip(a,b))}


class Rack(unittest.TestCase):
    def test_base(self):
        for h in range(111,115):
            d = device(h,0,'keep')
            self.assertEqual(d,device(h,7,'keep'))
            self.assertEqual(set(d),{'graph','labels'})
            cols = list(zip(*d['graph']))
            keys = [cols.index(tuple((2*s+b)%64 for s in range(64))) for b in (0,1)]
            self.assertEqual(len(set(cols)),4)
            for i,col in enumerate(cols):
                if i not in keys:
                    self.assertEqual(set(col),set(range(64)))
                    self.assertTrue(all(v.bit_count()==s.bit_count() for s,v in enumerate(col)))
            for word in product(keys,repeat=6):
                self.assertEqual(read(d,word),int(word[0]==keys[1]))
            for bad in (-1,4,True):
                with self.assertRaises(ValueError):
                    read(d,[bad])

    def test_edits(self):
        for h,j in product(range(111,115),range(8)):
            d,r,s,w,i,b = [device(h,j,k) for k in
                           ('keep','relabel','sensor','wire','interaction','double')]
            self.assertEqual(d['graph'],r['graph'])
            self.assertEqual(d['graph'],s['graph'])
            self.assertEqual(r['labels'],[1-x for x in d['labels']])
            self.assertIn(s['labels'],[[(n>>k)&1 for n in range(64)] for k in range(5)])
            for e in (w,i,b):
                self.assertEqual(e['labels'],d['labels'])
            a = d['graph']
            once = changed(a,w['graph'])
            twice = changed(a,b['graph'])
            self.assertEqual(len(once),1)
            self.assertEqual(once,changed(a,i['graph']))
            self.assertTrue(once < twice)
            self.assertEqual(len(twice),2)
            self.assertEqual(len({key for key,k in twice}),2)
            for key,k in twice:
                def inputs(host):
                    return support([row[key] for row in host['graph']],k)
                self.assertEqual(len(inputs(d)),1)
                self.assertEqual(len(inputs(b)),2)
                self.assertTrue(inputs(d)<inputs(b))
                if (key,k) in once:
                    self.assertEqual(inputs(w),inputs(b)-inputs(d))
                    self.assertEqual(inputs(i),inputs(b))
                    self.assertTrue(all(u[key]==v[key] for u,v in zip(i['graph'],b['graph'])))
