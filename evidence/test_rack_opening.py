import unittest
from lab.rack_opening import *
from lab.worlds.rack import device,read


class Opening(unittest.TestCase):
    def test_index(self):
        g,_=source(123)
        s=Search(g)
        a=offers(stream(123,0,2),s.keys,8)
        b,scores=design(s,[len(w) for w in a],stream(123,0,9))
        self.assertTrue(all(x>=y for x,y in zip(scores,scores[1:])))
        self.assertEqual(list(map(len,a)),list(map(len,b)))
        db=Prefix(s,b)
        fast=db.engine(g)
        d=device(123,2,'double')
        rows=[(w,read(d,w)) for w in b+a]
        for cap in (8,16):
            self.assertTrue(np.array_equal(s.start(rows[:cap]),fast.start(rows[:cap])))
        with self.assertRaises(ValueError):
            fast.start(rows[::-1])
