"""Small complete searches and adverse cases for the word-parallel counter."""
from unittest import TestCase
from random import Random
from .delay import rates,call,verify,expanded


class Exhaust(TestCase):
    def test_all(self):
        for key,table in enumerate(([0]*3,[1,1,0,0,0,1],[0,1,0,1,0,0],[0,0,0,1,1,1])):
            rng=Random(177+key)
            rows=[([rng.randrange(3) for _ in range(rng.randint(1,13))],rng.randrange(2))
                  for _ in range(96)]
            if key==1:
                for w,y in rows[:16]:
                    w[:]=[0]
                for row in rows[:16]:
                    row[1]=1
            result=call(table,rows)
            values=([*rates(table,i,rows)] for i in range(4**len(table)))
            exact=[[max(col),col.index(max(col))] for col in zip(*values)]
            self.assertEqual(result,exact)
            verify(table,rows,result)

    def test_invalid(self):
        rows=[([0],0)]*96
        self.assertEqual(call([0]*3,rows),[[64,0],[64,0],[128,0],[64,0],[64,0]])
        for t in [[0,0,1],[-1,0,0],[],[0]*15]:
            with self.assertRaises(ValueError):
                call(t,rows)
        for bad in [[],[0]*17,[3]]:
            with self.assertRaises(ValueError):
                call([0]*3,rows[:95]+[(bad,0)])
