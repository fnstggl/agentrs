"""Synthetic checks of repeat eligibility and stored temporal commitments."""
from collections import Counter
import unittest
if __package__:
    from . import options_check as c
else:
    import options_check as c


class Verify(unittest.TestCase):
    def test_zero_overwrite(self):
        w=c.request(0,[2,2],[4,0])
        v,valid=c.alternatives(w,False)
        self.assertEqual(valid,[0,3,4,7])
        self.assertEqual([v[i] for i in valid],[0,0,0,4])
        self.assertEqual(c.alternatives(w,True)[0],[6-z for z in v])

    def test_different_writers(self):
        w=c.request(0,[1,2],[2,4])
        result,valid=c.alternatives(w,False)
        self.assertEqual(valid,list(range(8)))
        self.assertEqual(result,[0,4,2,4,0,4,2,6])
        self.assertEqual(c.charges([w],9),dict(tokens=5,ratings=4,buttons=3,breaks=1,
                                                    defaults=1,resets=1,replies=1))
        with self.assertRaises(ValueError):
            c.charges([w],2)

    def test_hash_scope(self):
        i=32
        x,q=c.generate(i,4)
        d=c.setup(i,4)
        a=dict(i=i,slots=4,x=x,q=q,y=[c.execute(d,w) for w in x],
               forecast=[c.alternatives(w,d[-1])[0] for w in q],bill=c.charges(x+q,12))
        a['before']=c.digest(a)
        a['future']=[c.execute(d,w) for w in q]
        c.verify(a,i,Counter(),Counter())
        a['future'][0]=(a['future'][0]+1)%7
        with self.assertRaisesRegex(ValueError,'row'):
            c.verify(a,i,Counter(),Counter())
        a['before']=c.digest(a)
        with self.assertRaisesRegex(ValueError,'commitment'):
            c.verify(a,i,Counter(),Counter())


if __name__=='__main__':
    unittest.main()
