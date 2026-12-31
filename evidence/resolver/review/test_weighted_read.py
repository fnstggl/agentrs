"""Boundary, occupancy and delayed-address fixtures for weighted exports."""
import unittest
if __package__:
    from . import quantized_read as q
else:
    import quantized_read as q
m=q.m


class Quantized(unittest.TestCase):
    def test_all_totals(self):
        w=[1,2,4,8,16,32,57]
        terms=[[9,1<<i] for i in range(7)]
        data=tuple(tuple(2*i+(k>>i&1) for i in range(7)) for k in range(128))
        raw=q.build(terms,w)
        votes,c=m.run(raw,data)
        units=[sum(x*y for x,y in zip(w,[z&1 for z in line])) for line in data]
        self.assertEqual(set(units),set(range(121)))
        for v,n in zip(votes,units):
            self.assertEqual(v,min(range(7),key=lambda x:(abs(20*x-n),-x)))
        self.assertEqual(c['cells'],14)

    def test_zero_and_boundary(self):
        terms=[[9,7],[25,7],[9,1]]
        w=[110,10,0]
        data=((0,3,1),())
        raw=q.build(terms,w)
        z,c=m.run(raw,data)
        self.assertEqual(z,[1,0])
        self.assertEqual(c['cells'],6)
        self.assertEqual(6-z[0],5)
        self.assertEqual(q.nearest(110),6)

    def test_invalid(self):
        for w in ([119],[-1,121],[120,False],[],[10]*11+[5,5]):
            self.assertRaises(ValueError,q.build,[[9,7]]*len(w),w)
        self.assertRaises(ValueError,q.build,[[25,0],[9,7]],[120])
        self.assertRaises(ValueError,q.build,[[25,1024]],[120])

    def test_tamper(self):
        terms=[[9,7]]
        raw=q.build(terms,[120])
        obj=m.json.loads(raw)
        obj['nodes'][-1][-1][10]=0
        corrupt=m.canonical(obj)
        record=dict(terms=terms,w=[120],raw=corrupt.decode(),bytes=len(corrupt),sha=m.sha(corrupt))
        self.assertRaisesRegex(ValueError,'raw graph',q.decode,record,((0,),))


if __name__=='__main__':
    unittest.main()
