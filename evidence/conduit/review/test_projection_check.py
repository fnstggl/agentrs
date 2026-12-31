"""Integer transform, temporal reset, orientation tie and perturbation tests."""
import unittest
if __package__:
    from . import projection_check as c
else:
    import projection_check as c

np=c.np


class Projection(unittest.TestCase):
    def test_walsh_orientation(self):
        states=np.random.default_rng(8992).integers(0,8,size=32)
        table=c.transform(states)
        for m in range(32):
            sign=[(-1)**((m&~x).bit_count()) for x in range(32)]
            for j in range(8):
                self.assertEqual(table[m,j],sum(v for v,q in zip(sign,states) if q==j))

    def test_frontier(self):
        prefix=c.frontier(2,True)
        for mask in range(4096):
            state={0,1,2}
            for i in range(2):
                state={(j+d)%3 for j in state for d in range(2) if mask>>(6*i+2*j+d)&1}
            self.assertEqual(prefix[mask],sum(1<<j for j in state))
        suffix=c.frontier(1,False)
        for mask in range(64):
            self.assertEqual(suffix[mask],sum(1<<j for j in range(3) if mask>>(2*j)&3))

    def test_reset_and_tie(self):
        u=c.matrix([[0,1,0],[0,0,0]])
        self.assertEqual(u[:,:,30].tolist(),[[-1,-1,1],[-1,-1,-1]])
        z=c.predict(u,0,[0]*60,[],True)
        self.assertEqual(z.tolist(),[[0,1,1],[0,1,1]])
        x=np.zeros((1,8),dtype=np.uint8)
        y=x.copy()
        y[0,:4]=1
        ref,err,_=c.score(1,x,x,y,y,1)
        self.assertEqual((err,ref['fit']),(4,0))
        y[0,4]=1
        self.assertEqual(c.score(1,x,x,y,y,1)[0]['fit'],1)

    def test_coefficient_mutation(self):
        v=c.exact()
        p=np.arange(30)
        pairs=sorted(v[2],key=lambda ij:-abs(v[2][ij]))[:24]
        vals=[v[2][k]/c.DEN for k in pairs]
        data=dict(spec=[5,[0,0,[0]*60,[[i,j,v[2][i,j]] for i,j in pairs],'intact']],
                  work=dict(scale=c.DEN))
        info=dict(actual=vals,learned=vals,total=sum((n/c.DEN)**2 for n in v[2].values()),
                  top_energy=sum(x*x for x in vals),retained=sum(x*x for x in vals),sqerr=0,
                  correct=24,nonzero=24,overlap=24)
        c.lookup(p,v,data,info)
        for q in (dict(info,overlap=23),dict(info,actual=vals[::-1]),dict(info,sqerr=.125)):
            with self.assertRaises(ValueError):
                c.lookup(p,v,data,q)


if __name__=='__main__':
    unittest.main()
