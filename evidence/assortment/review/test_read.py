"""Synthetic tests and negative checks for independent readback."""
import copy
import unittest
import numpy as np
if __package__:
    from . import read_grade as grade, read_limits as limits, read_breadth as breadth
    from . import read_search as search, read_tapes as tapes
else:
    import read_grade as grade, read_limits as limits, read_breadth as breadth
    import read_search as search, read_tapes as tapes


class Review(unittest.TestCase):
    def test_two_and_three(self):
        a,b=limits.collision()
        self.assertEqual(limits.witness(a,b,[12,12,7])['counts'][0][:3],[0,1,5])
        p,q=limits.parity()
        self.assertEqual(limits.witness(p,q,[48,28,7])['counts'][1][:3],[3,2,1])
        for f in (a,b,p,q):
            z=tapes.tally([1,f],[[1,3,3],[2,3,3]])[:,-1,:2]
            self.assertEqual(z.tolist(),[[6,0],[0,6]])
            z=tapes.tally([0,f],[[1,3,3],[2,3,3]])[:,-1]
            self.assertEqual(z[0].tolist(),z[1].tolist())

    def test_bytes(self):
        s=[1,limits.parity()[0]]
        tree=grade.assemble(s)
        raw=tapes.pack(tree)
        size=len(tree['nodes'])
        v=dict(spec=s,raw=raw.decode(),sha=tapes.sha(raw),cells=6,nodes=size,
               charge=size+2048+6*(2304+8),bytes=len(raw))
        out=grade.evaluate(v,np.array([[48,28,7],[1,3,3]]))
        self.assertEqual(out[0,:3].tolist(),[4,1,1])
        for key,z in [('raw',v['raw']+' '),('charge',size),('spec',[0,s[1]])]:
            with self.assertRaises(ValueError):
                grade.program(dict(v,**{key:z}))
        with self.assertRaises(ValueError):
            grade.assemble([True,s[1]])

    def test_seals(self):
        g=20202020
        x=tapes.fixed('wide',g)
        s,h=tapes.weights(g,'Static')
        y=tapes.display(tapes.tally(s,x)[:,-1],h).tolist()
        bill=dict(cpu=1.5,wall=2,kib=256)
        t=dict(g=g,k='Static',x=x,y=y,cost=bill,replay=bill,ok=True,events=[],
               sha=tapes.sha([x,y]),seals=[tapes.sha([x[:i],y[:i],w]) for i,w in enumerate(x)],
               moves=160,fields=768,replies=256,resets=32,extra_moves=0,
               work=dict(draw='wide',index=g-tapes.FIRST))
        tapes.verify('wide',t)
        self.assertFalse(tapes.eligible(bill,dict(bill,cpu=3.500001)))
        with self.assertRaises(ValueError):
            tapes.verify('wide',dict(t,fields=32))
        with self.assertRaises(ValueError):
            tapes.verify('wide',dict(t,seals=t['seals'][::-1]))
        z=copy.deepcopy(y)
        z[-1]=z[-1][1:]+z[-1][:1]
        with self.assertRaises(ValueError):
            tapes.verify('wide',dict(t,y=z,sha=tapes.sha([x,z])))

    def test_calibration_and_bayes(self):
        x=np.array([[0,0,0,0,0,0,6,0]])
        h,v=grade.head(x,[[3,0,3,0,0,0,0,0]])
        self.assertEqual(h,2)
        self.assertEqual(v[2],v[4])
        self.assertEqual(sum(breadth.PRIOR.values()),1)
        self.assertEqual(breadth.optimum(2,2),1)
        self.assertEqual(breadth.info(2,2,2,2),breadth.Q(1,12))

    def test_lookup(self):
        x=[[1,3,3],[48,28,7],[255,128,130]]
        choices=search.choices(x)
        for i in (0,1):
            q=search.P[[3,8,302,513,809,40319]].tolist()
            a=tapes.tally([i,q],x)[:,-1]
            z=search.votes(choices[i],None,[3,8,302,513,809,40319])
            self.assertTrue(np.array_equal(a,z))
            bits=np.uint8(1)<<choices[i]
            out=search.gain(bits,z>0)
            self.assertEqual(list(out[[3,8,302,513,809,40319]]),[3]*6)


if __name__=='__main__':
    unittest.main()
