import unittest
from collections import Counter
import numpy as np
from lab.graph import Program
if __package__:
    from . import palette_math as c,palette_read as p
else:
    import palette_math as c,palette_read as p


def theme():
    return [[j%8,(j+1)%8,(j+3)%8,j%2,(j//3)%2] for j in range(24)]


class Checks(unittest.TestCase):
    def test_nested_restore(self):
        # For key 0, x=8 reads one from c. When x=0 it reads zero.
        word=[[24,8],[25,1],[7,0],[48,0],[49,8],[48,1],[49,2],[49,3]]
        context=c.environment([word])
        u,v=[c.feature([m,theme()],context)[0] for m in (1,2)]
        self.assertEqual([u[0],u[3],u[4],u[5],u[6],u[7]],[1,1,1,1,0,1])
        self.assertEqual([v[0],v[3],v[4],v[5],v[6],v[7]],[1,0,1,1,0,1])
        self.assertEqual(context['nested'].sum(),5)
        self.assertEqual(context['restored'].sum(),2)

    def test_invalid(self):
        for word in ([[48,0]],[[24,10]]*6,[[5,256]],[[50,10]],[[0,-3]]):
            with self.assertRaises(ValueError):
                c.environment([word])
        with self.assertRaises(ValueError):
            c.validate([1,[[5,2,5,0,0]]*24])

    def test_support(self):
        dev=[2,theme()]
        ctx=c.environment(c.OPEN)
        y=(1^c.feature(dev,ctx)).tolist()
        ok=c.supports(ctx,y,2,2)
        self.assertTrue(c.agree(dev,ok))
        self.assertTrue(np.all(ok.sum(1)==[672]*8+[1344]*16))
        kind,alt=c.alternative(dev,ok)
        self.assertEqual(kind,'polarity')
        self.assertTrue(c.balanced(alt[1]))
        trial=c.environment([c.separator(dev,alt)])
        self.assertFalse(np.array_equal(c.feature(dev,trial),c.feature(alt,trial)))

    def test_unique_and_timing(self):
        _,ans,_=c.domain()
        live=np.ones(len(ans),bool)
        for x,count in zip([63,199,248,9,18],[552,168,24,8,0]):
            live&=ans[:,x]==ans[:,0]
            self.assertEqual(int(live.sum()),count)
        x=p.boundary()[:-2]
        e=c.environment(x)
        for m in (1,2):
            spec=[m,theme()]
            y=c.feature(spec,e).tolist()
            choices=c.supports(e,y,len(y),m)
            self.assertTrue(np.all(choices.sum(1)==1))
            self.assertEqual(c.alternative(spec,choices),('none',None))

    def test_feasibility(self):
        ok=np.zeros((24,1344),bool)
        ids=c.domain()[2]
        for i,row in enumerate(theme()):
            ok[i,ids[tuple(row)]]=True
        self.assertEqual(c.complete(ok,theme())[0],'exhausted')
        self.assertEqual(c.complete(ok,None,5)[0],'unknown')
        self.assertEqual(c.complete(ok)[1],theme())
        ok[0,ids[tuple(theme()[0])]^1]=True
        self.assertEqual(c.marginal(ok,limit=1)[0],None)
        self.assertEqual(c.marginal(ok)[0],2)
        status,alternate,_=c.complete(ok,theme())
        self.assertEqual(status,'found')
        self.assertNotEqual(alternate,theme())
        self.assertTrue(c.balanced(alternate))

    def test_role_and_cartesian(self):
        ok=np.zeros((24,1344),bool)
        keys=c.domain()[2]
        for j,row in enumerate(theme()):
            ok[j,keys[tuple(row)]]=True
        # Row 0 must take flag 0 because flag 4 already fills the quota.
        ok[0,keys[(4,1,3,0,0)]]=True
        filtered,_=p.inference.hall(ok)
        self.assertEqual(int(filtered.sum()),24)
        naive=c.brute(ok)
        self.assertEqual(naive[1],c.marginal(ok)[1])
        self.assertEqual(naive[0],2)

    def test_viable_choice(self):
        ctx=c.environment([[[0,0],[49,63],[49,199],[49,248],[49,9],[49,18],[8,0],[9,0]]])
        for m in (1,2):
            response=c.feature([m,theme()],ctx)
            other=c.supports(ctx,response,1,3-m)
            self.assertFalse(other[0].any())

    def test_vm_integrity(self):
        vm=Program(dict(initial=[],nodes=[['input'],['gather',0,[x&1 for x in range(256)]]],out=1))
        raw=vm.dump()
        arm=dict(raw=raw,sha=c.sha(raw.encode()),nodes=2,cells=0,charge=258,bytes=len(raw),spec=[0,[0]])
        x=c.OPEN
        goal,ge=p.testdata(3129)
        p.replay(arm,x,c.environment(x),goal,ge,Counter())
        arm['charge']-=1
        with self.assertRaises(ValueError):
            p.replay(arm,x,c.environment(x),goal,ge,Counter())


if __name__=='__main__':
    unittest.main()
