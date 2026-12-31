"""Small analytic and corruption fixtures for the screen audit."""
from random import Random
import unittest

if __package__:
    from . import verify_likelihood as l, verify_panel as p
else:
    import verify_likelihood as l, verify_panel as p

r=p.r


class TestPanel(unittest.TestCase):
    def test_detach_direction(self):
        # The old Share response table failed to clear outgoing links here.
        probe=[[0,1,3],[0,2,0],[0,1],[1]]
        control=[[0,1,3],[0,1],[1]]
        candidate=['Share',[[0,1,2]]]
        graph=p.compiled(candidate)
        self.assertEqual(p.deploy(graph,candidate,[probe,control]),[0,1])
        self.assertEqual(l.firing_table(probe)[3],[0,0,0,0])
        with self.assertRaisesRegex(ValueError,'identity'):
            p.deploy(graph,['Share',None],[probe])

    def test_conditional_counts(self):
        # Eight equally probable worlds realize each setting of three triggers once.
        w=[[1,2,3],[0,1,24],[3,0,192],[2,1],[3]]
        tables=l.firing_table(w)
        masks=[0b10101010,0b11001100,0b11110000]
        self.assertEqual(l.predict(tables[2],masks,255),0)
        self.assertEqual(l.predict(tables[3],masks,255),128)
        self.assertEqual(l.predict(tables[3],[masks[0]]*3,255).bit_count(),4)
        self.assertEqual(l.predict(tables[3],[masks[0],masks[0]^255,masks[2]],255),0)

    def test_tie_and_freeze(self):
        result=dict(hits=1,extra=1,err=1,fail=False,head=0,hash='a',paid='01',z='10')
        args=[[0,1],[1,0],[1,1],[1,1],'a',False]
        p.fitted(result,*args)
        for name,bad in [('err',0),('head',1),('hash','b'),('z','01'),('paid','00'),
                         ('hits',0),('extra',0),('fail',True)]:
            with self.assertRaisesRegex(ValueError,'graded output'):
                p.fitted(dict(result,**{name:bad}),*args)

    def test_readback(self):
        x=p.fixed()
        rng=Random(501+610000)
        y=[]
        for w in x:
            bit=int(w in (p.v.OPEN[1],p.COPY))
            y.append(bit^int(rng.random()<1/16))
        d=dict(x=x,y=y,work={'settings_drawn':14},events=[],hash=r.sha([x,y]),
               prices={str(i):r.price(x[:i]) for i in (16,32)})
        entry=dict(g=501,k='Keep',buyer='fixed',data=d)
        p.tape(entry)
        d['prices']['16']['readings']-=1
        with self.assertRaisesRegex(ValueError,'price'):
            p.tape(entry)
        d['prices']['16']['readings']+=1
        y[0]^=1
        d['hash']=r.sha([x,y])
        with self.assertRaisesRegex(ValueError,'noisy'):
            p.tape(entry)

    def test_resource_edge(self):
        threshold=dict(cpu=60.,wall=100.,kib=4194304)
        self.assertFalse(p.over(threshold))
        self.assertTrue(p.over(dict(threshold,cpu=60.0001)))
        self.assertTrue(p.over(dict(threshold,kib=4194305)))
        with self.assertRaisesRegex(ValueError,'cost'):
            p.over(dict(threshold,cpu=float('nan')))


if __name__=='__main__':
    unittest.main()
