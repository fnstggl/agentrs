import unittest
import numpy as np
if __package__:
    from . import mark_math as a,adaptive_read as p,deploy_read as d
else:
    import mark_math as a,adaptive_read as p,deploy_read as d


class Checks(unittest.TestCase):
    def test_simultaneous(self):
        # Starts on the same ticks as cancellations, then a terminating
        # mark before cancellation takes effect. Reset between words.
        x=[[5,80,320,256],[17,256,0,0],[256,0,0,0]]
        for family,expected in [(0,[[0,0,1,0],[0]*4,[0]*4]),
                                (1,[[0,0,1,0],[0,1,0,0],[0]*4])]:
            spec=(family,*range(9))
            np.testing.assert_array_equal(a.marks(spec,x),expected)
            compact=a.build(a.tree(spec))
            code=a.raw(dict(compact,nodes=[
                ['gather',op[1],a.field(op[2])] if op[0]=='gather' else op
                for op in compact['nodes']]))
            n=len(compact['nodes'])
            m=dict(compact=compact,nodes=n,size=len(code),sha=a.sha(code),
                   units=n+9*4096,cells=2,tree=a.tree(spec))
            prog=a.program(m,a.tree(spec))
            np.testing.assert_array_equal(a.execute(prog,x),expected)
            with self.assertRaises(ValueError):
                a.program(dict(m,sha='0'*64),a.tree(spec))
            m['compact']['initial'][0]=1
            with self.assertRaises(ValueError):
                a.program(m,a.tree(spec))

    def test_strict_ties(self):
        votes=a.committee([(0,),(1,)],[[0,1,2,3]])
        np.testing.assert_array_equal(votes,[[0,0,0,1]])
        self.assertEqual(0,a.readout(votes,[[1,1,0,1]])['flip'])
        self.assertEqual(0,d.medoid([(0,),(1,)])['j'])
        self.assertFalse(a.fee(dict(cpu=5.01,wall=6,kib=20),5))

    def test_identification(self):
        f=p.finite()
        self.assertEqual(11880,sum(r[-1] for r in f['direct_complement_opposed']))
        for law in (0,1):
            for g in range(8):
                true=(law,*np.random.default_rng(324+g).permutation(12)[:9].tolist())
                orders=[]
                def ask(role,w):
                    orders.append(w)
                    return a.marks(true,[w])[0].astype(int).tolist()
                t,w=p.anchor(ask)
                self.assertEqual(t,law)
                i=p.starts(ask,t,w)
                dstop=p.cancel(ask,t,i)
                bstop=p.cancel(ask,t,i,dstop)
                inferred=(t,*i[:2],*bstop,*i[2:4],*dstop,i[-1])
                self.assertTrue(p.equivalent(inferred,true))
                self.assertLessEqual(len(orders)+2,31+t)

    def test_filler_commitment(self):
        from random import Random
        r=Random(77221)
        x=[*a.OPEN,p.LABELS+[0]*4]+[[r.randrange(4096) for j in range(8)] for i in range(29)]
        y=(~a.marks((0,),x)).astype(int).tolist()
        roles=['zero','ones','static']+['fill']*29
        events=[dict(order=x[i],role=name,prefix=a.sha([x[:i],y[:i]]))
                for i,name in enumerate(roles)]
        self.assertEqual('Invert',p.read(x,y,events)[1]['law'])
        events[-1]['prefix']=a.sha([x,y])
        with self.assertRaises(ValueError):
            p.read(x,y,events)
