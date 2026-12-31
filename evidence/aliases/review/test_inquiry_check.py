"""Run with the inquiry_tables shared object on the loader path."""
from unittest import TestCase
import numpy as np
from aliases.review import pool_audit as a
try:
    from . import inquiry_check as q
except ImportError:
    import inquiry_check as q


class TestAcquisition(TestCase):
    def test_summaries(self):
        self.assertEqual(q.evidence([(a.signature(q.ask(15,True)),1)],2,0),[])
        self.assertEqual(q.evidence([(a.signature(q.ask(15,True)),1)],3,0),[[15,1,1.]])
        self.assertEqual(q.evidence([(a.signature(q.ask(15,False)),1)],2,1),[[15,-1,1.]])
        self.assertEqual(q.evidence([((0,0,8,8,3,5),0)],3,0),
                         [[3,-1,(1695/4096)**2],[5,-1,(1695/4096)**2]])
        for k in ('mass','merits','menu','draws','conditional','evidence','index','proposals'):
            with self.assertRaises(ValueError):
                q.same({k:0},{k:1},'tamper')

    def test_masses_and_draws(self):
        # Hand-built mistakes, including a repeated context across Copy operations.
        post=q.Packed()
        slow=a.Distribution()
        rows=[([[0]],1),([[1,1],[1]],0),(q.ask(305,False),1),(q.ask(305,True),0),
              ([[3,2,17],[2,0,17],[0,1],[2]],0),(q.ask(1802,False),1)]
        for w,y in rows:
            post.add(w,y)
            slow.accept(w,y)
        slow.prepare()
        self.assertEqual(post.mass,slow.mass)
        for seed in (7,12,15):
            world=post.sample(np.random.default_rng(seed))
            np.testing.assert_array_equal(world,slow.samples(1024,np.random.default_rng(seed)))
        for reverse in (False,True):
            masks,_=q.slate(6)
            vals=post.split(masks,reverse)
            for j in (0,77,157,255):
                slow2=a.Distribution()
                slow2.misses[:]=slow.misses
                slow2.controls=slow.controls.copy()
                slow2.depth=slow.depth
                slow2.accept(q.ask(masks[j],reverse),1)
                slow2.prepare()
                # One-step noisy predictive mass from the marginal ratio.
                self.assertEqual(sum(slow2.mass),sum(slow.mass)+14*vals[j])
