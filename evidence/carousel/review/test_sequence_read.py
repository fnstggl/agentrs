"""Scalar checks and negative controls for the sequential path reader."""
import os
import unittest
import numpy as np
if __package__:
    from . import sequence_read as audit
else:
    import sequence_read as audit


def answer(rows,mask,tape):
    position=list(range(0,12,2))
    frozen=set()
    for c in tape[:5]:
        plan=[(p+(0 if i in frozen or not c else rows[i,c-1]))%13 for i,p in enumerate(position)]
        cancel=set()
        delay=set()
        for flag,(a,b) in zip(mask,audit.EDGES):
            if flag and plan[a]==plan[b]:
                (cancel if flag==1 else delay).update((a,b))
        frozen=delay-frozen
        position=[p if j in cancel else plan[j] for j,p in enumerate(position)]
    return sum((p-tape[5])%13<4 for p in position)


class Sequence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native=staticmethod(audit.engine(os.environ.get('SEQUENCE_MOTION','sequence_motion.so')))

    def test_scalar(self):
        rng=np.random.default_rng(6129942)
        inp=rng.integers(8,size=(32,6))
        inp[:,-1]=rng.integers(13,size=32)
        rows=rng.integers(-1,2,size=(6,7))
        masks=rng.integers(3,size=(70,15))
        masks[:3]=np.arange(3)[:,None]
        want=[[answer(rows,m,w) for w in inp] for m in masks]
        np.testing.assert_array_equal(self.native(rows,masks,inp),want)
        masks[0,0]=3
        with self.assertRaisesRegex(ValueError,'edges'):
            self.native(rows,masks,inp)

    def test_overlap(self):
        self.assertEqual(len(audit.MENU),451)
        rng=np.random.default_rng(104)
        x=rng.integers(8,size=(16,6))
        y=rng.integers(7,size=16)
        rows=rng.integers(-1,2,size=(6,7))
        path=audit.path(self.native,None,'random',rows,x,y,None,False)
        installed=set()
        for j,items in enumerate(path['programs']):
            actual=set(items)
            self.assertTrue(installed<=actual)
            self.assertEqual(len({(k-1)//2 for k in actual}),min(15,2*j))
            installed=actual
        self.assertEqual([a['candidates'] for a in path['events']],[420,312,220,144,84,40,12,2])
        with self.assertRaisesRegex(ValueError,'recorded path'):
            audit.check_path(dict(path,best=-1),path)

    def test_fresh(self):
        no_motion=np.zeros((6,7),int)
        frozen=np.zeros(15,dtype=np.int8)
        x=np.zeros((16,6),int)
        # Eight offsets 3 and eight offsets 2. First maximum is 2.
        y=np.array([5,4]*8)
        h,p,f,hits=audit.slate(self.native,no_motion,x,y,frozen)
        self.assertTrue((h==2).all() and (hits==8).all() and (p==4).all())
        self.assertTrue((f[:,3]==0).all())


if __name__=='__main__':
    unittest.main()
