"""Synthetic parity of the proposal trajectory and direct conditional checks."""
import json
import random
import sys
import unittest

import numpy as np

from carousel import search
from carousel.records import canonical, digest
from carousel.review.rival_examples import observed, synthetic
if __package__:
    from . import extra
else:
    import extra


def examples():
    result=[]
    for trial in range(5):
        g=random.Random(21048+trial)
        x=[[0]*5+[i] for i in (0,9)]
        for _ in range(30):
            x.append([g.randrange(8) for _ in range(5)]+[g.randrange(13)])
        truth=synthetic(8881+trial)
        y=[(5+observed(trial%3,truth,q))%7 for q in x]
        for n in (16,32):
            xx=x[:n]
            yy=y[:n]
            a,w=extra.solve(xx,yy)
            orig,old=search.solve(xx,yy)
            assert canonical({k:w[k] for k in old})==canonical(old)
            assert w['paid_paths']==(69120+1)*n and w['synthetic_paths']==769*128
            def paid_loss(spec):
                loss=0
                for q,v in zip(xx,yy,strict=True):
                    d=abs(observed(*spec,q)-(v-5)%7)
                    loss+=4*(d>0)+d
                return loss
            assert paid_loss(a)==paid_loss(w['conditioned'])==paid_loss(old['minimum'])==old['best']
            result.append(dict(trial=trial,n=n,loss=old['best'],original_loss=paid_loss(orig),
                retained=w['retained'],same_spec=a==w['conditioned'],tape=digest(canonical([xx,yy])),
                matched=digest(canonical(old)),answers=digest(canonical([a,w['conditioned']])),
                choices=[w['forecast']['choice'],w['restricted_index'],w['conditioned_index']]))
    return result


class Projection(unittest.TestCase):
    def test_whole_stream(self):
        rows=examples()
        self.assertTrue(any(row['loss']<row['original_loss'] for row in rows))
        self.assertTrue(any(not row['same_spec'] for row in rows))

    def test_old(self):
        x=[[0]*5+[p] for p in (0,9)]+[[1]*5+[1]]*14
        for shift in range(2):
            y=[(observed(0,[search.BASE]*6,w)+shift)%7 for w in x]
            a,work=extra.solve(x,y)
            self.assertTrue(work['direct'])
            self.assertEqual(work['paid_paths'],16)
            self.assertEqual(work['synthetic_paths'],0)
            self.assertEqual(a,work['conditioned'])
            self.assertEqual(a,[0,[search.BASE]*6])

    def test_condition_and_first_min(self):
        # Three equiprobable laws, four particles per law. Six copies give
        # value zero and five give one. After conditioning one zero and
        # four ones survive. Row zero is an extra admissible zero.
        val=np.array([0,0,0,0,0,1,1,1,1,0,0,1,2],np.int8)[:,None]
        losses=np.array([0,0,5,5,5,0,0,0,0,5,5,5,5],np.int32)
        i,k,old,stats=extra._project(val,losses,np.zeros(3))
        self.assertEqual((i,k),(0,5))
        self.assertAlmostEqual(old['agreement'],6/12)
        self.assertEqual(stats['retained'],[1,4,0])
        self.assertAlmostEqual(stats['conditioned_agreement'],4/5)
        np.testing.assert_allclose(stats['conditioned_mode'],[.2,.8,0])
        # Preserve conditional mass even if the old softmax underflows.
        _,k,_,stats=extra._project(val,losses,np.array([-1000.,-1000.,0.]))
        self.assertEqual(k,5)
        self.assertAlmostEqual(stats['conditioned_agreement'],4/5)
        # No final minimizer means the running minimum is the only choice.
        losses[1:]=5
        i,k,_,stats=extra._project(val,losses,np.zeros(3))
        self.assertEqual((i,k),(0,0))
        self.assertIsNone(stats['conditioned_mode'])

    def test_direct_sum(self):
        # Accumulate over individual particles, including nonuniform modes.
        g=np.random.default_rng(8192237)
        for _ in range(64):
            n=7
            val=g.integers(7,size=(3*n+1,17),dtype=np.int8)
            losses=g.integers(4,size=3*n+1,dtype=np.int32)
            losses[0]=0
            masses=g.integers(1,21,size=3).repeat(n)
            i,k,_,stats=extra._project(val,losses,np.log(masses[::n]))
            match=np.sum(val[:,None,:]==val[None,1:,:],axis=2)
            ids=np.flatnonzero(losses==0)
            restricted=match[ids]@masses
            conditional=match[ids]@(masses*(losses[1:]==0))
            self.assertEqual(i,ids[restricted.argmax()])
            self.assertEqual(k,ids[conditional.argmax()])
            if np.any(losses[1:]==0):
                self.assertAlmostEqual(stats['conditioned_agreement'],
                    conditional.max()/masses[losses[1:]==0].sum())


if __name__=='__main__':
    if sys.argv[1:]==['--examples']:
        print(json.dumps(examples(),sort_keys=True,separators=(',',':')))
    else:
        unittest.main()
