"""Small negative probes of conditioned-credit verification."""
import json
import os
import unittest
import numpy as np
if __package__:
    from . import revised_read as check, revised_effects as scores
else:
    import revised_read as check, revised_effects as scores


class Revised(unittest.TestCase):
    def test_intervention(self):
        s=check.s
        graph=s.graph([1,4,6,7],s.BASE)
        cut=check.edit_arm(graph,'cut')
        sham=check.edit_arm(graph,'sham')
        restore=check.edit_arm(graph,'restore')
        self.assertEqual(len(cut['sites']),4)
        self.assertEqual(restore,graph)
        self.assertNotEqual(sham['sha'],graph['sha'])
        x,y,z=(json.loads(v['raw'])['nodes'] for v in (graph,cut,sham))
        self.assertEqual([i for i in range(len(x)) if x[i]!=y[i]],cut['selectors'])
        for i in cut['selectors']:
            self.assertEqual(y[i][2],y[i][3])
        self.assertEqual([i for i in range(len(x)) if x[i]!=z[i]],sham['sites'])
        for i in sham['sites']:
            self.assertEqual(x[i][1:],z[i][:0:-1])

    def test_invalid_path(self):
        s=check.s
        kernel=s.engine(os.environ.get('SEQUENCE_MOTION','sequence_motion.so'))
        theta={k:np.zeros((39,2)) for k in ('joint','single')}
        params=s.digest(s.ashex(theta))
        rng=np.random.default_rng(447272)
        x=rng.integers(8,size=(16,6))
        y=rng.integers(7,size=16)
        rows=rng.integers(-1,2,size=(6,7))
        trajectory=dict(events=[],cumulative=[0.]*9,agreements=[],programs=[[]],best=0,paid=0,parameter=params)
        used=np.zeros(15,np.int8)
        for n in range(8):
            heads,p,f,hits=s.slate(kernel,rows,x,y,used)
            if n==0:
                trajectory['agreements'].append(int(hits[0]))
            options=[i for i,(a,b) in enumerate(s.MENU) if a and bool(b)==(n<7)
                     and np.all((used==0)|(s.MOTION[i]==0))]
            ix=options[0]
            used+=s.MOTION[ix]
            trajectory['programs'].append([int(2*j+v)for j,v in enumerate(used)if v])
            trajectory['agreements'].append(int(hits[ix]))
            trajectory['events'].append(dict(index=ix,head=int(heads[ix]),step=0.,attempts=451,candidates=len(options),
                          feature=s.digest(f.tobytes()),forecasts=s.digest(p.tobytes()),score=s.digest(np.zeros(len(options)).tobytes())))
        trajectory['paid']=int(np.argmax(trajectory['agreements']))
        args=(kernel,theta,'learned',rows,x,y,False,trajectory,trajectory)
        check.verify_path(*args)
        trajectory['best']=1
        with self.assertRaisesRegex(ValueError,'stop'):
            check.verify_path(*args)
        trajectory['events'][2]['score']='bad'
        with self.assertRaisesRegex(ValueError,'event'):
            check.verify_path(*args)

    def test_paired(self):
        result=scores.summarize([(1,200,90),(3,40,40),(1,10,20)])
        self.assertEqual(result,[3,250,150,1,1,[0,-100,0,0,0,0,0,0]])


if __name__=='__main__':
    unittest.main()
