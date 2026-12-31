"""Synthetic perturbations and scalar checks for the practice reconstruction."""
from copy import deepcopy
import math
import os
import unittest
import numpy as np
if __package__:
    from . import read_practice as read
else:
    import read_practice as read


def scalar_credit(x,y,model,arc):
    reward=0.
    for order,outcome in zip(x,y):
        memory=[0,0]
        for request,v in zip(order,outcome):
            direction=int(request%2)*2-1
            level=int(model[-1])*direction*(2*memory[0]+memory[1])
            reward+=math.log((10+v*level)/10)
            loads=[0,0,*memory]
            if v<0:
                memory=[loads[j] for j in arc]
            else:
                memory=[int(model[request//2])*direction,memory[0]]
    return reward/96


class Reader(unittest.TestCase):
    def test_blind_and_gradient(self):
        r=np.random.default_rng(1454665)
        z=r.normal(size=(10,6,18))
        w=read.initial(0)[0,0]
        rewards=r.normal(size=(10,6))*.01
        x=read.inputs(z)
        a=read.inputs(z,True)
        z[...,:13]+=1
        np.testing.assert_array_equal(a,read.inputs(z,True))
        z[...,14]+=.1
        self.assertFalse(np.array_equal(a,read.inputs(z,True)))
        self.assertLess(read.gradient_test(w,x,rewards),1.e-8)
        for target in (rewards,rewards+1):
            v,g=read.derivative(w,x,target)
            self.assertGreater(v,0)
            self.assertGreater(np.linalg.norm(g),0)
        np.testing.assert_allclose(g,read.derivative(w,x,rewards)[1],atol=1.e-12)

    def test_updates_resume(self):
        r=np.random.default_rng(19760416)
        s=read.initial(1)
        first=(r.normal(size=(100,6,18)),r.normal(size=(100,6))*.01)
        read.cycle(1,0,s,*first,first)
        checkpoint=s.tobytes()
        more=(r.normal(size=(100,6,18)),r.normal(size=(100,6))*.01)
        expected=read.cycle(1,1,s,*more,first)
        new=np.frombuffer(checkpoint,np.float64).copy().reshape(s.shape)
        self.assertEqual(expected,read.cycle(1,1,new,*more,first))
        self.assertEqual(s.tobytes(),new.tobytes())
        stats={'data':'fixture','block':1}
        item=dict(report=expected,experience='fixture',old=read.digest(checkpoint),
                  new=read.digest(s),stats=dict(stats,times=dict.fromkeys(('first','proposal','read','score'))))
        for key in ('experience','new','old','report'):
            clone=deepcopy(item)
            if key=='report':
                clone[key]['live']['observed'][0]+=1.
            else:
                clone[key]='damaged'
            before=np.frombuffer(checkpoint,np.float64).copy().reshape(s.shape)
            with self.assertRaises(ValueError):
                read.replay_block(1,1,clone,before,*more,first,stats)

    def test_rank_and_bytes(self):
        z=np.zeros((18,33))
        v,h=read.vote('in_sample',z,{},0,16)
        expected=[-1,[0]*14,[[0]*3,[1,2,3]],[2,1,1]]
        w=read.program(expected)
        w['prefix']='sealed'
        w['work']=dict(bank=read.digest(z),prior=h,index=0,scores=list(v),control=0,
                       baseline=-.1,bypass=False)
        def choose(item):
            return read.check_arm(item,z,v,h,False,'sealed',0,-.1,'in_sample')
        self.assertEqual(choose(w),0)
        for key in ('index','bank','bypass','raw'):
            clone=deepcopy(w)
            if key=='raw':
                clone[key]+=' '
            else:
                clone['work'][key]=1
            with self.assertRaises(ValueError):
                choose(clone)

    @unittest.skipUnless(os.environ.get('READ_QUEUE'),'compiled reader required')
    def test_feedback_and_prefix(self):
        lib=read.native(os.environ['READ_QUEUE'])
        r=np.random.default_rng(400133)
        x=r.integers(28,size=(4,16,12),dtype=np.int32)
        y=r.choice([-1,1],size=x.shape).astype(np.int32)
        u,v=x[:,:8].copy(),y[:,:8].copy()
        bank,_=read.bank(lib,x,y,2)
        before=bank.copy()
        for flip in (False,True):
            if flip:
                v[...,4:]*=-1
            value=read.feedback(lib,u,v,bank)
            for i,row in enumerate(value):
                for j,t in enumerate(row):
                    self.assertAlmostEqual(t,scalar_credit(u[i],v[i],bank[i,j],read.ARCS[2][j]),places=13)
        np.testing.assert_array_equal(bank,before)
        changed=y[0].copy()
        changed[:,6:]*=-1
        a=read.directions(x[0],y[0]).reshape(18,16,12,13)
        b=read.directions(x[0],changed).reshape(a.shape)
        np.testing.assert_array_equal(a[:,:,:7],b[:,:,:7])
        self.assertFalse(np.array_equal(a,b))


if __name__=='__main__':
    unittest.main()
