"""Disjoint small cases and negative checks for the independent camera reader."""
from collections import Counter
from copy import deepcopy
import json
import unittest
import numpy as np
if __package__:
    from . import read_world as W
    from .read_machine import Machine,lower
    from .read_deploy import score
    from .read_tape import verify,TARIFF
    from .read_alias import ceiling,witness,invisible
    from .read_flags import BITS,predictions,bounds
else:
    import read_world as W
    from read_machine import Machine,lower
    from read_deploy import score
    from read_tape import verify,TARIFF
    from read_alias import ceiling,witness,invisible
    from read_flags import BITS,predictions,bounds


def tape():
    s,a,b=W.world(117,'Clutch')
    x=W.OPEN+np.random.default_rng(881).integers(117,size=(30,8)).tolist()
    y=(W.signal(s,x)[0]*a+b+W.noise(117)).tolist()
    bill=dict(cpu=.1,wall=.2,kib=12345)
    seals=[W.sha([x[:i],y[:i],w])for i,w in enumerate(x)]
    return dict(g=117,k='Clutch',x=x,y=y,seals=seals,sha=W.sha([x,y]),cost=bill,
        replay=bill,ok=True,events=[{}for _ in x],**TARIFF)


class Camera(unittest.TestCase):
    def test_catalog(self):
        self.assertEqual(len(set(W.AXES)),24)
        self.assertEqual(W.AXES[0],(1,2,3))
        np.testing.assert_array_equal(W.MATRIX,W.matrices())
        np.testing.assert_array_equal(W.MATRIX[W.MUL],W.MATRIX[:,None]@W.MATRIX[None,:])
        self.assertFalse(np.array_equal(W.MUL,W.MUL.T))

    def test_bytecode(self):
        for k in W.KINDS:
            s=W.world(82,k)[0]
            raw=lower(s)
            m=Machine(raw)
            self.assertEqual(m.proof(s),5616 if k=='Clutch' else 2808)
            v,z=m.release(W.OPEN,W.goals(92),s)
            scalar=np.array([i for x in W.goals(92)for w in x.tolist()for i in W.scalar(s,w)])
            np.testing.assert_array_equal(z,scalar)
            np.testing.assert_array_equal(v,[W.scalar(s,w)for w in W.OPEN])
            ob=json.loads(raw)
            ob['nodes'][ob['out']][2][215]+=1
            with self.assertRaises(ValueError):
                Machine(W.binary(ob).decode()).proof(s)
        with self.assertRaises(ValueError):
            Machine(raw+'\n')
        with self.assertRaises(ValueError):
            lower([1,[True]*12,[],[]])

    def test_alias(self):
        p=[1,8]+[0]*10
        a=[3,p,[0]*12,[0]*12]
        b=[3,p,[0]*12,[0,0,1]+[0]*9]
        self.assertEqual(witness(a,b,True),[9,27,19])
        self.assertEqual(invisible(b),(list(range(3,13)),[]))
        c=deepcopy(a)
        c[2][3]=1
        self.assertEqual(witness(c,a,True),[])
        self.assertEqual(len(witness(a,[1,p,[],[]])),2)
        self.assertEqual(witness([1,[0]*12,[],[]],[3,[0]*12,[1]*12,[1]*12],True),[])
        d=deepcopy(b)
        d[2][0]=1
        for j in [1,2,3]:
            c=deepcopy(d)
            c[3][j-1]^=1
            self.assertTrue(witness(d,c))
        hold=[9,27,0,1,2,19]
        self.assertNotEqual(W.scalar(a,hold)[-1],W.scalar(b,hold)[-1])

    def test_cost_and_prefix(self):
        original=tape()
        verify(original,'fixture')
        for key in ['seals','sha','moves','x','y','replies']:
            t=deepcopy(original)
            if key in ('moves','replies'):
                t[key]+=1
            elif key=='seals':
                t[key][-1]=t[key][0]
            elif key=='sha':
                t[key]='0'*64
            else:
                t[key][-1][0]+=1
                t['sha']=W.sha([t['x'],t['y']])
            with self.assertRaises(ValueError):
                verify(t,'fixture')
        self.assertFalse(W.eligible(dict(cpu=4.,wall=4.,kib=512*1024),dict(cpu=1.1,wall=1.1,kib=1)))
        self.assertTrue(W.eligible(dict(cpu=5.,wall=5.,kib=512*1024)))

    def test_grade(self):
        t=tape()
        s,a,b=W.world(117,'Clutch')
        m=Machine(lower(s))
        paid,features=m.release(t['x'],W.goals(117),s)
        head=W.ols(paid[:16],t['y'][:16])
        slope,offset=np.polyfit(paid[:16].ravel(),np.ravel(t['y'][:16]),1)
        np.testing.assert_allclose(head,[slope,offset],atol=1.e-13)
        target=features*a+b
        area,hits,q=W.quality(head[0]*features+head[1],target)
        model=dict(sha=m.metadata['sha'],cost=t['cost'])
        d=dict(artifact=model['sha'],prefix=W.sha([t['x'][:16],t['y'][:16]]),fee=t['cost'],
               execution=t['cost'],head=head,hits=hits,ok=True,features=features.astype('<i2').tobytes().hex(),
               strata=area,q=q)
        score(t,model,16,paid,features,target,d,Counter())
        for field,value in [('head',[a,b]),('hits',hits-1),('q',.2),('ok',False),('features','00')]:
            with self.assertRaises(ValueError):
                score(t,model,16,paid,features,target,{**d,field:value},Counter())
        self.assertEqual(W.ols([1,1,1],[3.,2.,1.]),[0.,2.])
        self.assertEqual(ceiling(features,features,a),1.)
        self.assertAlmostEqual(ceiling(np.zeros(3,dtype=int),np.arange(-1,2),1),2/3)

    def test_flags(self):
        s,a,b=W.world(117,'Clutch')
        x=W.goals(82)[0][:7]
        for plane in (2,3):
            flags=BITS[[0,1,172,3178,4095]]
            result=predictions(s,plane,flags,x)
            for h,v in zip(flags,result):
                test=deepcopy(s)
                test[plane]=h[1:].tolist()
                np.testing.assert_array_equal(v,[W.scalar(test,w)for w in x.tolist()])
        f=np.array([[-1,1],[1,1],[0,-1]])
        probs=np.array([.2,.7,.1])
        upper=bounds(f,probs,1.08)[0]
        grid=np.linspace(-2,2,10001)
        z=np.maximum(0.,1.-abs(f[:,:,None]*1.08-grid)/2)
        self.assertAlmostEqual(upper,(z*probs[:,None,None]).sum(axis=0).max(axis=1).mean())
        low,high=bounds(f[:2],probs,1.08)
        self.assertTrue(low<=upper<=high)


if __name__=='__main__':
    unittest.main()
