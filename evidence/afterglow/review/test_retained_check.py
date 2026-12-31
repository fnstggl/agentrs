from collections import Counter
import unittest
import numpy as np

if __package__:
    from . import retained_check as proof
else:
    import retained_check as proof


def amend(v,code):
    """Second decoder, for spot-checking accepted states."""
    if code%2==0:
        return
    n=2 if v[0]==2 else 5
    pair,t=divmod(code//16,n)
    j,k=[(a,b)for a in range(5)for b in range(5)if a!=b][pair]
    op=code//4%4
    if op in (0,2,3):
        v[1+j],v[1+k]=v[1+k],v[1+j]
    if op in (1,2,3):
        if t in (0,1):
            v[6+j]=1+(v[6+j]+t)%3
        else:
            legal=[(l+j)%5 for l in (1,2,3,4)]
            old=legal.index(v[81+j])
            v[81+j]=legal[(old+t-1)%4]


class RetainedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.simulation=staticmethod(proof.pc.reader())
        cls.lib=proof.engine()
        cls.base=proof.read('practice',0)['valid']
        cls.record=proof.read('retained',0)['valid']

    def test_intervals(self):
        x,y,initial,_=proof.restart(0,self.base,self.simulation)
        bank,trace,costs,valid=proof.paths(self.lib,x,y,initial)
        for i in range(100):
            seen=set()
            for k in range(37):
                point=tuple(bank[i,k])
                self.assertEqual(point not in seen,valid[i,k])
                seen.add(point)
            for path in range(4):
                row=initial[i].tolist()
                for tick,code in enumerate(trace[i,path].tolist(),1):
                    amend(row,code)
                    if tick%25==0:
                        self.assertEqual(row,bank[i,3+8*path+tick//25].tolist())

    def test_controls(self):
        f,t,sw,risks,valid,receipt=proof.batch(
            0,self.base,self.record,self.lib,self.simulation,Counter())
        self.assertTrue(np.all(t[:,0]==0) and np.all(sw[:,0]==0))
        check=proof.validation(np.zeros((90,2)),(f,t,sw,risks,valid,receipt))
        for k in ('learning','exchange'):
            self.assertEqual(check[k]['index'],[0]*100)
        for w,r in zip(('unweighted','medoid','soft'),risks):
            expected=[min(np.flatnonzero(mask),key=lambda j:np.round(row[j],12))
                      for mask,row in zip(valid,r)]
            self.assertEqual(check[w]['index'],expected)

    def test_direct_ridge(self):
        source=proof.read('practice',0)['events'][0]
        tag=proof.read('retained',0)['receipts'][1]['event']
        group=proof.batch(0,source,tag,self.lib,self.simulation,Counter())
        f,t,s,_,valid,_=group
        state=proof.statistics(np.zeros((90,92)),group)
        design=np.vstack([f[valid],np.sqrt(3)*np.eye(90)])
        label=np.vstack([np.column_stack((t[valid],s[valid])),np.zeros((90,2))])
        ref=np.linalg.lstsq(design,label,rcond=None)[0]
        np.testing.assert_allclose(proof.coefficients(state),ref,atol=1e-11,rtol=1e-9)

    def test_committed_before_use(self):
        broken=dict(self.base,reply='not available')
        with self.assertRaisesRegex(ValueError,'future'):
            proof.batch(0,broken,dict(self.record,future='changed'),
                        self.lib,self.simulation,Counter())
