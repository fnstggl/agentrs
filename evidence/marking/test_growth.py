import unittest
import numpy as np
from .logic import release,restore
from .edits import flags,bank,target,apply,UNARY
from .bind import syntax
from .host import schedule,install
from .records import FIRST
from .judge import witness,reference
from .value import example
from lab.integer_batch import run


class Growth(unittest.TestCase):
    def test_product(self):
        for k in ('Sequence','Concurrent'):
            a=release(reference(FIRST,k))
            s=install(FIRST,k)[1]
            r=witness(a,s,a,FIRST,k,{})
            self.assertEqual((r['exact'],r['pairs'],r['tests']),(True,4,16384))
            self.assertEqual(len(witness(a,1-s,a,FIRST,k,{})['word']),1)

    def test_factors(self):
        words=schedule(FIRST,'uniform')
        v=flags(words)
        terms=bank(v,True)
        for j in (0,1,2):
            for z in (-1,0,12,24,156,UNARY,UNARY+11879):
                code=[2,100,j,z]
                q=release(syntax(code))
                vm=restore(q)
                a=apply(v,np.array([[2,100]]),np.array([z]),terms,j)
                b=np.packbits(run(vm,words),axis=1,bitorder='little')
                np.testing.assert_array_equal(a[0],b[:,0])
                if z>=UNARY:
                    sh=release(syntax(code,'sham'))
                    cut=release(syntax(code,'cut'))
                    self.assertEqual(q['units'],sh['units'])
                    self.assertEqual(q['units'],cut['units'])
                    np.testing.assert_array_equal(run(vm,words),run(restore(sh),words))

    def test_future(self):
        from .practice import collect
        x,y=collect(0,0)
        a=example(x[0],y[0],81)
        y[0,16:]^=1
        b=example(x[0],y[0],81)
        for k in ('features','rows','edits','coverage'):
            np.testing.assert_array_equal(a[k],b[k])
        self.assertTrue((a['loss']+b['loss']==128).all())
