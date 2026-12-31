import unittest
import numpy as np
from . import live,port,host,grade
from .compile import emit
from .learn import init
from .records import FIRST,read,canonical,digest


class Edits(unittest.TestCase):
    def test_edits(self):
        for k in ('Keep','Window','Motion'):
            sp,h=host.device(821,k)
            a,s,c,r=(emit(sp,z) for z in (None,'sham','cut',None))
            x=host.goals(821)
            self.assertEqual(a,r)
            self.assertEqual(c['work'],s['work'])
            self.assertEqual(c['cells'],s['cells'])
            y=grade.predict(a['raw'],x)
            np.testing.assert_array_equal(y,grade.predict(s['raw'],x))
            cut=grade.predict(c['raw'],x)
            np.testing.assert_array_equal(y[:,:,1],cut[:,:,1])
            if k=='Keep':
                self.assertEqual(a,s)
                self.assertEqual(a,c)
            else:
                self.assertGreater((y!=cut).sum(),0)
                expected=[[0,0,sp[0][2]],sp[1]]
                np.testing.assert_array_equal(cut,grade.predict(emit(expected)['raw'],x))

    def test_separation(self):
        t=read('buy-uniform')[FIRST,'Motion']
        x,y=t['x'][:16],t['y'][:16]
        w=init(1)
        a,l=live.search(x,y,w,'live')
        _,p=live.search(x,y,None,'loss')
        self.assertEqual(l['path'][0]['offers'],p['path'][0]['offers'])
        self.assertNotEqual(l['path'][0]['scores'],p['path'][0]['scores'])
        self.assertEqual(l['read'],digest(canonical([x,y])))
        self.assertEqual(len(l['path']),6)
        self.assertTrue(all(z['unique']<=z['raw']<=430 for z in l['path']))
        self.assertEqual(live.search(x,y,w,'live'),(a,l))
