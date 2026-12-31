import unittest
from copy import deepcopy
import numpy as np
from . import cuts,grade,host,diagnose as d,service,reuse,late,results
from .records import read,FIRST,digest,canonical


class Diagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t=read('buy-probe')[FIRST,'Clutch']
        cls.late=read('late')[FIRST,'Clutch']

    def test_prefix(self):
        t=self.t
        a=d.partial(lambda w,i:t['y'][i])
        for k in ('x','y','events'):
            self.assertEqual(a[k],t[k][:16])

    def test_linkage(self):
        t=self.t
        x,y=t['x'],deepcopy(t['y'])
        for m in ('increment','cache','fast'):
            *_,s=service.issue(x[:16],y[:16],m,b'')
            y[0][0]+=1.
            self.assertRaises(ValueError,service.issue,x[:20],y[:20],m,s)
            y[0][0]-=1.
            self.assertRaises(ValueError,service.issue,x[:16],y[:16],m,s)

    def test_transfer(self):
        s=host.device(996,'Clutch')[0]
        msg=reuse.strip(s)
        self.assertEqual(len(msg),4)
        self.assertEqual(msg,reuse.flip(reuse.flip(msg)))
        self.assertRaises(ValueError,reuse.place,s,msg+b'x')
        t=reuse.place(s,msg)
        for j,key in enumerate(reuse.SLOTS):
            self.assertEqual([t[i][key-1] for i in (2,3)],[s[i][j]for i in (2,3)])
        self.assertEqual(s[1],t[1])

    def test_coding(self):
        x=np.random.default_rng(81).integers(117,size=(120,16))
        for k in ('Frame','Clutch'):
            s=host.device(31,k)[0]
            p=[cuts.intervene(s,m)for m in ('original','sham','cut','restored')]
            a,b,c,z=[grade.counts(v['raw'],x) for v in p]
            self.assertNotEqual(p[0]['raw'],p[1]['raw'])
            self.assertTrue(np.array_equal(a,b))
            self.assertTrue(np.array_equal(a,z))
            self.assertFalse(np.array_equal(a,c))
            self.assertEqual(p[0],p[3])

    def test_last_eight(self):
        r=self.late
        a=r['arms']
        v=r['tapes']['real']
        old=a['start']['body']['s']
        x,y=v['x'],deepcopy(v['y'])
        self.assertEqual(a['frozen']['body'],a['start']['body'])
        b,w=late.issue(x,y,old,'reopen')
        self.assertEqual(b,a['reopen']['body'])
        self.assertEqual(w,a['reopen']['work'])
        y[24:]=(grade.counts(b['raw'],x[24:])*(-1.0)).tolist()
        _,change=late.issue(x,y,old,'reopen')
        self.assertNotEqual(change['passes'],w['passes'])
        self.assertNotEqual(change['input'],w['input'])
        self.assertEqual(b['s'],a['fresh']['body']['s'])
        self.assertEqual(a['start']['work']['input'],digest(canonical([x[:16],y[:16]])))

    def test_bad_link(self):
        t=self.t
        z=read('hub-probe')[FIRST,'Clutch']['arms']['hub']
        r=read('grade-hub-probe')[FIRST,'Clutch']['arms']['hub']['32']
        results.check(t,z,r,32)
        for q in (dict(r,artifact=''),dict(r,ok=False),dict(r,q=1.),dict(r,prefix='')):
            self.assertRaises(ValueError,results.check,t,z,q,32)
