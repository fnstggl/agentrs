import unittest,json
from residual_lab.challenge import build,Margins,solve,predict,research
from residual_lab.independent import unarchive
from residual_lab.witness import demo
from residual_lab.yoked_report import summary
from pathlib import Path

class Live(unittest.TestCase):
    def test_opponents(self):
        start=[((0,),0),((1,),0)]
        prior,b=solve(start)
        offers=((1,0),(0,1))
        v,_,opponents,_=build(start,prior,offers,[(1,1,0)])
        for idx,(g,b) in enumerate(opponents):
            self.assertEqual(predict(g,[(0,),(1,),offers[idx]]),(0,0,1-v[idx]))
    def test_channel(self):
        train,*logs=unarchive('residual_lab/witness.xz.b64')
        p=Margins(),Margins()
        for m,z in zip(p,train['weights']):m.w={tuple(k):v for k,v in z}
        a,g=demo(p,0,'live',1)
        b,_=demo(p,0,'sever',1)
        c,_=demo(p,0,'live',1000)
        self.assertEqual(a['records'][0]['prior'],b['records'][0]['prior'])
        self.assertEqual(a['records'][0]['alternatives'],b['records'][0]['alternatives'])
        self.assertEqual(a['paid'][:8],b['paid'])
        self.assertEqual(a['paid'][:8],c['paid'])
        self.assertGreater(len(a['paid']),8)
        self.assertNotEqual(a['records'][0]['prior'],a['artifact'])
        self.assertEqual(predict(g,[w for w,y in a['paid']]),tuple(y for w,y in a['paid']))
    def test_arms(self):
        self.assertEqual(summary(),json.loads(Path('residual_lab/yoked.json').read_text()))
