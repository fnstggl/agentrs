from collections import Counter
from unittest import TestCase
from lab.stream_session import cold,build,run,predict,fit
from lab.stream_trial import sample
from lab.stream_synth import compile_roles,RETURN,initial,distinguish
from lab.stream_panel import packet,grade
import json

class Structural(TestCase):
    def test_local(self):
        g=[[2,0,0,1],[2,0,1,1],[RETURN]*4]
        t,y=compile_roles(2,(g,[0,1,RETURN]))
        self.assertEqual(t,[[2,0,0,1],[3,0,1,1],[0]*4,[1]*4])
        self.assertEqual(y,[0,1,0,1])
        t2=[z[:] for z in t]
        t2[3][0]=0
        w=distinguish((t,y),(t2,y),Counter())
        self.assertEqual(w,(3,0,0))
    def test_twins(self):
        first=[]
        for kind in ('escape','nest'):
            b,d,q=sample(654,kind)
            g,rows,c,e,_=run(b,d,q,12,[0,1,1,1,1])
            first.append((e[0],rows[8][0]))
            self.assertEqual(g,cold(b,rows,12,'stream')[0])
            build(b,g,rows)
        self.assertEqual(*first)
    def test_receipts(self):
        w=[0,1,1,1,1]
        r=json.loads(json.dumps(packet(555,'nest',w,w)))
        grade(r)
        self.assertEqual(r['bill']['live']['letters'],128)
        self.assertEqual(r['bill']['library']['attempted'],17525)
        self.assertEqual(r['bill']['live']['paid']+r['bill']['live'].get('passive',0),8)
        r['data'][-1][1][-1]^=1
        with self.assertRaises(ValueError):
            grade(r)
