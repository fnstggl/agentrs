from unittest import TestCase
from .frontier import *
from .ambiguity import explain
from pathlib import Path
from .world import sample
from lab.merge_transducer import predict
import base64,json,lzma

class Frontier(TestCase):
    @classmethod
    def setUpClass(cls):
        path=Path(__file__).parent
        content=b''.join(p.read_bytes() for p in sorted(path.glob('final.xz.b64.*')))
        records=lzma.decompress(base64.b64decode(content)).splitlines()
        cls.r=next(r for r in map(json.loads,records) if r['seed']==5103 and r['kind']=='shift')
        cls.d=[(tuple(w),tuple(y)) for w,y in cls.r['paid'][:16]]
        cls.record=json.loads((path/'diagnosis.json').read_text())
    def test_replay(self):
        proof=explain(self.r,self.record)
        self.assertEqual([True,False],[v['exact']['equal'] for v in proof['checks']])
        self.assertEqual(len(proof['witness']),13)
    def test_hidden(self):
        s=seek(self.d)
        self.assertEqual(len(s['live']),4)
        for c in s['live']:
            self.assertEqual(c['hidden'],[(0,11)])
            for w,y in self.d:self.assertEqual(simulate(c['op'],c['rule'],c['taps'],w),list(y))
    def test_censor(self):
        self.assertEqual(query(seek(self.d,1),[])['status'],'incomplete')
    def test_no_stale_binding(self):
        s=seek(self.d)
        q=query(s,[])
        q['forecasts'][0][0]^=1
        with self.assertRaises(ValueError):retain(s,q,q['word'],self.record['extra'])
    def test_generic(self):
        # Test both generated operations. Three symbols are never first.
        data=[(0,1,2,3)+(0,)*8,(0,2,3,1)+(0,)*8,(0,3,1,2)+(0,)*8,(0,0,0,0)+(0,)*8]
        for op in catalog(Counter()):
            taps=[[i%2,(i//2)%2,1]+[0]*9 for i in range(4)]
            for r in (0,5,9):
                g=wrap(closure(op,taps,Counter()),r)
                rows=[(w,tuple(predict(g,w))) for w in data]
                options,_=invert(op,[(w,undo(y,r)) for w,y in rows],Counter(),128)
                self.assertIn(taps,options)
