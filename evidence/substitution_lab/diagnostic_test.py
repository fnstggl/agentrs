from .bindings import *
from .induction import witness,erase
from lab.merge_transducer import predict
from pathlib import Path
import base64,json,lzma,unittest

def donors():
    raw=Path(__file__).with_name('donors2.jsonl.xz.b64').read_bytes()
    return [json.loads(t)['model'] for t in lzma.decompress(base64.b64decode(raw)).splitlines()]

class Test(unittest.TestCase):
    def test_splits(self):
        for m in donors():
            def value(w):
                i=0
                for x in w:i=m['H'][i][x]
                return m['Y'][i]
            for s in m['splits']:
                a,b=s['left'],s['right']
                for q in m['tests'][:len(s['before'])]:self.assertEqual(value(a+q),value(b+q))
                self.assertNotEqual(value(a+s['test']),value(b+s['test']))
            self.assertIsNotNone(witness(m,erase(m)))
    def test_paths(self):
        for m in donors():
            t,y,p=catalog(m)
            for w in p:
                for j in range(len(y)):
                    i=j
                    for a in w:i=m['H'][i][a]
                    self.assertEqual(i,t[p[w],j])
    def test_bind(self):
        for m in donors():
            t,y,p=catalog(m)
            # Opaque synthetic command mapping, no target records.
            x,xz,j,k,s,r=map(p.get,[(0,),(1,0),(2,),(3,),(3,2),(2,0)])
            entry=(0,(x,xz,j,k,s,r),1)
            g=table([(t,y,p)],entry)
            old=[[(i^int(a!=1),i^int(a==1)) for a in range(6)] for i in (0,1)]
            w=[(0,1,1,0)*3]*8+[(0,1,2,3,4,5)*2,(2,5,1,4,3,0)*2]
            rows=[(q,predict(g,q)) for q in w]
            live,bill=bank([(t,y,p)],rows,old)
            self.assertIn(entry[1],[h for j,h,u in live])
            self.assertEqual(live,prune([(t,y,p)],live,rows,Counter()))
