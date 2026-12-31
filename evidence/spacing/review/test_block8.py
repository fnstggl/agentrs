"""Verify every eight-column subset by a separate minimum cover search."""
from itertools import combinations
from pathlib import Path
import base64
import json
import lzma
import unittest
if __package__:
    from . import block8 as b
else:
    import block8 as b


class TestBlock8(unittest.TestCase):
    def test_edges(self):
        self.assertEqual(len(b.FOUR),70)
        masks=[0,(1<<70)-1,1,1+(1<<69)]
        chosen,loss=b.solve([[bool(m&(1<<j)) for j in range(70)] for m in masks])
        self.assertEqual(chosen.tolist(),[255,7,247,119])
        self.assertEqual(loss.tolist(),[0,5,1,2])

    def test_all(self):
        quartets=list(combinations(range(8),4))
        omitted=sorted(range(256),key=lambda m:(m.bit_count(),-m))
        cover={m:sum(1<<j for j,q in enumerate(quartets) if any(m>>i&1 for i in q)) for m in omitted}
        here=Path(__file__).parent
        src=lzma.decompress(base64.b64decode((here/'block8.json.xz.b64').read_bytes()))
        report=json.loads((here/'block8.json').read_bytes())
        self.assertEqual(report['sha'],b.w.sha(src))
        total=blocks=0
        for outcome,item in zip(json.loads(src),report['rows'],strict=True):
            self.assertEqual((outcome['key'],outcome['kind']),(item['key'],item['kind']))
            histogram=[0]*6
            for ids,group in outcome['pairs']:
                self.assertEqual(len(ids),2)
                self.assertEqual(len(group),16)
                for hexmask,choice in group:
                    self.assertEqual(len(hexmask),18)
                    m=int(hexmask,16)
                    least=next(v for v in omitted if cover[v]&m==m)
                    self.assertEqual(choice,255^least)
                    histogram[least.bit_count()]+=1
                    total+=least.bit_count()
                    blocks+=1
            self.assertEqual(histogram,item['histogram'])
            self.assertEqual(sum(i*v for i,v in enumerate(histogram)),item['bound'])
        self.assertEqual(blocks,15360)
        self.assertEqual(total,report['summary']['pooled']['bound'])


if __name__=='__main__':
    unittest.main()
