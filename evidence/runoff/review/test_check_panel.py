"""Scalar and batch equivalence, padding and mutations of public records."""
from collections import Counter,defaultdict
from copy import deepcopy
from pathlib import Path
import unittest

if __package__:
    from . import check_panel as p
else:
    import check_panel as p

f=p.f


class TestPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _,cls.data=p.read(Path('runoff'))

    def test_ragged(self):
        x=[[16],[16,16],[16,16,0],[34,16,1],[34,16,16,34]]+f.goals(82011)[:7]
        models=[f.draw(82011,k)[0] for k in f.KINDS]
        models.append(['Transit',[2,6,4,4,4,4,4,4],[[0,1],[2,3],[4,5],[6,7]]])
        values,hist=p.paths(models,x)
        for i,m in enumerate(models):
            vm=p.machine(f.assemble(m),x)
            for j,line in enumerate(x):
                prefix=f.trace(m,line)
                self.assertEqual(values[i,j],prefix[-1])
                self.assertEqual(vm[j,:len(line)].tolist(),prefix)
                self.assertEqual(hist[i,j,:len(line)].tolist(),prefix)
        self.assertEqual(values[-1,:3].tolist(),[0,0,8])

    def test_changes(self):
        r=self.data['013.buy']
        p.tape(r['data'],r['ix'],Counter())
        for field in ('menu','forecast','indices','selected','commit'):
            d=deepcopy(r['data'])
            d['events'][0][field]=None
            with self.assertRaises(ValueError):
                p.tape(d,r['ix'],Counter())

    def test_grades(self):
        a,b,c=[self.data[f'000.{k}'] for k in p.PHASES]
        key=a['ix']
        for field in ('score','gain','predictions'):
            graded=deepcopy(c['data'])
            rec=graded['steps']['16']['mass']['fits']['16']
            rec[field]=[0,0.] if field=='score' else 0
            with self.assertRaises(ValueError):
                p.assess(a['data'],b['data'],graded,key,Counter(),defaultdict(list))


if __name__=='__main__':
    unittest.main()
