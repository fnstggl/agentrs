import unittest
from lab.propose import edit,apply,errors
from lab.export import compile_table
from lab.cost import Meter
from word_exact import _compare

class Generate(unittest.TestCase):
    def test_generation(self):
        a=dict(graph=[[0,0,0,0]],labels=[0])
        signal=[((2,1),(0,1,0))]
        m=Meter()
        attempted=list(edit(a,signal,m,limit=60))
        self.assertEqual(m.bill().proposals,len(attempted))
        self.assertGreater(m.bill().rejected,0)
        self.assertTrue(all(r.get('reason') for r in attempted if r['candidate'] is None))
        target=dict(graph=[[0,0,1,0],[0,0,1,0]],labels=[0,1])
        hits=[r for r in attempted if r['candidate'] and _compare(target,r['candidate'])['exact']]
        self.assertTrue(hits)
        self.assertEqual(hits[0]['candidate'],apply(a,iter(hits[0]['tokens'])))
        self.assertEqual(errors(hits[0]['candidate'],signal),[])
        self.assertEqual(errors(a,signal)[0][:3],(0,2,0))
        self.assertEqual(a['graph'],[[0]*4])
        self.assertNotEqual(list(edit(a,[((1,),(0,1))],Meter(),4))[0]['tokens'],
                            list(edit(a,signal,Meter(),4))[0]['tokens'])
        with self.assertRaises(ValueError):
            apply(a,iter(['edge',0,0,1,'end']))
