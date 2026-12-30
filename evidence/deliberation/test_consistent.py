from unittest import TestCase
from collections import Counter
from consistency import Relations,Exhausted
from consistent import Editor
from memory import Program
from prepare import load
from audit import load_data
from panel import grade

class Checks(TestCase):
    def test_cycle(self):
        # No variable is individually determined, but closing a cycle refutes it.
        f=Relations()
        for a,b in [(0,1),(1,2)]:
            f.append([a,b],[[1,0],[0,1]])
        c=Counter()
        self.assertEqual(len(list(f.search(int,c))),2)
        f.append([0,2],[[1,0],[0,1]])
        self.assertEqual(list(f.search(int,c)),[])
        self.assertEqual(c['reuse'],2)
    def test_sharing(self):
        f=Relations()
        f.append([2,3],[[0,1],[0,1]])
        self.assertFalse(list(f.search(lambda i:0,Counter())))
        self.assertEqual(list(f.search(int,Counter())),[{2:0,3:1}])
        with self.assertRaises(Exhausted):
            list(f.search(int,Counter(),limit=0))
    def test_live(self):
        e=Editor([([0]*8,list(range(8)))],load()[0])
        old=e.export()
        e.pay([0,3],[0,0])
        w,p=e.ask(33)
        self.assertGreater(len(set(p)),1)
        with self.assertRaises(ValueError):
            e.export()
        e.pay(w,p[-1])
        new=e.export()
        self.assertNotEqual(old,new)
        self.assertEqual(Program.load(new).run(w),list(p[-1]))
    def test_failed_rejects_old(self):
        e=Editor([([0]*8,list(range(8)))],None)
        e.export()
        with self.assertRaises(ValueError):
            e.pay([0,1],[2,9])
        with self.assertRaises(ValueError):
            e.export()
    def test_preserved_falsifier(self):
        # Only 16 already paid traces. Never consult held-out labels or donor.
        rec=load_data('proofs')[1]['rows'][7]
        e=Editor(rec['prefix'],load()[0])
        for _,w,v in rec['logs']['live']['events']:
            e.pay(w,v)
        raw=e.export()
        rows,truth=zip(*e.obs.tape)
        y=grade(rows,[raw])[0]
        self.assertEqual(y.tolist(),list(truth))
        self.assertGreater(e.counts['joint_rejections'],0)
