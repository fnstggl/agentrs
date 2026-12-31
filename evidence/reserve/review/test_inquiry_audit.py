"""Safety and pre-reply challenges for the investigation reader."""
from copy import deepcopy
import unittest
import numpy as np
if __package__:
    from . import inquiry_audit as a
else:
    import inquiry_audit as a


class Inquiry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit=a.paid.read(a.ROOT/'prices-learned.json.gz')[0]
        cls.model=a.paths.load(a.CACHE/'frozen')[0,'real',12][0]
        cls.row=a.paths.records('tapes-two')[0]

    def test_blind(self):
        for n in (3,9,10,15,16,31):
            answer=a.decide('blind',self.row['x'][:n],None,self.fit,None)
            self.assertEqual(answer,a.decide('blind',[None]*n,[],self.fit,None))
            self.assertEqual(answer[1]['offered'],4)
            np.testing.assert_array_equal(a.menu_words(n,True),a.menu_words(n)[:4])

    def test_complement(self):
        for n in (3,16,31):
            x,y=self.row['x'][:n],self.row['y'][:n]
            reverse=[[1-r for r in row] for row in y]
            ans=a.decide('two',x,y,self.fit,self.model)
            self.assertEqual(ans,a.decide('two',x,reverse,self.fit,self.model))

    def test_corrupt(self):
        for kind in ('selected word','paid reply','menu alternatives','pre-response'):
            row=deepcopy(self.row)
            if kind=='selected word':
                row['x'][3][0]=0
            elif kind=='paid reply':
                row['y'][3][6]^=1
            elif kind=='menu alternatives':
                row['log'][3]['work']['actions']['one']^=1
            else:
                row['log'][3]['before']='wrong'
            with self.assertRaisesRegex(ValueError,kind):
                a.check_tape('two',row,self.fit,self.model)

    def test_conditional_bound(self):
        panel=a.paths.records('tapes-one')
        item,=a.omissions('one',panel)
        self.assertEqual([item[k] for k in ('h','role','choices','comparisons','longest')],
                         [1,14,22,231,6])

    def test_support(self):
        exposure=a.coverage(a.paid.OPEN+[[1,1,2,2,3,3],[1,1,2,2,3,3],[2,3,4,2,3,4]])
        self.assertEqual(exposure['doubled'],1)
        self.assertEqual(exposure['roles'],4)
        self.assertEqual(exposure['cooccurring'],5)
