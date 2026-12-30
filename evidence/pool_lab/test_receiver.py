from unittest import TestCase
from copy import deepcopy
from .receiver import learn,inputs,run,permute
from .slots import separate
from .check_receiver import inspect,partitions

class Receiver(TestCase):
    @classmethod
    def setUpClass(cls):
        laws=learn()
        cls.laws=laws
        cls.keys=[(p,b) for p in partitions() for b in range(1+int(max(p)<7))]
        cls.row=run(302,'alias',False,laws,inputs(laws))

    def test_intervention(self):
        for p in self.laws:self.assertIsNone(separate(p,permute(p)))
        self.assertEqual(inspect(self.row,self.keys)['intact_witness'],8)

    def test_corruption(self):
        for edit in ('missing','lie','graph','future','mask'):
            r=deepcopy(self.row)
            if edit=='missing':r['logs'].pop()
            if edit=='lie':r['logs'][3]['y']^=1
            if edit=='graph':r['cold']['restored'][0]='no'
            if edit=='future':r['logs'][1]['yes']+=1
            if edit=='mask':r['cold']['intact'][2]^=1
            with self.assertRaises(ValueError):inspect(r,self.keys)
