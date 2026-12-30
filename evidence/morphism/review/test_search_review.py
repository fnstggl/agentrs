"""Reader regressions with deterministic synthetic parameters and tiny public rows."""
from copy import deepcopy
import unittest

if __package__:
    from . import search_review as r
else:
    import search_review as r


class Search(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        r.torch.set_num_threads(1)
        cls.base=dict(graph=[[0,1,0,0],[0,1,0,0]],labels=[0,1])
        cls.rows=[([0],[0,1]) for _ in range(16)]
        cls.net={}
        for name,incoming,outgoing in (('encode.0',32,64),('encode.2',64,32),
                                       ('predict.0',64,32),('predict.2',32,1)):
            cls.net[name+'.weight']=r.torch.zeros((outgoing,incoming))
            cls.net[name+'.bias']=r.torch.zeros(outgoing)

    def test_tied_order_and_edge_only(self):
        _,z,_=r.request(self.base,self.rows,self.net)
        self.assertEqual([s[0][0] for s in z['memory']],['edge','state'])
        self.assertEqual(z['selected'],[['edge',0,0,1,'end']])
        self.assertEqual((z['tested'],z['solved'],z['steps']),(2,2,64))
        _,only,_=r.request(self.base,self.rows,self.net,arm='edges')
        self.assertEqual(only['memory'],[z['selected']])
        self.assertEqual((only['tested'],only['solved'],only['rejected']),(2,1,1))

    def test_future_labels_excluded(self):
        before=r.primary(self.base,self.rows,self.net)[0]
        later=deepcopy(self.rows)
        later[8][1][-1]=0
        after=r.primary(self.base,later,self.net)[0]
        self.assertEqual(before[0],after[0])
        self.assertNotEqual(before[1]['rows'],after[1]['rows'])

    def test_shortcut(self):
        paid=[([1],[1,0])]
        v,z,_=r.request(self.base,paid,None)
        self.assertTrue(z['compatible'])
        self.assertEqual(v.head,[1,0])
        self.assertEqual((z['best'],len(v.errors),z['tested']),(0,2,0))

    def test_signature(self):
        _,z,_=r.request(self.base,self.rows,self.net)
        after=deepcopy(z)
        after['levels'][0]['logits']='0'*64
        self.assertNotEqual(r.tag(z),r.tag(after))
        with self.assertRaisesRegex(ValueError,'levels'):
            r.match(z,after,'diagnostic')

    def test_reachability(self):
        g=((1,1,0,0),(0,1,0,0))
        equivalent=((2,1,0,0),(0,1,0,0),(0,1,0,0))
        self.assertTrue(r.equal_behavior((g,(0,1)),(equivalent,(0,1,1))))
        self.assertFalse(r.equal_behavior((g,(0,1)),(equivalent,(0,1,0))))
        self.assertEqual(r.feasible(self.base,self.rows,[],(equivalent,(0,1,1))),(True,True))
        # No second conflict permits an additional outgoing write on the copy.
        unmet=(equivalent[0],equivalent[1],(1,1,0,0))
        self.assertEqual(r.feasible(self.base,self.rows,[],(unmet,(0,1,1))),(False,False))


if __name__=='__main__':
    unittest.main()
