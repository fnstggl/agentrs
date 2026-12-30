import json,unittest,copy
import numpy as np
from timing.regrade import check,load,truth,eval_tree
from lab.reopen_merge import solve,originals
from lab.merge_writer import emit
from lab.graph import Program

class TestAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.row=load('timing/7110.xz.b64')[6]
        assert cls.row['kind']=='join'
    def test_score_mutants(self):
        check(self.row)
        def status(z):z['16']['live']['correct']+=1
        def over(z):z['buy']['blind']['rows'].append([1,1])
        def flip(z):z['buy']['live']['rows'][2][1]+=1
        def graph(z):z['32']['live']['vm']='spoof'
        def lie(z):z['16']['ordinary']['head'][1]+=1
        def swap(z):z['graphs']['live']=z['graphs']['initial']
        def rows(z):z['later'][0],z['later'][2]=z['later'][2],z['later'][0]
        def zero(z):z['32']['restart']['output']='zero'
        for fn in [status,over,flip,graph,lie,swap,rows,zero]:
            r=copy.deepcopy(self.row)
            fn(r)
            with self.subTest(f=fn.__name__),self.assertRaises(AssertionError):check(r)
    def test_reopening(self):
        r=self.row
        assert len(originals())==15426
        t,w,mode=solve(r['start']+r['buy']['live']['rows'])
        assert mode=='join'
        p=Program.load(emit(t))
        y=truth(r['seed'])[0][r['kind']]
        np.testing.assert_array_equal(p.run(list(range(4096))),y)
        np.testing.assert_array_equal(eval_tree(t),y)
    def test_unchanged(self):
        r=load('timing/7110.xz.b64')[1]
        t,w,mode=solve(r['start']+r['buy']['live']['rows'])
        assert mode=='old' and w['paired']==0
        np.testing.assert_array_equal(eval_tree(t),truth(r['seed'])[0]['keep'])
