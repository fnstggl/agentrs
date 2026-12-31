"""Synthetic challenges for the proposal reader. No measured cases required."""
import copy
import unittest
import numpy as np
import torch
from lab.compose_log import write
from lab.induce import Writer
if __package__:
    from . import writer_check as check
else:
    import writer_check as check

p,m=check.path,check.m


class Challenge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(381276)
        cls.x=np.array(m.draw(385570,16,8))
        cls.y=cls.x[...,2]-cls.x[...,4]
        cls.seeds,cls.record=write(cls.x,cls.y,'flat')

    def test_forecasts(self):
        for control in ('flat','correlation',Writer(0).eval()):
            seeds,plan=write(self.x,self.y,control)
            label,network=(control,None) if type(control) is str else ('synthetic',control)
            trees,bill=p.replay(self.x,self.y,label,plan['choices'],network)
            self.assertEqual(trees,seeds)
            self.assertEqual((bill['slates'],bill['windows'],bill['replayed_logits']),(768,192,68000))

    def test_eligibility(self):
        mask=p.legality([[[ 'lag', 0],1,1]],3,[0],True)[0]
        moves=p.menu(3)
        for ok,(op,a,b) in zip(mask,moves,strict=True):
            self.assertEqual(ok,1<=op<=5 and a!=0)
        pair=p.legality([[1,1]],2,[0],False)[0]
        self.assertEqual(pair.sum(),5)
        self.assertTrue(np.all(p.menu(2)[pair,1]!=p.menu(2)[pair,2]))

    def test_mutations(self):
        for fault in ('raw','budget','digest','legal_rerank'):
            plan=copy.deepcopy(self.record['choices'])
            first=plan[0]
            if fault=='raw':
                first['chosen'][0]=0
            if fault=='budget':
                first['eligible']-=1
            if fault=='digest':
                first['logits']='1'*64
            if fault=='legal_rerank':
                first['chosen'][0]=7 if first['chosen'][0]!=7 else 8
            with self.assertRaises(ValueError):
                p.replay(self.x,self.y,'flat',plan)
        with self.assertRaises(ValueError):
            p.replay(np.vstack([self.x,self.x]),np.vstack([self.y,self.y]),'flat',self.record['choices'])

    def test_duplicate_provenance(self):
        seeds=[self.seeds[0]]*96
        values=np.stack([m.arithmetic(t,self.x) for t in seeds])
        y=values[0]
        info=dict(restarts=2,rounds=18,injected=192,merged=2904+4,
                  random=2904,retained=100,enumerated=89970,evaluations=91000,
                  attempts=102000,node_rows=24000000,
                  survivors=seeds[:1],costs=[0],signs=[1])
        p0=dict(winner=0,signs=[1]*96,costs=[0]*96)
        info['provenance']=dict(offered=96,tokens=1440,unique=1,attempts=192,
            evaluations=2,duplicates=190,rejected=0,costs=[0]*96,signs=[1]*96,
            best_index=0,best_cost=0,preexisting=0,new_scored=2,pruned=0,admitted=2,
            admitted_unique=1,admitted_by_restart=[[0],[0]],last_by_restart=[[0],[0]],
            exact=[0],exact_admitted=[0],archive_indices=[0],survivor_indices=[0],
            winner_index=0,final_is_seed=True)
        # Isolate the downstream membership logic from the native-counter validator.
        from unittest.mock import patch
        with patch.object(check.r,'survivors',return_value={}):
            self.assertEqual(check.provenance(self.x,y,info,p0,seeds,values)['returned'],1)
            for key,wrong in [('duplicates',189),('admitted_by_restart',[[1],[0]]),
                              ('winner_index',1),('archive_indices',[]),('best_index',95)]:
                damaged=copy.deepcopy(info)
                damaged['provenance'][key]=wrong
                with self.assertRaises(ValueError):
                    check.provenance(self.x,y,damaged,p0,seeds,values)


if __name__=='__main__':
    unittest.main()
