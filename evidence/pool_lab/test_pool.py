import unittest
import json
from . import device,slots,route,audit
from .screen import LRU,deploy

WRONG=((1,2,3),(1,0,2),(0,2,1),(0,1,2))
class Tests(unittest.TestCase):
    def test_disproof(self):
        word=slots.separate(WRONG,LRU)
        self.assertEqual(len(word),7)
        self.assertEqual(word,(0,1,2,0,1,3,2))
        self.assertEqual(route.local(WRONG,word),1)
        self.assertEqual(device.trial(word,(0,),False,0),0)
        self.assertEqual(device.trial(word,(0,),False,0,'memo'),0)
        before=[];after=[]
        def run(answers,flip):
            def ask(w):
                answers.append(w)
                return device.trial(w,(0,),False,0,'memo')^int(flip and len(answers)==11)
            return slots.discover(ask)
        good,m=run(before,False)
        bad,b=run(after,True)
        self.assertEqual(before,after)
        self.assertEqual(m['receipts'][:10],b['receipts'][:10])
        self.assertIsNone(slots.separate(good,LRU))
        self.assertIsNone(slots.separate(bad,WRONG))
        self.assertTrue(slots.separate(bad,good))

    def test_projection(self):
        words=route.offers()[::7]
        V,_=route.matrix(words,LRU)
        for i in (0,1,19,812,3456,route.BASE):
            p=slots.Program.load(route.artifact(i,LRU))
            self.assertEqual([p.run(w)[-1] for w in words],V[:,i].tolist())

    def test_transfer_is_computation(self):
        word=slots.separate(WRONG,LRU)
        probes=[(w,device.trial(w,(0,),False,0)) for w in [(0,1),(0,0)]]
        good=slots.emit(LRU,(0,)*8,False)
        bad=slots.emit(WRONG,(0,)*8,False)
        scores=deploy(dict(live=good,cut=bad,restored=good),probes,[word])
        self.assertEqual(scores['live'],scores['restored'])
        self.assertNotEqual(scores['cut'][2],scores['live'][2])

    def test_evidence(self):
        self.assertEqual(len(route.CANDIDATES),8279)
        self.assertEqual(len(list(slots.patterns(6))),261)
        self.assertEqual(audit.limits()['support'],3844)
        with self.assertRaises(ValueError):device.trial((-1,),(0,),False,0)
        with self.assertRaises(ValueError):device.trial((512,),(0,),False,0)
        with self.assertRaises(ValueError):device.trial(('SELECT 3',),(0,),False,0)
