"""Synthetic challenges before committing the pair deployment."""
import unittest
import numpy as np
from lab.joint_credit import initialize
from lab.intervals import trace
from lab.rollup import orientation
from lab.interval_fit import fit
from work.route import canonical,digest
from .paired import pick,rank,ARMS,LIMITED,LEARNED
from .lessons import logs
from .trial import freeze


class Repair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = {s:initialize(s if s in ('shuffled','separate','blind') else 'live') for s in LEARNED}
        cls.x = logs(12279)[:16].tolist()
        cls.y = trace([['min',3,0],['add',0,5],['sub',2,1],['max',5,2],1,0],cls.x).tolist()

    def record(self,parent):
        loss = min(orientation(trace(parent,self.x),self.y)[1])
        return dict(prefix=digest(canonical([self.x,self.y])),
                    graphs={'local':freeze(parent)},local={'best_paid':loss})

    def test_pair(self):
        record = self.record([0,1,2,3,-1,2])
        out,bill = pick(self.x,self.y,record,self.models)
        self.assertEqual(digest(canonical(out['record'])),out['lock'])
        self.assertEqual(len(out['record']['pairs']),6)
        scores = out['actions']
        self.assertEqual(scores['full']['evaluated'],1536)
        for name in ARMS:
            row = out['graphs'][name]
            self.assertEqual(row,freeze(row['tree']))
            forecast = trace(row['tree'],self.x)
            self.assertEqual(min(orientation(forecast,self.y)[1]),scores[name]['paid'])
            self.assertGreaterEqual(scores[name]['paid'],scores['full']['paid'])
            if name in LIMITED:
                self.assertLessEqual(scores[name]['paid'],scores['single']['paid'])
                self.assertEqual(scores[name]['evaluated'],48)
        for pair in out['record']['pairs']:
            self.assertTrue(all(len(set(r['order']))==8 for r in pair['arms'].values()))
        with self.assertRaises(ValueError):
            pick(self.x,self.y[::-1],record,self.models)

    def test_replay(self):
        programs,info = fit(self.x,self.y)
        record = self.record(programs['local'])
        record['local'] = info
        self.assertEqual(pick(self.x,self.y,record,self.models)[0],
                         pick(self.x,self.y,record,self.models,True)[0])
        record['local']['best_paid'] += 1
        with self.assertRaises(ValueError):
            pick(self.x,self.y,record,self.models,True)

    def test_no_action(self):
        record = self.record(1)
        out,_ = pick(self.x,self.y,record,self.models)
        self.assertEqual(out['skip'],'raw')
        self.assertEqual(set(ARMS),set(out['actions']))
        self.assertTrue(all(r==freeze(1) for r in out['graphs'].values()))

    def test_order(self):
        np.testing.assert_array_equal(rank(np.ones(256)),np.arange(8))
        with self.assertRaises(ValueError):
            rank(np.full(256,np.nan))
