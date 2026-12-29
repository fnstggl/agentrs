import unittest
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
from lab.train import recurrent
from lab.rollout import collect,panel,Agent
from lab.heads import model
from lab.cost import Meter
from lab.run import episode,replay
from lab.deploy import Challenge
from lab.oracle import support
from lab.worlds.pairs import twins


class Training(unittest.TestCase):
    def test_actor_parity(self):
        w=model(777)
        rows=panel(99,12,2)
        trace=collect(w,rows,Meter())
        for j,box in enumerate(rows):
            r=episode(box,Agent(w))
            self.assertEqual(r['quality'],trace.quality[j])
            self.assertEqual(r['cost'],trace.price[j])
            self.assertEqual([v['prediction'] for v in r['log']],trace.logs[j])
            self.assertTrue(replay(r,Agent(w)))
        reverse=collect(w,rows[::-1],Meter())
        self.assertEqual(trace.logs,reverse.logs[::-1])

    def test_train(self):
        with TemporaryDirectory() as d:
            results=[recurrent(99,shuffled=s,save=Path(d),limits=(0,32,64),size=16)
                     for s in (False,True)]
            self.assertEqual(len(list(Path(d).glob("*.npz"))),6)
            self.assertEqual(results[0]['snapshots'][0],results[1]['snapshots'][0])
            self.assertNotEqual(results[0]['snapshots'][-1]['hash'],results[1]['snapshots'][-1]['hash'])
            for row in results:
                self.assertEqual(row['train']['updates'],8)
                self.assertEqual(row['train']['fits'],64)
                self.assertEqual(row['train']['readings']*30+20*row['train']['resets']+
                                 5*row['presses'],row['train']['fees'])
