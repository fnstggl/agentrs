import unittest
import numpy as np
from lab.baselines import suite,train_scripts
from lab.worlds.pairs import twins
from lab.worlds.bench import READ,press,STOP
from lab.oracle import support
from lab.deploy import Challenge
from lab.run import episode,replay
from lab.cost import Meter
from lab.simulate import Model
from lab.heads import model


class Comparators(unittest.TestCase):
    def test_actions(self):
        m=Meter()
        data=train_scripts(192,32,m)
        planner=Model(model(1))
        for j in range(6):
            planner.counts[j,1<<j]=1
        opts=suite(data,planner,m,2)
        self.assertTrue({'random','fixed','fitted','nearest','correlation','entropy','replan'}<=set(opts))
        arms={}
        for hidden in [0,1]:
            pair=twins(25,hidden=bool(hidden))
            for k,a in opts.items():
                b=Challenge(pair[0],support(pair),4)
                r=episode(b,a,m)
                self.assertTrue(replay(r,a))
                self.assertEqual(r['cost'],r['counters']['fees'])
                arms[k,hidden]=[q['prediction'] for q in r['log']]
        for k in ('fixed','random','nearest','fitted','correlation'):
            self.assertEqual(arms[k,0],arms[k,1])
        self.assertGreater(m.bill().simulations,0)
