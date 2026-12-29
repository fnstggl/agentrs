import unittest
from lab.agent import step,witness,train
from lab.cost import Meter
from lab.export import materialize
from lab.graph import Program
from word_exact import _compare


class Link(unittest.TestCase):
    def test_fork(self):
        m=Meter()
        est=train(m)
        choices=[]
        for side in (0,1):
            base,past,offers,goal,run,target=witness(3,side)
            records=[]
            def paid(w):
                self.assertEqual(len(records),1)
                self.assertNotIn('reply',records[0])
                self.assertEqual(records[0]['selected'],w)
                return run(w)
            result=step(base,past,offers,goal,est,paid,m,records.append)
            self.assertEqual(records[0]['selected'],(3,3))
            self.assertEqual(result['reply'],run((3,3)))
            p=Program.load(result['artifact'])
            check=materialize(p,2)
            self.assertTrue(_compare(target,check)['exact'])
            choices.append(check)
            z=step(base,past,offers,goal,est,run,m,lambda e:None,cut=True)
            self.assertNotEqual(result['selected'],z['selected'])
            self.assertNotEqual(result['logits'],z['logits'])
            expensive=step(base,past,offers,goal,est,lambda w:self.fail(),m,lambda e:None,fee=1000)
            self.assertIsNone(expensive['selected'])
        self.assertNotEqual(choices[0]['graph'],choices[1]['graph'])
