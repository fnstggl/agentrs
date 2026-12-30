import unittest
from residual_lab.independent import unarchive,verify
from residual_lab.port import investigate
from residual_lab.exhaust import author,compare,exhaust
from residual_lab.distinguish import Program
import json
from pathlib import Path

class Deployment(unittest.TestCase):
    def test_two_states(self):
        self.assertEqual(exhaust()['two_state'],{1:112,2:144})
    def test_regrade(self):
        self.assertEqual(verify(),json.loads(Path('residual_lab/verified.json').read_text()))
    def test_cutoff(self):
        ask=author([(1,0),(2,0),(0,0)],[(0,0),(0,0),(0,1)])
        a=investigate(ask,9,search_limit=1)
        self.assertEqual(a['reason'],'abstain')
        self.assertIsNone(a['raw'])
        b=investigate(ask,9)
        self.assertEqual(a['paid'],b['paid'])
        self.assertEqual(b['reason'],'pool')
    def test_all_prefixes(self):
        trials=unarchive('residual_lab/states.xz.b64')
        repairs=unarchive('residual_lab/completed.xz.b64')
        for limit in (16,32):
            n=str(limit)
            for r,q in zip(trials,repairs,strict=True):
                tape=iter(r[n]['paid'][8:])
                def answer(event):
                    word,y=next(tape)
                    self.assertEqual(event[0],tuple(word))
                    return y
                result=investigate(answer,limit,r[n]['paid'][:8])
                self.assertIsNone(next(tape,None))
                self.assertEqual(len(result['events']),limit-8)
                changed=r[n]['verdict']=='contradicted'
                self.assertEqual(result['reason'],'pool' if changed else 'witnesses')
                expected=q[n]['graph'] if changed else r[n]['graph']
                self.assertEqual(json.loads(result['raw']),expected)
                for a,b,t,x,y,_ in result['witnesses']:
                    self.assertNotEqual(x,y)
                    self.assertEqual(dict(result['paid'])[a+t],x)
                    self.assertEqual(dict(result['paid'])[b+t],y)
                self.assertIsInstance(Program.load(result['raw']),Program)
