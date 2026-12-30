import unittest
import torch
from . import host
from .service import ARMS,DEADLINES,stream,configure,canonical,Revision


class Test(unittest.TestCase):
    def test_deadlines(self):
        configure()
        torch.manual_seed(4603414)
        state=Revision().state_dict()
        g=19432
        z,f=host.draw(g)['handoff']
        a,b,_,c=host.public(g)
        rows=[[i,j,host.answer(z,f,i,j)] for i,j in a+b+c]
        t={n:host.stream(g,f'check-{n}',16,10) for n in DEADLINES}
        for order in (DEADLINES,(32,)):
            runs={arm:stream(arm,state,rows,t,order) for arm in ARMS}
            for arm,r in runs.items():
                self.assertTrue(canonical(r))
                self.assertEqual(len(r['record']),len(order))
                self.assertLessEqual(r['cost']['features'],sum(order))
            for a,b in [('retain','memo'),('retain','erase'),('accumulate','solve')]:
                for n in order:
                    x,y=[runs[arm]['record'][str(n)] for arm in (a,b)]
                    self.assertEqual(x['answer'],y['answer'])
                    self.assertEqual(x['hash'],y['hash'])
        mutated=rows[:8]+[[i,j,1-y] for i,j,y in rows[8:]]
        for arm in ARMS:
            first=stream(arm,state,rows,t,(8,))['record']['8']
            other=stream(arm,state,mutated,t,(8,))['record']['8']
            self.assertEqual(first['hash'],other['hash'])


if __name__=='__main__':
    unittest.main()
