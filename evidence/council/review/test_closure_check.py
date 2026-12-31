"""Synthetic tests of immutable purchases and tie-sensitive ballot selections."""
from collections import Counter
import copy
import unittest

if __package__:
    from . import closure_check as c
else:
    import closure_check as c


class Checks(unittest.TestCase):
    def blind(self):
        words = [[k]*9 for k in range(6)]
        x = list(c.s.OPEN)+[words[4] for _ in range(30)]
        y = [[0]*8 for _ in x]
        policy = dict(words=words,chosen=4,utility=[1,0,0,0,2,2],forecast=None,mode=None,
                      weights='fixed',prior=None,state='given')
        log = [dict(work=copy.deepcopy(policy),before=c.s.digest([x[:n],y[:n],x[n],policy]))
               for n in range(2,32)]
        return dict(x=x,y=y,log=log,g=9999)

    def test_corruptions(self):
        tape = self.blind()
        def audit(t):
            c.source.commitments('exposure',t,{},'trained','fixed')
        audit(tape)
        for key,v in [('forecast',[[0.]*8]*6),('chosen',5),('prior','trained'),('weights','old')]:
            t = copy.deepcopy(tape)
            item = t['log'][-1]
            item['work'][key] = v
            item['before'] = c.s.digest([t['x'][:-1],t['y'][:-1],t['x'][-1],item['work']])
            with self.assertRaises(ValueError):
                audit(t)
        tape['y'][2][0] = 1
        with self.assertRaises(ValueError):
            audit(tape)

    def test_first_equal(self):
        a = ''.join(chr(97+i) for i in range(1,25))
        left,right = '-'+a,'+'+a*3
        bank = dict(proposals=[left,right],utility=[3,3],trace=[dict(route=1.)])
        block = dict(banks={'live':bank},objective={'values':{left:[.3,-3],right:[.1,-3]}})
        counts = Counter()
        choice = lambda arm:c.source.chosen(arm,block,{left:196,right:196},counts)[1]
        self.assertEqual(choice('direct'),left)
        self.assertEqual(choice('live'),right)
        self.assertEqual(choice('evidence'),left)
        self.assertEqual(counts['same_duels_other_clock'],1)
        for label in ('clock','cut','sham','restore'):
            self.assertEqual(choice(label),right)

    def test_slot_summary(self):
        rows = {key:{arm:{'16':dict(q=q,mode=False,wrong=3,equivalent=False)}
                     for arm,q in [('live',.96),('fresh',.99)]} for key in c.s.KEYS}
        expected = c.group(rows)
        for name in c.s.CASES:
            self.assertEqual(expected[name]['fresh']['16'][1:],[24,0,0,8,0,8,8])


if __name__=='__main__':
    unittest.main()
