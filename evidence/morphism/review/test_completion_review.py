"""Fault injections for the compatible-extension review."""
from copy import deepcopy
import unittest

if __package__:
    from . import completion_review as c
else:
    import completion_review as c


class Reconstruction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        run = c.read('complete')[0][0]
        panel,_ = c.read('panel-0')
        example = next(i for i,q in enumerate(run['cases']) if q['kind']=='nested'
                       and q['hits']['live'] and q['proposals']['live']['bill']['silent']>0)
        cls.item = run['cases'][example]
        cls.row = panel[example]
        cls.nets,_ = c.check_training(0,c.examples(0),run['stats'])

    def test_record(self):
        c.inspect(self.row,self.item,self.nets)
        for condition,alter in (
            ('paid digest',lambda q:q.update(paid='bad')),
            ('terminal work',lambda q:q['proposals']['live']['bill'].update(seed=0)),
            ('terminal candidates',lambda q:q['proposals']['cold'].update(slate='bad')),
            ('terminal features',lambda q:q['proposals']['live32'].update(features='bad')),
            ('rank scores',lambda q:q['proposals']['live']['scores'].update(learned='bad')),
            ('selection',lambda q:q['proposals']['live']['indices'].update(learned=-1)),
            ('coverage without size shortcut',lambda q:q['hits']['live'].clear()),
            ('deployment membership',lambda q:q['caps']['16'].pop('live_vote')),
            ('deployment',lambda q:q['caps']['32']['live_learned'].update(correct=-1))):
            bad = deepcopy(self.item)
            alter(bad)
            with self.assertRaisesRegex(ValueError,condition):
                c.inspect(self.row,bad,self.nets)

    def test_evidence_boundary(self):
        # Mutating the held labels changes the assigned utilities, with
        # identical proposal features and order.
        trial = next(c.p.practice(0,i)[0] for i in range(100) if
                     c.p.practice(0,i)[1]=='copy')
        base,rows,future = trial
        prior,memory,_ = c.greedy(base,rows[:8])
        f,_,paths,machines,head,_ = c.slate(base,rows[:8],prior,memory)
        words,labels = c.p.observations(future)
        terminals = c.run_table(machines,words)
        outputs = head[c.np.arange(len(f))[:,None],terminals]
        changed = labels.copy()
        changed[:,-1] = (outputs[0]+1)%4
        self.assertFalse(c.np.array_equal((outputs==changed[:,-1]).sum(1),
                                         (outputs==labels[:,-1]).sum(1)))
        again,_,scripts,*_ = c.slate(base,rows[:8],prior,memory)
        self.assertEqual(paths,scripts)
        self.assertTrue(c.np.array_equal(f,again))


if __name__=='__main__':
    unittest.main()
