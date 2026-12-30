import unittest
from . import host,question


class Test(unittest.TestCase):
    def test_two_durations(self):
        opening,fixed,opts,late=host.public(76175)
        design=host.stream(76175,'d',12,10)
        g,f=host.draw(76175)['recode']
        read=lambda a,b: host.answer(g,f,a,b)
        rows,log=question.buy(opening,fixed,opts,design,'active',read)
        self.assertEqual(len(log['log']),8)
        for j,record in enumerate(log['log'],8):
            self.assertEqual(record['prefix'],question.sha(rows[:j]))
            self.assertEqual(record['question'],rows[j][:2])
            self.assertEqual(record['forecast']['response'][record['pick']],rows[j][2])
            self.assertEqual(record['forecast']['old'],1.)
            self.assertEqual(len(record['forecast']['value']),232)

    def test_useful_pair(self):
        # A and B give equal ordinal score on either isolated event when
        # paired with its copy. Only the linked occurrence activates.
        for u,v in [(0,7),(2,5)]:
            g=[[u,v,1,-1]]
            isolated=[1<<u,0,1<<v,0,0]
            before=[1<<u,0,0,0,0]
            after=[0,1<<v,0,0,0]
            both=[x+y for x,y in zip(before,after)]
            for q in [before,after]:
                self.assertEqual(host.answer(g,0,q,isolated),host.answer([],0,q,isolated))
            self.assertNotEqual(host.answer(g,0,both,isolated),host.answer([],0,both,isolated))


if __name__=='__main__':
    unittest.main()
