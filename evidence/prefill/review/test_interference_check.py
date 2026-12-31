"""Synthetic cases separating visible errors and underlying stored values."""
import unittest

if __package__:
    from . import interference_check as audit
else:
    import interference_check as audit

f = audit.f


class Interference(unittest.TestCase):
    def assess(self,entries,mode='last',lose=False):
        actual = ['last',0,list(range(7))*3,list(range(7))*3]
        model = [mode,0,actual[2].copy(),actual[3].copy()]
        model[2][0] = 5
        if lose:
            model[2][5] = 0
        word = [0]+[7*(i+1)+v for i,v in entries]+[0,159]
        def answers(spec):
            return f.final(f.simulate(spec,[word]),True)
        return audit.explain([word],actual,model,audit.exposed([word]),True,True,
                             answers(actual),answers(model),answers(f.INSTALLED))

    def test_floor_collision(self):
        c,d = self.assess([(5,1),(0,4)])
        self.assertEqual([c['obscured'],c['break'],d['latent_nonzero_empty_score'],
                          d['nonempty_floor_alias']],[1,1,1,1])

    def test_spurious(self):
        c,d = self.assess([(0,6)])
        self.assertEqual([c['spurious'],c['created'],c['removed-error']],[1,1,1])

    def test_cancellation(self):
        c,d = self.assess([(0,4),(5,4)],lose=True)
        self.assertEqual([c['hits'],c['lost-accident'],c['no-false-writes'],
                          d['lost_with_missed_input']],[1,1,0,1])

    def test_wrong_rule(self):
        c,d = self.assess([(5,2),(5,2)],'total')
        self.assertEqual([c['hits'],c['no-false-writes'],c['right-rule']],[0,0,1])
        self.assertEqual(c['seen-true'],1)


if __name__=='__main__':
    unittest.main()
