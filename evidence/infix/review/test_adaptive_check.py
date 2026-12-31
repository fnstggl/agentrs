"""Adversarial checks for the paid calibration audit."""
import unittest
from infix.review import calibrate
if __package__:
    from . import adaptive_check as a
else:
    import adaptive_check as a


class Audit(unittest.TestCase):
    def test_every_omitted_function(self):
        costs = a.stress()['costs']
        self.assertEqual(costs['infer-structural'],
                         dict(calls=29,ratings=89,buttons=60,packed=89,settings=149))
        self.assertEqual(costs['infer-immediate']['calls'],23)
        self.assertEqual(costs['all-structural']['calls'],30)

    def test_early_isolation(self):
        words = a.isolated(False)
        self.assertEqual(words[:2],[[1],[1,12]])
        self.assertEqual(words[15],[1,110])
        self.assertEqual(words[-1],[1,145])
        self.assertEqual(a.isolated(True)[-1],[1,152])
        def skip(ask,all_keys):
            ask([1])
            ask([1,19])
        with self.assertRaisesRegex(ValueError,'isolation'):
            a.challenge('priority',a.IDENTITY,False,False,buyer=skip)

    def test_repeated_prefix(self):
        history = {}
        a.challenge('priority',a.IDENTITY,True,False,history)
        history[1] = (2,7,7,7,7,7)
        with self.assertRaisesRegex(ValueError,'anticipation'):
            a.challenge('pending',a.IDENTITY,True,False,history)

    def test_changed_receipt(self):
        def swapped(ask,all_keys):
            m,r,t = calibrate.identify(ask,all_keys)
            t['y'][-1] = (t['y'][-1]+1)%7
            return m,r,t
        with self.assertRaisesRegex(ValueError,'log'):
            a.challenge('pending',a.IDENTITY,False,True,buyer=swapped)


if __name__=='__main__':
    unittest.main()
