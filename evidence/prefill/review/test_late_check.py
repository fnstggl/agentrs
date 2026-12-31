"""Synthetic checks of price, position labels and terminal history."""
import unittest
if __package__:
    from . import late_check as r
else:
    import late_check as r


class Late(unittest.TestCase):
    def test_replacement(self):
        base=r.c.OPEN+[[0,13,6,154]]*14+[[0,153,11,6,154]]*16
        arms,sub=r.paths(base)
        self.assertEqual(len(arms),13)
        self.assertEqual(sub,16)
        self.assertEqual(arms['swap32'][-1],[0,13,18,6,154])
        self.assertEqual(arms['32'],base)
        self.assertEqual(arms['replay'][-1],[0,7,7,6,154])
        self.assertEqual(arms['zero'][-1],[0,147,7,6,154])
        self.assertEqual(r.legacy(arms)['32'],arms['swap32'])
        with self.assertRaisesRegex(ValueError,'13 independent'):
            r.legacy(r.legacy(arms))

    def test_sign_and_timing(self):
        line=r.c.OPEN+[[0,11,6,154]]*30
        truth=[5]*2+[6]*22+[2]*8
        self.assertEqual(r.first_error([0,[0]*21,[0]*21],line,truth),25)
        self.assertEqual(r.first_error([0,[0]*21,[1]*21],line,truth),3)
        model=[0,[0]*21,[1]*21]
        self.assertEqual(r.lookup(model,[[0,11,7,6,154]]),[0])
        model[1][0]=1
        self.assertEqual(r.lookup(model,[[0,11,7,6,154]]),[4])

    def test_repeated_writer(self):
        _,signal=r.event_values(((5,2),(5,2),(8,1)),0,4)
        self.assertEqual(signal[0,1,2],1)
        self.assertEqual(signal[1,1,3],1)
        self.assertEqual(signal[0,0,4],1)


if __name__=='__main__':
    unittest.main()
