"""Independent fixture checks of interval costs, posterior utilities and forecasts."""
import unittest
import numpy as np

if __package__:
    from . import pilot_check as audit
    from . import slates
else:
    import pilot_check as audit
    import slates

v = audit.v


class Checks(unittest.TestCase):
    def test_replacements(self):
        x = v.draw(390042,7)
        parent = [17,2915,133,6,1,2]
        y = v.totals(slates.decode(parent),x)
        matrix = slates.terms(x).transpose(2,0,1).copy()
        for j in range(5):
            table = slates.replacements(matrix,y,parent,j)
            for i in ((0,5,11) if j==4 else (0,5,6,104,105,3074)):
                child = parent.copy()
                if j==4:
                    child[4:] = slates.WIRES[i]
                else:
                    child[j] = i
                _,cost = v.orientation(v.totals(slates.decode(child),x),y)
                self.assertEqual(table[i].tolist(),cost)
        zero = np.zeros((3,2))
        self.assertEqual(slates.first(zero),(0,0))

    def test_credit(self):
        z = np.array([[234,0,-1],[-234,0,1],[234,-2,1]])
        result = audit.score(z,[4,5,6])
        self.assertEqual(result['utility'],[23,25,27])
        self.assertEqual(result['ceiling'],30)
        self.assertEqual(result['denominator'],45)
        self.assertEqual(audit.score(z,[1,1,1])['first'],0)
        with self.assertRaises(ValueError):
            audit.score(z,[1,0,1])

    def test_entropy(self):
        bank = dict(survivors=[0,0,1],weights=[.5,.25,.25],signs=[1,1,-1])
        paid,forecast = audit.block(4563,8,bank)
        self.assertEqual(len(paid),4)
        self.assertEqual(sorted(z[1] for z in forecast['ranked'][0]['answers']),[.25,.75])
        bank.update(survivors=[0,0,0],signs=[1,1,1])
        _,forecast = audit.block(4563,24,bank)
        self.assertEqual(forecast['picked'],list(range(8)))
        self.assertTrue(all(row['entropy']==0 for row in forecast['ranked']))


if __name__=='__main__':
    unittest.main()
