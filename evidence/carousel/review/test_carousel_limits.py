"""Independent direct recurrence, inversion and alias controls."""
import unittest
from itertools import product
import numpy as np

if __package__:
    from . import carousel_limits as c
else:
    import carousel_limits as c


def scalar(vector,ticks,kind):
    locations=[0,2,4,6,8,10]
    pause=set()
    for j in ticks:
        proposals=[(site+(0 if k in pause else j*vector[k]))%13 for k,site in enumerate(locations)]
        duplicate={m for m in proposals if proposals.count(m)>1}
        if kind=='Yield':
            locations=[a if b in duplicate else b for a,b in zip(locations,proposals)]
        else:
            locations=proposals
        if kind=='Dwell':
            pause={k for k,b in enumerate(proposals) if b in duplicate and k not in pause}
    return locations,[k in pause for k in range(6)]


class Limits(unittest.TestCase):
    def test_inversion(self):
        for k in c.RULES:
            q,_=c.run(c.ALL,[1],k)
            d=c.sensed(q)-c.sensed(c.HOME)
            f=np.zeros((len(q),13),int)
            p=12
            for _ in range(12):
                f[:,(p+4)%13]=f[:,p]-d[:,p]
                p=(p+4)%13
            decoded=(c.HOME+f[:,c.HOME]+f[:,c.HOME+1])%13
            np.testing.assert_array_equal(q,decoded)

    def test_hidden(self):
        sample=c.witnesses()
        self.assertNotEqual(*sample['memory_answers'])
        for row in [*sample['cross_law'],sample['hidden_yield']]:
            left,right=row['mechanisms']
            for tick in product((0,1),repeat=5):
                states=[scalar(u,tick,r)[0] for r,u in (left,right)]
                self.assertEqual(sorted(states[0]),sorted(states[1]))
            n=row['first_active_length']
            for expected,(k,u) in zip(row['answers'],(left,right)):
                a=scalar(u,[1]*n,k)[0]
                p=row['probe']
                self.assertEqual(sum((v-p)%13<4 for v in a),expected)

    def test_recurrence(self):
        for k in c.RULES:
            v=c.run(c.ALL,[1,0,1,1,1],k)
            result=[scalar(row,[1,0,1,1,1],k) for row in c.ALL.tolist()]
            for t,z in zip(v,zip(*result)):
                np.testing.assert_array_equal(t,z)

    def test_capacity(self):
        result=c.information()
        self.assertLess(result['fixed_thirty_upper'],result['prior_bits'])
        self.assertEqual(c.merged()['yield_stationary_columns'],13)
        # Four binary alternatives, two complementary tests.
        self.assertEqual(c.worst_depth(np.array(list(product((0,1),repeat=2)))),2)


if __name__=='__main__':
    unittest.main()
