"""Break tests against exact local matrix fixtures, independent of campaign tapes."""
from copy import deepcopy
from itertools import product
import unittest
if __package__:
    from . import arm_join as j, arm_fixtures as f
else:
    import arm_join as j
    import arm_fixtures as f


class Join(unittest.TestCase):
    def test_all_axis_pairs(self):
        for a,b in product(j.AXES,repeat=2):
            u = tuple(0 if i==abs(a) else i-4 for i in range(1,4))
            v = tuple(0 if i==abs(b) else i+1 for i in range(1,4))
            y = j.curve(a,b,u,v)
            data = [y[k:k+3] for k in (0,3,6)]
            actual = [z for z in j.options(data) if z[:2]==(a,b)]
            target = (a,b,u,v) if a!=-b else (a,b,j.sub(u,v),None)
            self.assertEqual(actual,[target])
            self.assertIn(((b,v),True),list(j.follow(target,(a,u))))
            self.assertIn(((a,u),False),list(j.follow(target,(b,v))))

    def test_gauge(self):
        device = f.specimen(3)
        # Change a tail sum only along its own axis. Moving the equal and
        # opposite components between adjacent offsets leaves every pose fixed.
        alternative = deepcopy(device)
        axis = abs(device[0][2][0])-1
        alternative[0][1][1][axis] -= 1
        alternative[0][2][1][axis] += 1
        f.validate_links(alternative)
        self.assertEqual(f.signature(device),f.signature(alternative))
        for history in f.tests(3):
            self.assertEqual(f.trace(device,history),f.trace(alternative,history))

    def test_play(self):
        target = f.specimen(5)
        early = f.paid(target,f.tests(5)[:8])
        choices,bill = j.recover(early)
        self.assertTrue(bill['complete'])
        self.assertEqual(len(choices),21*bill['mixed_fits'])
        for pair in choices:
            f.validate_links(pair)
            self.assertEqual(f.paid(pair,[x for x,y in early]),early)
        probe = [0,6,6,1,7,7,2,8,8,5,11,11]
        self.assertTrue(any(f.trace(pair,probe)!=f.trace(choices[0],probe) for pair in choices))
        for pair in choices:
            self.assertEqual(list(j.simulate(*pair,probe)),f.trace(pair,probe))

    def test_invisible_tip(self):
        for k in (69,156):
            records = f.paid(f.specimen(k),f.tests(k))
            choices,bill = j.recover(records)
            self.assertEqual((len(choices),bill['complete']),(4,1))
            signatures = [f.signature(model) for model in choices]
            self.assertEqual(len({s[:-1] for s in signatures}),1)
            self.assertTrue(all(s[-1][1:3]==(0,0) for s in signatures))
            self.assertEqual(len({s[-1][1:] for s in signatures}),1)

    def test_controls(self):
        t = [[m]*6 for m in range(6)]
        data = [[q,[[14,10,-10]]*7] for q in t]
        found,bill = j.recover(data)
        self.assertEqual((len(found),bill['static_class']),(1,1))
        f.validate_links(found[0])
        self.assertEqual(f.trace(found[0],[0,6,5,2,10,1]),[[14,10,-10]]*7)
        invalid = [[q,[[15,10,-10]]*7] for q in t]
        no,bill = j.recover(invalid)
        self.assertEqual((no,bill['complete'],bill['empty']),([],1,1))

    def test_limit_and_faults(self):
        paid = f.paid(f.specimen(4),f.tests(4))
        found,bill = j.recover(paid,216)
        self.assertEqual((found,bill['complete'],bill['capped']),([],0,1))
        broken = deepcopy(paid)
        broken[3][1][4][1] += 1
        found,bill = j.recover(broken)
        self.assertEqual((found,bill['incompatible'],bill['capped']),([],1,0))
        broken = deepcopy(paid)
        broken[-1][1][-1][1] += 100
        self.assertEqual(j.recover(broken)[0],[])
        with self.assertRaisesRegex(ValueError,'order'):
            j.recover(paid[1:])


if __name__=='__main__':
    unittest.main()
