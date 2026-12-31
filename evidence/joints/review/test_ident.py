"""Structural checks and exact path enumeration without any study seed."""
from fractions import Fraction as F
from itertools import product
import unittest
if __package__:
    from . import ident as a
else:
    import ident as a


def brute(model,word):
    kind,codes=model
    def ok(t,u):
        if t<8:
            i,b=divmod(t,2)
            if kind=='Rewire' and i and b:
                i=1+i%3
            return u[i]==b
        if kind not in a.LAWS:
            return True
        k,jj=divmod(t-8,16)
        i,j=divmod(jj,4)
        if kind=='Stop':
            return 2*u[i]+u[j]!=codes[k]
        return u[i]^u[j]==codes[k]
    return int(any(all(ok(t,u) for t in word) for u in product(range(2),repeat=4)))


class Check(unittest.TestCase):
    def test_full_clean(self):
        self.assertEqual(sum(a.audit_clean()['worlds'].values()),1058)
        for model in a.worlds():
            expected,sign,cost=a.ideal(lambda w:brute(model,w))
            self.assertEqual((expected,sign),(model,0))
            self.assertLessEqual(cost['actions'],83)
            self.assertEqual(brute(model,a.universal()),int(model[0]!='Mesh'))

    def test_guard_probability(self):
        # All outcomes on the adaptive schedule including its unrelated
        # fallback purchases and both orientations. Integer numerators.
        samples=[('Mesh',(0,1,1,0,1)),('Stop',(1,0,1,2,3))]
        archive=a.audit_guard()
        for model in samples:
            paths=[]
            for row in product((0,1),repeat=8):
                it=iter(row)
                out=a.guard(lambda w:next(it))
                paths.append((row,[brute(model,t) for t in out['x']],out['call']))
            for case in archive['cases']:
                if model[0]!=case['law']:
                    continue
                for flip in range(2):
                    correct=wrong=total=0
                    for y,truth,call in paths:
                        mass=1
                        for d,z in zip(y,truth):
                            p=20-case['miss'] if z else case['false_alarm']
                            mass*=p if d^flip else 20-p
                        total+=mass
                        if call==model[0]:
                            correct+=mass
                        elif call:
                            wrong+=mass
                    self.assertEqual(total,20**8)
                    self.assertEqual(correct/total,case['correct'])
                    self.assertEqual(wrong/total,case['wrong'])
        self.assertLess(archive['max_wrong'],.02)

    def test_identification_bounds(self):
        self.assertEqual(a.top(6,1024,F(1,2)),F(1,1024))
        self.assertEqual(1-a.top(6,2,F(1,4)),F(53,512))
        for e in (1,3,5):
            for size in (32,1024):
                values=[a.top(n-2,size,F(e,20)) for n in (8,16,32)]
                self.assertTrue(values[0]<values[1]<values[2]<1)

    def test_collision_and_oracle(self):
        code=a.obstruction(('Mesh',(0,0,0,0,1)),('Mesh',(1,0,0,0,0)))
        self.assertGreater(code['both']['bit'][5],.02)
        self.assertLess(code['long']['bit'][5],.02)
        self.assertEqual(a.frozen_floor([F(1,2),0,0,F(1,2)]),0)
        self.assertAlmostEqual(a.calibration(8,.5)['best'],.009480591522707527)


if __name__=='__main__':
    unittest.main()
