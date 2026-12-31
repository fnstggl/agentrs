"""Synthetic tests only. Exact reduced-coordinate reference uses integer weights."""
from fractions import Fraction
from itertools import product
import json
import math
import random
import unittest

if __package__:
    from . import pool
else:
    import pool

VALUES = (-4,-2,2,4)
RULES = [('memoryless',0),('current',3),('current',4),('flux',3),('flux',4)]
ACTIVE = (0,3,6)


def state(spec, word):
    mode,r,gains = spec
    persistence = Fraction(r,5)
    belief = Fraction()
    for t in word:
        connector, bits = divmod(t,4)
        e = Fraction((1 if bits%2 else -1)*(gains+[4])[connector],5)
        if mode=='memoryless':
            v = e
        elif mode=='flux' and bits>=2:
            v = belief * (persistence+e)/(1+persistence*e)
        else:
            v = (persistence*belief+e)/(1+persistence*belief*e)
        z = (1 if v>=0 else -1)*int(abs(v)*32+Fraction(1,2))
        yield z
        belief = Fraction(z,32)


def fixture(n, sector=4, full=False):
    rng = random.Random(718260+sector)
    ids = list(range(9)) if full else [*ACTIVE,8]
    words = [[32]*8,[33]*8]
    while len(words)<n:
        words.append([4*rng.choice(ids)+rng.randrange(4) for _ in range(8)])
    spec = (*RULES[sector], [4,-2,2,-4,-4,4,2,-2])
    bits = [[int(rng.randrange(1600)<640-17*z) for z in state(spec,x)] for x in words]
    return words,bits


def reference(words, bits):
    # Eight coordinates, three observed. Sum each fiber of 4**5 identical likelihoods.
    size = 4**8
    mult = 4**(8-len(ACTIVE))
    family = dict.fromkeys(('Keep','Invert','Rewire','Filter','Flux'),0)
    all_sectors = []
    peak = (0,None)
    cal = [0]*6
    for i,(mode,r) in enumerate(RULES):
        histogram = [[0]*4 for _ in range(8)]
        weights = [0]*6
        candidates = []
        for labels in product(VALUES, repeat=len(ACTIVE)):
            gains = [-4]*8
            for j,k in zip(ACTIVE,labels):
                gains[j] = k
            trace = [(z,b) for w,row in zip(words,bits) for z,b in zip(state((mode,r,gains),w),row)]
            nums = []
            for a,s in product((640,800,960),(17,-17)):
                nums.append(math.prod(a+s*z if bit else 1600-a-s*z for z,bit in trace))
            ordinary = (2 if i==0 else 1)*sum(nums)
            family[('Rewire','Filter','Filter','Flux','Flux')[i]] += ordinary*mult
            special = (i==0 and min(labels)==4)
            if special:
                family['Keep'] = 4*size*sum(nums[::2])
                family['Invert'] = 4*size*sum(nums[1::2])
            bonus = 4*size*sum(nums) if special else 0
            for j,u in enumerate(nums):
                v = u*((2 if i==0 else 1)*mult + (4*size if special else 0))
                weights[j] += v
                cal[j] += v
            for j,k in enumerate(gains):
                if j in ACTIVE:
                    histogram[j][VALUES.index(k)] += mult*ordinary
                else:
                    for h in range(4):
                        histogram[j][h] += mult*ordinary//4
                histogram[j][3] += bonus
            graph = dict(mode=mode, r=r, gains=([4]*8 if special else gains))
            candidates.append((ordinary+bonus,graph))
        winner = max(candidates,key=lambda t:t[0])
        if winner[0]>peak[0]:
            peak = winner
        all_sectors.append((sum(weights),histogram,weights,winner))
    total = sum(cal)
    assert total==sum(family.values())==sum(e[0] for e in all_sectors)
    return total,all_sectors,cal,family,peak


class PoolTests(unittest.TestCase):
    def test_prior_and_alias(self):
        r = pool.solve([],[])
        self.assertTrue(all(v==.2 for v in r['family_mass'].values()))
        self.assertEqual(r['mass'],dict(memoryless=.6,current=.2,flux=.2))
        self.assertAlmostEqual(r['map_probability'],.4+.2/(4**8))
        self.assertEqual(r['best']['gains'],[4]*8)
        self.assertEqual(r['modal']['gains'],[4]*8)
        self.assertEqual(r['marginal']['gains'],[3]*8)
        self.assertEqual(r['joint']['family'],'Keep')
        self.assertEqual(r['work']['graphs'],327680)
        self.assertEqual(r['log_evidence'],0.)

    def test_anchored_uses_both_formats(self):
        x = [[32]*8,[33]*8] + [[34,35]*4]*30
        a = pool.solve(x,[[0]*8,[1]*8] + [[1,0]*4]*30)
        self.assertTrue(a['mass']['memoryless']>.99)
        self.assertEqual(a['best']['gains'],[4]*8)
        self.assertEqual(a['joint']['family'],'Invert')
        self.assertGreater(a['family_mass']['Invert'],a['family_mass']['Keep'])
        self.assertGreater(a['family_mass']['Rewire'],0.)

    def test_fibers(self):
        for n,s in ((16,1),(32,4)):
            x,y = fixture(n,s)
            total, expected, calib, family, winner = reference(x,y)
            got = pool.solve(x,y)
            self.assertEqual(got['best'],winner[1])
            self.assertEqual(got['memoryless'],expected[0][3][1])
            self.assertAlmostEqual(got['map_probability'],winner[0]/total,13)
            self.assertAlmostEqual(got['log_evidence'],
                                   math.log(total/(5*4**8*2*6*1600**(8*n))),11)
            for k,v in family.items():
                self.assertTrue(math.isclose(got['family_mass'][k],v/total,rel_tol=1.e-12))
            for a,b in zip(got['calibration'],calib):
                self.assertTrue(math.isclose(a,b/total,rel_tol=1.e-12))
            for v, (mass,hist,weights,top) in zip(got['conditional'],expected):
                self.assertEqual(v['best'],top[1])
                self.assertAlmostEqual(v['best_given_sector'],top[0]/mass,13)
                self.assertAlmostEqual(v['probability'],mass/total,13)
                for i,hh in enumerate(hist):
                    for p,w in zip(v['gain_probability'][i],hh):
                        self.assertAlmostEqual(p,w/mass,13)
                    self.assertAlmostEqual(v['mean'][i],sum(k*w for k,w in zip(VALUES,hh))/mass,13)
                    self.assertEqual(v['modal'][i],VALUES[hh.index(max(hh))])
                for z,u in zip(v['calibration'], weights):
                    self.assertAlmostEqual(z,u/mass,13)
            j = max(range(5),key=lambda i:expected[i][0])
            self.assertEqual(got['sector'], j)
            self.assertEqual(got['modal']['gains'],got['conditional'][j]['modal'])
            self.assertEqual(got['marginal']['gains'],got['conditional'][j]['rounded'])

    def test_replay_all_gains(self):
        x,y = fixture(32,2,True)
        p = pool.solve(x,y)
        self.assertEqual(pool.solve(x,y), p)
        self.assertEqual(p['work']['latent_ticks'],327680*256)
        json.dumps(p,allow_nan=False)

    def test_reject(self):
        for x,y in (([[0]*8],[]),([[36]*8],[[0]*8]),([[0]*8],[[2]*8]),
                    ([[0]*7],[[1]*8]), ([[0]*8]*33,[[0]*8]*33)):
            with self.assertRaises(ValueError):
                pool.solve(x,y)


if __name__=='__main__':
    unittest.main()
