"""Small scalar and independent finite-domain checks for the calibrated inverse."""
import unittest
from collections import Counter
from itertools import product
import numpy as np

if __package__:
    from . import invert
    from .inverse_fixtures import sample,plant
else:
    import invert
    from inverse_fixtures import sample,plant


def direct(rows):
    """Set-valued preimages over every clipped integer, no prefix pruning."""
    features,starts,ends = [],[],[]
    for tape,measure in rows:
        r = h = np.zeros(4,int)
        for row,y in zip(tape,measure[1:]):
            z = 2*np.array(row[1:])
            features.append(np.stack([z,z-r,r,h]))
            starts.append(4*row[0]+12)
            ends.append(y-measure[0]+12)
            r = z
            h = np.rint((z+h)/2).astype(int)
    features = np.array(features)
    indexes = np.arange(len(starts))
    domain = np.arange(-12,13)
    transitions = {}
    for ch,m,op in product(range(1,5),range(4),range(4)):
        u = features[:,m,ch-1,None]*(-1 if op%2 else 1)
        val = domain+u if op<2 else np.rint(domain*(8+u)/8).astype(int)
        transitions[ch,m,op] = np.clip(val,-12,12)+12
    valid = set()
    ix = indexes[:,None]

    def walk(remaining,ngain,allow,path):
        for token,t in transitions.items():
            _,m,op = token
            gain = int(op>=2)
            if not remaining[m] or (ngain if gain else 8-len(path)-ngain)==0:
                continue
            possible = allow[ix,t]
            if not possible.any(axis=1).all():
                continue
            updated = (token,)+path
            if len(updated)==8:
                if possible[indexes,starts].all():
                    valid.add(updated)
            else:
                remaining[m] -= 1
                walk(remaining,ngain-gain,possible,updated)
                remaining[m] += 1

    terminal = np.eye(25,dtype=bool)[ends]
    for counts in ([3,2,3,0],[3,2,0,3]):
        walk(counts,4,terminal,())
    return valid


def scalar_expected_loss(programs):
    """Independent one-channel weighted disagreement over all terminal states."""
    states = Counter({(0,0):1})
    for _ in range(11):
        later = Counter()
        for (prior,average),mass in states.items():
            for x in range(-2,3):
                later[2*x,round(average/2+x)] += mass
        states = later
    losses = [0]*len(programs)
    assert len(states)==25 and sum(states.values())==5**11
    for (r,h),mass in states.items():
        for x0,x1 in product(range(-2,3),repeat=2):
            observations = []
            for p in programs:
                v = 4*x0
                for c,m,op in p:
                    assert c==1
                    u = (2*x1,2*x1-r,r,h)[m]
                    v = (v+u,v-u,round(v*(8+u)/8),round(v*(8-u)/8))[op]
                    v = min(12,max(-12,v))
                observations.append(v)
            for i,v in enumerate(observations):
                losses[i] += (len(programs)-observations.count(v))*mass
    return [value*5**36 for value in losses]


class TestInverse(unittest.TestCase):
    def test_preimages(self):
        for k in (0,1,4,5):
            truth,rows = sample(k)
            candidates,info = invert.enumerate_programs(rows)
            self.assertTrue(info['complete'])
            self.assertIn(truth,candidates)
            actual = {tuple(map(tuple,p)) for p in candidates}
            self.assertEqual(len(actual),len(candidates))
            self.assertEqual(actual,direct(rows))
            chosen,s = invert.solve(rows)
            self.assertTrue(s['full_medoid'])
            self.assertIn(chosen,candidates)

    def test_profile(self):
        profiles,weights,paths = invert._alphabet()
        seen = set()
        for row,mass,word in zip(profiles,weights,paths):
            self.assertEqual(len(word),6)
            self.assertTrue(all(-2<=x<=2 for x in word))
            h = 0
            for value in word[:-1]:
                h = round((h+2*value)/2)
            r,z = 2*word[-2],2*word[-1]
            self.assertEqual(list(row),[z,z-r,r,h])
            self.assertGreater(mass,0)
            seen.add((z,r,h))
        self.assertEqual(len(seen),125)
        self.assertEqual(sum(map(int,weights)),5**12)

    def test_weighted_dag(self):
        identity = [[1,0,0],[1,0,1]]*4
        programs = [[],identity,[[1,3,0],[1,0,3]]*4,
                    [[1,1,2],[1,2,0],[1,1,3],[1,2,1]]*2,[[1,2,1]]*8]
        probes,info = invert.separators(programs)
        self.assertTrue(info['exact_medoid'])
        self.assertEqual(info['classes'],4)
        loss = scalar_expected_loss(programs)
        self.assertEqual(info['terminal_total'],len(programs)*5**49)
        self.assertEqual(info['terminal_loss'],min(loss))
        self.assertEqual(info['selection'],loss.index(min(loss)))
        codes = [tuple(plant(p,t)[-1] for t in probes) for p in programs]
        self.assertEqual(len(set(codes)),4)
        self.assertEqual(codes[0],codes[1])
        i,s = invert.acquire(programs,probes)
        self.assertEqual(i,s['scores'].index(max(s['scores'])))
        self.assertGreater(s['scores'][i],0)

    def test_caps_and_controls(self):
        weak = [[[[0]*5]*6,[19]*7]]
        candidates,s = invert.enumerate_programs(weak,limit=1)
        self.assertEqual((s['capped'],s['stop'],s['partial'],s['work']),(1,1,1,1))
        self.assertEqual(candidates,[[]])
        candidates,s = invert.enumerate_programs(weak,capacity=2)
        self.assertEqual((s['capped'],s['stop'],s['solutions']),(1,2,2))
        self.assertEqual(len(candidates),3)
        self.assertIn([],candidates)
        probes,s = invert.separators([[]]*513)
        self.assertEqual((s['diagram_capped'],s['exact_medoid']),(1,0))
        self.assertEqual(probes,[])
        _,rows = sample(3,32)
        controls = [[tape,[b]+[4*x[0]+b for x in tape]]
                    for b,(tape,_) in enumerate(rows)]
        selected,s = invert.solve(controls)
        self.assertEqual(selected,[])
        self.assertTrue(s['control_priority'] and s['control'])
        disagree = weak+[[[[0]*5]*6,[19]*6+[20]]]
        self.assertEqual(invert.enumerate_programs(disagree)[1]['empty'],1)

    def test_input_checks(self):
        for malformed in ([],[[[[False]*5]*6,[0]*7]],[[[[3]*5]*6,[0]*7]],
                          [[[[0]*5]*6,[0]*6]],[[[[0]*5]*6,[0]*6+[13]]]):
            with self.assertRaises(ValueError):
                invert.solve(malformed)
        with self.assertRaises(ValueError):
            invert.separators([[[1,0,0]]*7+[[1,0,3.5]]])


if __name__=='__main__':
    unittest.main()
