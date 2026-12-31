"""Adversarial hidden fonts and full finite certificate checks."""
import unittest
from collections import Counter
from random import Random

from spacing import host
if __package__:
    from . import certificate as cert, instrument as it, scan_check
else:
    import certificate as cert
    import instrument as it
    import scan_check


def ordered(prefix):
    rest = Counter(it.CONTROL)
    rest.subtract(prefix)
    return prefix+list(rest.elements())


class DesignTests(unittest.TestCase):
    def case(self,kind,edges,coeff,sign):
        source = kind,edges,coeff,sign
        obs = host.port(source)
        calls = []
        def counted(line):
            self.assertLess(len(calls),32)
            calls.append(line.copy())
            return obs(line)
        guess,tape = it.run(counted)
        self.assertEqual(guess[0],kind)
        self.assertEqual(guess[3],sign)
        self.assertEqual(scan_check.connected(source),scan_check.connected(guess))
        self.assertEqual(guess[2][:2],coeff[:2])
        if kind not in ('Keep','Flip'):
            self.assertEqual(guess[2][2],coeff[2])
        self.assertEqual(tape['x'][:2],[[0],[1]])
        self.assertEqual(len(tape['x']),32)
        self.assertEqual(tape['x'],calls)
        for row,reply in zip(tape['x'],tape['y']):
            self.assertEqual(host.detail(guess,row)[1],reply)
        sizes = [it.counts(guess,x) for x in tape['x']]
        goals = []
        top = {'Repeat':47,'Touch':47,'Fuse':24}.get(kind,0)
        for j in range(top+1):
            goals.extend([(48,b,j) for b in range(49)])
        target = [sign*it.width(*v,*coeff) for v in goals]
        self.assertEqual(scan_check.rate(sizes,tape['y'],goals,target)['hits'],len(goals))
        return 32-tape['calibration']['remaining']

    def test_maximum(self):
        # A two-way neighbor forces the extra two-glyph scale query.
        for kind,c in [('Fuse',30),('Fuse',32),('Touch',16),('Touch',17)]:
            self.assertEqual(self.case(kind,ordered([1,3,1,2,7,2,7]),(80,24,c),-1),29)

    def test_aliases(self):
        # Last possible positive response, either cross orientation, a loop
        # before any cross, and an exact duplicate of a loop in slot one.
        for prefix in ([1,1,2,7,7,2],[1,5],[1,6],[1,0],[0,0,4],[0,7]):
            for kind in ('Touch','Fuse'):
                self.case(kind,ordered(prefix),(112,8,32),1)

    def test_controls(self):
        for k,t in (('Keep',10),('Flip',10),('Repeat',24)):
            self.assertEqual(self.case(k,it.CONTROL,(83,9,16),-1 if k=='Flip' else 1),t)

    def test_shuffles(self):
        rng = Random(146822)
        for i in range(50):
            labels = it.CONTROL.copy()
            rng.shuffle(labels)
            params = rng.randint(80,112),rng.randint(8,24),rng.randint(16,32)
            self.case(('Touch','Fuse')[i%2],labels,params,rng.choice((-1,1)))

    def test_certificate(self):
        report = cert.verify()
        self.assertEqual(report['bound'],[15,16])
        self.assertEqual([report['classes'][k]['max_lines'] for k in host.KINDS],[10,10,24,29,29])


if __name__=='__main__':
    unittest.main()
