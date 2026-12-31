"""Synthetic checks. No call to installation or goal generators."""
from itertools import combinations
import unittest
import numpy as np

if __package__:
    from . import survey_bounds as s
else:
    import survey_bounds as s


class Survey(unittest.TestCase):
    def test_protocol(self):
        from survey import host, port
        x = tuple(int(i%11<4) for i in range(s.N))
        a = np.array(x).reshape(24,24)
        words = s.OPEN+s.cycle()[0]+[(23,(0,)*12),(0,(0,2)*6),(200,(2,)*24)]
        for law in ('Run','Lag','Edge','Start'):
            for sign in (-1,1):
                env = law.lower(),a,sign
                for u,p in words:
                    self.assertEqual(s.measure((law,x),(u,p),sign),tuple(host.measure(env,[u,*p])))
                ask = host.device(env,3)
                with self.assertRaises(ValueError):
                    ask([0]+[1]*12)
                for opening in port.OPEN:
                    self.assertEqual(ask(opening),[sign]*12)
                with self.assertRaises(ValueError):
                    ask(port.OPEN[0])
                self.assertEqual(ask([0]+[0]*12),host.measure(env,[0]+[0]*12))
                with self.assertRaises(ValueError):
                    ask([0]+[0]*12)
        for n in (16,32,51,98):
            self.assertEqual(s.price(n),port.prices(n))

    def test_modes(self):
        x = (1,)+(0,)*575
        v = tuple(1-i for i in x)
        for a,b in combinations(('Run','Lag','Edge','Start'),2):
            u,p = s.separator((a,x),(b,v))
            self.assertEqual(len(p),3 if {a,b}=={'Lag','Start'} else 2)
            self.assertNotEqual(s.measure((a,x),(u,p)),s.measure((b,v),(u,p)))
        self.assertEqual(s.measure(('Lag',x),(0,(0,2))),(2,1))
        self.assertEqual(s.measure(('Run',x),(0,(0,2))),(2,2))
        self.assertEqual(s.measure(('Run',x),(0,(0,)*24)),(2,)*23+(1,))
        with self.assertRaises(ValueError):
            s.separator(('Lag',x),('Lag',v))

    def test_components(self):
        f,b = s.cycle()
        for mode in ('Lag','Run'):
            rows = [(w,(1,)*12) for w in f[:14]]
            x,c = s.constraints(rows,mode)
            self.assertEqual(len(set(c)),408)
            unconstrained = tuple(int(r!=0) for r in c)
            self.assertEqual([s.measure((mode,unconstrained),w) for w,z in rows],[z for w,z in rows])
            self.assertLess(s.uncovered(mode,c),1)
            self.assertEqual(s.uncovered(mode,range(s.N)),1-s.mixture(mode)[0,0])
            self.assertIsNone(s.constraints(rows+[(f[0],(2,)*12)],mode))
        self.assertEqual(len(s.fixed_check()),5)
        self.assertEqual(s.check()['exercises'],{51:34,98:34})

    def test_law(self):
        from scipy.ndimage import gaussian_filter
        x = np.zeros((24,24))
        x[0,0] = 1.
        w = gaussian_filter(x,1.5,mode='wrap',truncate=4.).sum(0)
        expected = np.abs(np.fft.fft(w)).min()
        self.assertAlmostEqual(expected,s.prior()['min_eigenvalue_1d'],places=13)
        self.assertEqual(s.mixture('Lag')[0,0],s.F(115,768))
        for mode in ('Lag','Run'):
            self.assertEqual(sum(s.mixture(mode).values()),1)


if __name__ == '__main__':
    unittest.main()
