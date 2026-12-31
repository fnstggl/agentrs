import unittest
import numpy as np
from .host import monitor,port
from .buyer import buy,chance,patterns,inflate,GAINS,FAMILIES,CAL
from .port import history,word
from lab.condition import execute,build,rounded


class Screen(unittest.TestCase):
    def test_math(self):
        x=patterns()
        for h,(m,r) in enumerate(FAMILIES):
            for l,w in enumerate(GAINS):
                v=[w]*8
                env=dict(gains=v+[4],rho=r,change=m=='flux')
                raw=build(m,v,r).dump()
                words=[inflate(t,1) for t in x]
                z=np.asarray([monitor(env,t) for t in words])
                np.testing.assert_array_equal(z,execute(raw,words))
                for j,t in enumerate(x):
                    for b,(a,c) in enumerate(CAL):
                        np.testing.assert_array_equal(chance(t)[h,b,l],(a*32+c*z[j])/3200)
        self.assertEqual([-1,1],[rounded(n,2) for n in (-1,1)])

    def test_collision(self):
        for r in (3,4):
            a=dict(rho=r,gains=[4]*9,change=False)
            b=dict(a,change=True)
            self.assertEqual(monitor(a,[32]*8),monitor(b,[32]*8))
            for env in (a,b):
                self.assertNotEqual(monitor(env,[32,33])[-1],monitor(env,[33,33])[-1])
            self.assertEqual(monitor(b,[35]),[0])
            self.assertNotEqual(monitor(b,[33,35])[-1],0)
            self.assertNotEqual(monitor(b,[35]),monitor(a,[35]))

    def test_prefix(self):
        env=dict(gains=[4,-2]*4+[4],rho=3,a=40,b=34,change=True)
        tape=np.random.default_rng(2).random((32,8))
        v=buy('info',port(env,tape))
        pert=tape.copy()
        pert[16:]=1-tape[16:]
        w=buy('info',port(env,pert))
        self.assertEqual(v['orders'][:16],w['orders'][:16])
        self.assertEqual(v['orders'][16]['seal'],w['orders'][16]['seal'])
        self.assertNotEqual(v['orders'][17]['seal'],w['orders'][17]['seal'])
        with self.assertRaises(ValueError):
            word([36]*8)
        with self.assertRaises(ValueError):
            history(v['x'],v['y'][:-1],32)
