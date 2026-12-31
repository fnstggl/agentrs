"""Independent movement weights on synthetic ordinary paths."""
import unittest
from collections import Counter
import numpy as np
if __package__:
    from . import read_project as p, relative_math as r, waypoint_math as w
else:
    import read_project as p, relative_math as r, waypoint_math as w


class Movement(unittest.TestCase):
    def test_stationary(self):
        for law,expected in [('lag',23*5/768),('run',(.25**23+.8125**23)/48)]:
            i,j,z=p.MOVES[law]
            self.assertFalse(np.any(i==j))
            self.assertAlmostEqual(float(z.sum()),1-expected)
            self.assertEqual(len(i),3456 if law=='lag' else 13824)
            self.assertTrue(np.all(r.support(w.TARGET[law])[i,j]))
            self.assertTrue(np.allclose(np.bincount(i,z,minlength=576),z.sum()/576))

    def test_markov(self):
        # An independent recursion retains the last move and a displacement
        # only, including the possibility of redrawing the previous command.
        dirs=[(1,0),(0,1),(-1,0),(0,-1)]
        for law in ('run','lag'):
            prior=Counter()
            for repeat in (0.,.75):
                states={(d,d):.25 for d in dirs}
                for step in range(24):
                    nxt=Counter()
                    for (prev,delta),p0 in states.items():
                        prior[delta[0]%24,delta[1]%24]+=p0/48
                        for d in dirs:
                            q=repeat*(d==prev)+(1-repeat)/4
                            new=((0,0) if d!=prev else delta) if law=='run' else prev
                            nxt[d,(d[0]+new[0],d[1]+new[1])]+=q*p0
                    states=nxt
            field=np.random.default_rng(843471).integers(2,size=(24,24))
            expected=sum(chance*(field!=np.roll(field,(j,i),axis=(0,1))).mean()
                         for (i,j),chance in prior.items())
            a,b,weight=p.MOVES[law]
            f=field.ravel()
            self.assertAlmostEqual(float(weight@(f[a]!=f[b])),expected)

    def test_preference(self):
        data=np.random.default_rng(131).integers(-30,31,size=576).tolist()
        model=dict(values=data,tau=[0]*7,blank=False,cut=False)
        i,j,_=p.MOVES['run']
        z=r.predict((i,j),model)
        self.assertTrue(np.array_equal(z,1+(np.array(data)[i]*np.array(data)[j]<0)))


if __name__=='__main__':
    unittest.main()
