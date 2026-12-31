"""Small direct and adverse checks on the behavior and ceiling calculations."""
import unittest
from itertools import product
import numpy as np

if __package__:
    from . import walk_certificate as c, walk_risk as r
else:
    import walk_certificate as c, walk_risk as r


class Check(unittest.TestCase):
    def test_witness(self):
        v=c.witness()
        self.assertEqual(v['normalized_after_probe'],
                         dict(root=[0,1],alias=[1,2],restart=[2,3],thread=[3,0]))
        self.assertEqual(v['two_starts'][0][:2],v['two_starts'][1][:2])
        self.assertNotEqual(v['two_starts'][0][2],v['two_starts'][1][2])
        # Reversing a true identity fails on one asymmetric map.
        maps=((1,2,3,3),(0,0,0,0))
        left=[0]*2+[1]+[0]*15
        right=[0]*14+[1]+[0]*3
        self.assertEqual(c.read(maps,left),c.read(maps,right))
        self.assertNotEqual(c.read(maps,left[::-1]),c.read(maps,right[::-1]))

    def test_composition(self):
        t=c.transition()
        for i in range(0,256,19):
            for j in range(256):
                self.assertEqual(c.T[t[i,j]],c.read([c.T[j],c.T[i]],[0,1]))
        self.assertEqual(c.identities()['checked_pairs'],65536)

    def test_binary(self):
        result=c.signatures()
        self.assertEqual(result['full_behaviors'],6**18-60)
        self.assertEqual(min(result['permutation_unresolved_counts']),11)

    def test_swap(self):
        # Every permutation on a given pair of starts has equal
        # probability under either ordering individually.
        self.assertEqual(c.aliases(1,1)['one_page'],5/24)
        self.assertEqual(c.aliases(4,4)['one_page'],11/12)
        self.assertEqual(c.aliases(6,6)['one_page'],1)

    def test_layout(self):
        rng=np.random.default_rng(820114)
        maps=rng.integers(256,size=(2,30,2,6),dtype='u1')
        starts=rng.integers(4,size=maps.shape[:3],dtype='u1')
        tail=rng.integers(6,size=(2,17),dtype='u1')
        v,h=r.prefix_image(maps,tail)
        codes=r.TRANS[v[:,:,:,None],maps]
        for b,i,j in product(range(2),range(30),range(2)):
            fields=[c.T[a] for a in maps[b,i,j]]
            self.assertEqual(c.T[h[b,i,j]],c.read(fields,tail[b,-8:]))
        for carry in (False,True):
            u,w=r.schedule(codes,starts,carry)
            for b,i,a,s in product(range(2),range(30),range(6),range(2)):
                z=(int(starts[b,i,0 if carry else 1])+s)%4
                for page in ([0,1] if carry else [1]):
                    for t in [a,*tail[b]]:
                        z=c.T[maps[b,i,page,t]][z]
                self.assertEqual((u,w)[s][b,i,a],z)
            for n,eq in r.partition(u,w):
                signatures=[(tuple(u[0,:n,j]),tuple(w[0,:n,j])) for j in range(6)]
                for a,b in product(range(6),repeat=2):
                    self.assertEqual(eq[0,a,b],signatures[a]==signatures[b])

    def test_occupancy(self):
        self.assertEqual(r.height(2),1.25)
        self.assertEqual(r.height(6)/6,.4697265625)
        tbl=np.array([0]+[r.height(k) for k in range(1,7)])
        a=r.average(np.ones((1,6,6),bool),np.array([[0,0,1,1,1,3]]),tbl)
        self.assertAlmostEqual(a['first_exact'],1/6)
        self.assertEqual(a['arbitrary_quality'],.5)
        self.assertEqual(a['perm_quality'],.4697265625)
        b=r.average(np.eye(6,dtype=bool)[None,:,:],np.array([[0,0,1,1,1,3]]),tbl)
        self.assertEqual(b['both_quality'],1.)


if __name__=='__main__':
    unittest.main()
