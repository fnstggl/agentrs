from collections import Counter
from itertools import product
import math
import unittest
import numpy as np
if __package__:
    from . import afterglow_limits as a
else:
    import afterglow_limits as a


def direct(P,A,R,word,kind):
    prev=[0]*5
    past=[0]*5
    ans=[]
    for w in word:
        p,x,m=int(w)//1024,int(w)//32%32,int(w)%32
        nxt=[]
        for j in range(5):
            h=prev[j] if kind=='Fade' else (prev[j]+past[R[j]]+1)//2
            rate=A[p][j]
            z=((4-rate)*h+8*rate*((x>>P[p][j])&1)+2)//4
            nxt.append(z)
        ans.append(sum(val for j,val in enumerate(nxt) if (m>>j)&1))
        prev,past=nxt,prev
    return ans


class Checks(unittest.TestCase):
    def test_orbits(self):
        for d in (1,2,4):
            brute=sum(120//math.prod(math.factorial(v) for v in Counter(row).values())
                      for row in product(range(d),repeat=5))
            self.assertEqual(a.scaled_inverses(d),brute)
        self.assertEqual(a.allowance(0)['recover_at_most'],1/120**8)
        self.assertEqual(a.allowance(0)['alias'],1.)

    def test_conditional_rows(self):
        s,_,_,_,_,tests=a.synthetic(123)
        P,A,R=s
        subset=tests[1][:6]
        p=1
        ids=np.array([0,10,12345,29159])
        for mode in ('Fade','Trail'):
            y=a.model(s,subset,mode,ids,p)
            for j,v in enumerate(ids):
                perm=P.copy()
                speed=A.copy()
                perm[p]=a.PERMS[v//243]
                speed[p]=a.GRID[v%243]
                self.assertEqual(y[j].tolist(),[direct(perm,speed,R,u,mode) for u in subset])
        ids=np.array([0,12,1023])
        y=a.model(s,subset,'Trail',ids)
        for j,v in enumerate(ids):
            self.assertEqual(y[j].tolist(),[direct(P,A,a.RALL[v],u,'Trail') for u in subset])

    def test_third_tick(self):
        for aj,ar in product((1,2,3),repeat=2):
            P=a.PERMS[:1]
            A=[[aj,ar,1,2,3]]
            pair=[1,2,3,4,0]
            twin=[2,2,3,4,0]
            word=[32*(2+int(aj==3))+1,1,1,31,31,31]
            p=direct(P,A,pair,word,'Trail')
            q=direct(P,A,twin,word,'Trail')
            self.assertEqual(p[:2],q[:2])
            self.assertEqual(p[2]-q[2],a.witness()['third_gap'][aj-1][ar-1])
            for mode,y in [('Fade',10),('Trail',5)]:
                self.assertEqual(direct(P,A,pair,[1023,31],mode)[1],y)

    def test_alias(self):
        spec,_,_,_,design,_=a.synthetic(987)
        P,A,R=spec
        perm=P.copy()
        perm[0]=np.where(P[0]<2,1-P[0],P[0])
        w=np.array([[31,1023,126,66,8,0]])
        # In preset 0 use either both bits or neither.
        w &= ~(3<<5)
        changed=(perm,A,R)
        for mode in ('Fade','Trail'):
            self.assertTrue(np.array_equal(a.model(spec,w,mode),a.model(changed,w,mode)))
            word=np.array([[32+(1<<int(np.flatnonzero(P[0]==0)[0]))]])
            self.assertFalse(np.array_equal(a.model(spec,word,mode),a.model(changed,word,mode)))
        coded=design['coded'][:11]
        for p in range(8):
            self.assertEqual(len(np.unique(a.B[coded[coded//1024==p]//32%32].T,axis=0)),5)

    def test_integral(self):
        xx=np.arange(-9.,9.,0.0001)
        for m,s in [(0,.08),(7.9,.37),(-3.,2.),(11.,4.)]:
            f=np.exp(-xx**2/2)/math.sqrt(2*math.pi)
            numerical=(f*np.maximum(0,1-np.abs(m+s*xx)/8)).sum()*0.0001
            self.assertAlmostEqual(a.quality(m,s),numerical,places=8)
