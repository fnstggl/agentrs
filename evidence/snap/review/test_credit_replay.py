"""Direct ordered-pair and corruption checks for the smaller-installation fit."""
from collections import Counter
from copy import deepcopy
import gzip,json,unittest
import numpy as np
if __package__:
    from . import read_practice as R
else:
    import read_practice as R


def direct(obj,vectors):
    """Explicitly sum over both members of each independent candidate draw."""
    design,direction,truth,perm,tables,prior=obj
    pred=design@vectors.T
    result=np.zeros((3,len(vectors)))
    for i,(z,w) in enumerate(zip(tables,prior)):
        displayed=pred[i]*(1.-2.*float(direction[i,0]))
        for label,y in [(0,truth[i]),(2,truth[i,perm[i]])]:
            # Utilities and forecasts for each individual binary program.
            hit=np.equal(z,y).astype(float)
            guess=(1.+(2.*z[:,:,None]-1.)*displayed[None,:,:])/2.
            residual=guess-hit[:,:,None]
            if label==0:
                result[1]+=4.*np.einsum('i,ijk->k',w,residual*residual)
            change=residual[:,None]-residual[None,:]
            result[label]+=np.einsum('i,j,ijtk->k',w,w,change*change)
    return result


class CreditReplay(unittest.TestCase):
    def test_pairs(self):
        x,permutation,_=R.design(0,1,n=8)
        y,_=R.simulate(0,1,x)
        early,future=x[:,:16],x[:,16:]
        z,profiles,scale,logs=R.proposals(early,y[:,:16],future)
        f,d=R.features(early,y[:,:16],future,profiles,scale)
        t=y[:,16:].reshape(8,-1)
        state=R.update(np.zeros((2,R.DIM,R.DIM+2)),(f,d,profiles[:,0],t,permutation,z),Counter())
        measures=[]
        for a,log in zip(z,logs,strict=True):
            ids=log['ix']
            r=np.array([np.exp((4.*(j==0)-log['errors'][j])/.95)for j in ids])
            measures.append(r/r.sum())
        sample=(f,d,t,permutation,z,measures)
        rng=np.random.default_rng(78642)
        estimate,step=rng.normal(size=(2,R.DIM))*.03
        eps=1.e-4
        points=np.array([estimate,estimate-step*eps,estimate+step*eps])
        result=direct(sample,points)
        for j,(group,col) in enumerate(((0,0),(1,0),(0,1))):
            h=state[group]
            mass=h[0,0]
            matrix=h[:,:R.DIM]
            rhs=h[:,R.DIM+col]
            self.assertAlmostEqual(result[j,0],mass+estimate@matrix@estimate-2*rhs@estimate,places=8)
            analytic=2.*step@(matrix@estimate-rhs)
            self.assertAlmostEqual(analytic,(result[j,2]-result[j,1])/(2*eps),places=6)
            w=R.solve(state,Counter())[j]
            self.assertLess(max(abs(matrix@w-rhs+.0002*max(mass,1.)*w)),1.e-9)

    def test_isolation(self):
        x,_,_=R.design(1,2,n=4)
        y,_=R.simulate(1,2,x)
        def before(labels):
            a,b=x[:,:16],x[:,16:]
            _,p,s,log=R.proposals(a,labels[:,:16],b)
            f,d=R.features(a,labels[:,:16],b,p,s)
            return (R.sha(log),R.sha(f),R.sha(d),R.sha(p))
        old=before(y)
        y[:,16:]^=1
        self.assertEqual(old,before(y))
        y[:,:2]^=1
        self.assertNotEqual(old,before(y))

    def test_records(self):
        with gzip.open(R.ROOT/'practice-0.json.gz') as f:
            tag=json.load(f)['receipts'][0]['event']
        R.inputs(0,0,tag,False,Counter())
        for key in ('first','later','sealed','sites','moves'):
            altered=deepcopy(tag)
            if isinstance(tag[key],str):
                altered[key]=tag[key][:-1]+('1' if tag[key][-1]=='0' else '0')
            else:
                altered[key]+=1
            with self.assertRaises(AssertionError):
                R.inputs(0,0,altered,False,Counter())

    def test_update_order(self):
        # Current focus wins a bonus before reassignment, then noise is applied outside.
        p=np.array([[0,4,7,-1],[0,4,7,-1]])
        c=np.array([[0,1,0,0],[0,1,0,0]])
        x=np.array([[[4,6,4,0]],[[4,6,4,0]]])
        bits,ids=R.apply(p,c,np.array([0,9]),np.zeros(2),x)
        self.assertEqual(bits.tolist(),[[[1,0,1,0]],[[1,1,1,0]]])
        self.assertEqual(ids.tolist(),[[[1,2,1,0]],[[1,1,1,0]]])


if __name__=='__main__':
    unittest.main()
