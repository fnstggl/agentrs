"""Independent small checks of the full grammar, order and narrow prior."""
import os
import unittest
import numpy as np
if __package__:
    from . import whole_read as q
else:
    import whole_read as q


def hold(start,clear):
    # The latest marked event must be a start. Simultaneous start wins.
    state=np.zeros(np.broadcast_shapes(start.shape,clear.shape),bool)
    for t in range(1,8):
        state[...,t]=np.where(start[...,t-1]|clear[...,t-1],start[...,t-1],state[...,t-1])
    return state


def alternatives(x,y,g,r,place):
    flags=((x[None]>>np.arange(12)[:,None,None])&1)!=0
    i,j=np.array(q.PAIR).T
    directed=flags[i]&~flags[j]
    a,b,c,d=np.array(q.ROLE).T
    states=hold(flags[a]&~flags[b],flags[c]&~flags[d])
    bank=np.concatenate([flags,~flags,directed,~directed,states])
    i,j,k,l=q.ROLE[r]
    start,stop=flags[i]&~flags[j],flags[k]&~flags[l]
    if place==0:
        out=states[r]&bank
    else:
        out=hold(start&bank,stop) if place==1 else hold(start,stop|bank)
    return np.count_nonzero((out&flags[g])!=y,axis=(1,2)).astype('i4')


class Whole(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dll=q.lib(os.environ.get('WHOLE_LIB',q.DEFAULT))

    def test_spans(self):
        x=np.random.default_rng(95871).integers(4096,size=(32,8))
        x[:2]=q.a.OPEN
        r=q.ROLE.index((4,5,6,7))
        item=q.ROLE.index((0,1,2,3))+288
        code=[8,r,1,item]
        y=q.pred(code,x).astype('u1')
        _,_,rows,_,_,_,_=q.sweep(self.dll,x,y,[])
        j=int(np.flatnonzero((rows==[8,r]).all(axis=1))[0])*3
        asked=list(range(j,j+3))
        _,_,_,_,p,prior,solutions=q.sweep(self.dll,x,1-y,asked)
        self.assertIn([j+1,item],solutions)
        for site in asked:
            e=alternatives(x,y,8,r,site%3)
            base=prior[site]['before']
            best=-1 if base<=e.min() else int(e.argmin())
            self.assertEqual(prior[site]['code'],[8,r,site%3,best])
            self.assertEqual(prior[site]['future'],q.a.sha(e.tobytes()))
            self.assertEqual(int((e==0).sum()),p[site][1])
        self.assertEqual(q.family_id(code),int('012345678',16))
        self.assertIsNone(q.family_id([4,r,1,item]))
        self.assertIsNone(q.family_id([8,r,2,item]))

    def test_static_skip(self):
        x=np.random.default_rng(713).integers(4096,size=(16,8))
        x[:2]=q.a.OPEN
        y=1-((x>>1)&1)
        code,d,rows,_,p,_,_=q.sweep(self.dll,x,y,[])
        self.assertEqual(q.full_choice([],code,d,rows,p),([1,-1,-1,-1],-1))
        with self.assertRaises(ValueError):
            q.sweep(self.dll,x,y,[0])

    def test_order(self):
        parent=[2,2,-1,-1]
        rows=np.array([[2,2]])
        records=[[18,2],[q.BANK,0],[3,5]]
        self.assertEqual(q.full_choice([1,2,0],parent,2,rows,records),([2,2,2,3],1))
        self.assertEqual(q.full_choice([1,2,0],parent,0,rows,records),(parent,-1))
        with self.assertRaises(ValueError):
            q.full_choice([1],parent,1,rows,records)


if __name__=='__main__':
    unittest.main()
