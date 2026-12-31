"""Small fixtures for branch isolation and action-score masking."""
import unittest
import numpy as np
import torch
if __package__:
    from . import probe_review as p,action_review as a
else:
    import probe_review as p,action_review as a


class Choices(unittest.TestCase):
    def test_columns(self):
        for n in (6,10,14,18):
            for j in range(4):
                short=p.indices(n,j,False)
                late=p.indices(n,j,True)
                self.assertEqual(short[-1],n+j)
                self.assertEqual(late[:-2],short)
                self.assertEqual(late[-2:],[n+4,n+5])
                self.assertTrue(all(k<24 for k in late))
        with self.assertRaises(ValueError):
            p.indices(18,4,False)

    def test_pairing(self):
        for n in range(4):
            length,x,y,menu=p.draws(2576,n)
            for words,pats in zip(x,menu,strict=True):
                options=words[length:length+4]
                self.assertEqual(len(set(map(tuple,options))),4)
                connectors=set((options//4).ravel())-{8}
                self.assertEqual(connectors,{(length-2)%8})

    def test_credit(self):
        v=np.arange(16).reshape(2,4,2).astype('f8')
        np.testing.assert_equal(a.values(v,'scrambled').numpy(),v[:,[3,0,1,2],1]*100)
        np.testing.assert_equal(a.values(v,'horizon').numpy(),v[:,:,1]*100)
        np.testing.assert_equal(a.values(v,'myopic').numpy(),v[:,:,0]*100)
        ans=a.assess(np.array([[2,2,0,0],[1,2,0,9]]),v)
        self.assertEqual(ans['choices'],[0,3])
        self.assertEqual(ans['hits'],1)

    def test_blind_and_validation(self):
        q=np.random.default_rng(8581).normal(size=(1200,4,40)).astype('f4')
        first,mu,sigma=a.normalize(q,'blind')
        q[:,:,16:]=1e6
        updated,_,_=a.normalize(q,'blind')
        self.assertTrue(torch.equal(first,updated))
        q[1000:]=1e6
        changed,b,c=a.normalize(q,'blind')
        self.assertTrue(torch.equal(first[:1000],changed[:1000]))
        np.testing.assert_equal(mu,b)
        np.testing.assert_equal(sigma,c)

    def test_outside_mask(self):
        rng=np.random.default_rng(33190)
        x=rng.integers(36,size=(1,6,8),dtype='i2')
        offers=rng.integers(36,size=(1,4,8),dtype='i2')
        y=rng.integers(2,size=x.shape,dtype='i1')
        bank,k=p.r.variants(np.zeros((1,9,2,3),dtype='i2'))
        mask=k==np.arange(72)
        coeff=np.broadcast_to([.5,.34],(1,72,2))
        score=np.zeros_like(mask,dtype='f4')
        def query(v):
            return p.descriptors(x,y,offers,(bank,mask,coeff,v,[0],None))
        normal=query(score)
        score[~mask]=5
        modified=query(score)
        for j in (1,2,3):
            np.testing.assert_equal(normal[j],modified[j])
        self.assertTrue(np.all(normal[0][:,:,30:32]!=modified[0][:,:,30:32]))
        np.testing.assert_equal(normal[0][:,:,:16],modified[0][:,:,:16])


if __name__=='__main__':
    unittest.main()
