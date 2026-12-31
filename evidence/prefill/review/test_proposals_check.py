"""Targeted tests on independent synthetic form tasks."""
import unittest
import numpy as np
if __package__:
    from . import proposals_check as p
else:
    import proposals_check as p


class BindingReplay(unittest.TestCase):
    def test_repeated_writer(self):
        probes=[(0,[(3,2),(3,2)])]
        last=p.loglinks(probes,[4],False)
        total=p.loglinks(probes,[4],True)
        self.assertEqual(np.count_nonzero(last),0)
        self.assertEqual(np.count_nonzero(total),1)
        self.assertEqual(total[3,0],6.)
        self.assertEqual(p.loglinks(probes,[0],True)[3,0],-6.)

    def test_slot_relabel(self):
        w=np.arange(42).reshape((2,21))%7
        r=w[:,::-1].copy()
        a=p.ids(w,r)
        self.assertEqual(a.tobytes(),p.ids((w+2)%7,(r+2)%7).tobytes())
        w[0,0]=1
        self.assertNotEqual(a.tobytes(),p.ids(w,r).tobytes())

    def test_repair(self):
        rng=np.random.default_rng(5223)
        readers=p.group(rng,16,np.zeros((21,21)))
        weights=(readers[0]==0)*100.
        w,n=p.assign(rng,np.tile(readers[:1],(16,1)),np.tile(weights,(21,1)))
        self.assertEqual(n,6*16)
        for row in w:
            self.assertEqual(len(set(row)),7)

    def test_lengths(self):
        words=[[0,7+6,7+0,6,154],[0,7+5,6,154],[0,7+3,7+2,7+1,6,154]]
        probes=list(map(p.trial,words))
        names=list(range(7))*3
        for law in ('last','total'):
            graph = [law,0,names,names]
            board = np.array([names],dtype=np.int8)
            self.assertEqual(p.ratings(board,board,p.pack(probes),law=='total').tolist()[0],
                             p.execute(graph,words))

    def test_sign_tape(self):
        x=p.OPEN+[[0,7+2,6,154]]*14
        y=[1,1]+[2]*14
        a,u,_=p.replay(x,y,'local')
        b,v,_=p.replay(x,[6-j for j in y],'local')
        self.assertEqual(a,b)
        self.assertEqual(u['history'],v['history'])
        self.assertNotEqual(u['prefix'],v['prefix'])
        v['history'][0]['rounds'][0]['price']=''
        with self.assertRaises(ValueError):
            p.same(u['history'],v['history'],'bad price')

    def test_flat(self):
        for arm in p.ARMS:
            m,s,c=p.replay(p.OPEN+[[0,7,0,155]],[1,1,0],arm)
            self.assertEqual(m,['flat',0,[],[]])
            self.assertEqual(s['history'],[])
            self.assertIsNone(c)


if __name__=='__main__':
    unittest.main()
