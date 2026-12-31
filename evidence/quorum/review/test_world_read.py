"""Finite adversarial tests on invented wiring and legal observations."""
import unittest
import numpy as np
if __package__:
    from .read_world import FULL,check,different,eligible,head,scalar,trace,twins,verify_masks,world
    from .read_machine import exercise,lower,machine
    from .read_tape import PAL,tables,once
    from .read_row import all_outputs,bits,evolve,normal,options
else:
    from read_world import FULL,check,different,eligible,head,scalar,trace,twins,verify_masks,world
    from read_machine import exercise,lower,machine
    from read_tape import PAL,tables,once
    from read_row import all_outputs,bits,evolve,normal,options


class Quorum(unittest.TestCase):
    def test_collision(self):
        first,second=twins()
        z=different(first,second)
        self.assertEqual(z[2][:2],[0,0])
        self.assertEqual(z[3],[256,256,[240,4063,3999]])
        self.assertEqual(z[5],[1024,512,[75,0,64]])
        for s in (first,second):
            v=machine(lower(s))
            exercise(v,s,list(range(4096)),5,(0,63,64,75,240,4095))

    def test_three_forms(self):
        x=np.arange(4096)
        for k in ('Once','Relay','Lag'):
            s,_=world(603,k)
            vm=machine(lower(s))
            values=exercise(vm,s,x,5,(0,1,7,62,64,65,4095))
            self.assertTrue(np.array_equal(values,values[::-1]^FULL))
            m,w=s
            z=all_outputs(m,w)
            for pos in (0,1,4,65,77,2047):
                for i,n in enumerate((3,5)):
                    load=sum((z[12*i+j]>>pos&1)<<j for j in range(12))
                    self.assertEqual(load,values[pos,n])
            self.assertEqual((values[6,1],values[7,1]),(41,41))
            if m==3:
                self.assertEqual((values[6,2],values[7,2]),(144,1168))
            self.assertEqual(evolve(m,w,bits(x[:32]),2),bits(values[:32,2]))

    def test_head(self):
        # An exact display may lose to the wrong sign on a bad literal.
        cross=[1,[[6,7,8]]*6+[[0,1,2]]*6]
        x=np.array([0,FULL,63,63,63])
        y=trace(cross,x,2)[:,-1]^FULL
        self.assertEqual(head(x,y[:4]),(0,[24,24]))
        self.assertEqual(head(x,y),(0,[24,36]))
        self.assertEqual(trace(cross,[0,FULL,2],2)[:,-1].tolist(),[0,FULL,0])

    def test_boundaries(self):
        b=dict(cpu=2.5,wall=3.,kib=512*1024)
        self.assertTrue(eligible(b,b))
        self.assertFalse(eligible(b,b|{'cpu':2.500001}))
        self.assertFalse(eligible(b|{'kib':512*1024+1}))
        for mask in (True,4096,-1,3.0):
            with self.assertRaises(ValueError): verify_masks([mask])
        for spec in ([0,[[0,1,2]]*12],[1,[]],[3,[[1,2,2]]*12],[4,[]],[False,[]]):
            with self.assertRaises(ValueError): check(spec)
        record=lower(twins()[0])
        for k,v in (('raw',record['raw']+' '),('sha','bad'),('charge',1),('cells',12)):
            with self.assertRaises(ValueError): machine(record|{k:v})

    def test_code(self):
        self.assertEqual(np.unique(tables(PAL[:10]).T,axis=0).shape[0],220)
        self.assertEqual([len(options(i,2)) for i in range(1,4)],[165,165,495])
        s,_=world(603,'Once')
        x=[0,FULL]+PAL[:10]
        self.assertEqual(once(x,[scalar(s,m,2)^FULL for m in x]),[1]*12)
        self.assertEqual(normal(3,[2,4,0]),(2,0,4))


if __name__=='__main__':
    unittest.main()
