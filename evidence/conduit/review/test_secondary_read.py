"""Synthetic failures and boundary cases in secondary evidence checks."""
import unittest
from collections import Counter
if __package__:
    from . import transfer_read as transfer,late_read as late,secondary_math as u
else:
    import transfer_read as transfer,late_read as late,secondary_math as u
np,c=u.np,u.c


class Inputs(unittest.TestCase):
    def test_socket_and_rotation(self):
        msg=transfer.terms([2,list(range(30))],list(range(15)))
        self.assertIn([1,0,1,6],msg)
        self.assertIn([1,6,0,12],msg)
        self.assertEqual(transfer.terms([0,[10]],list(range(15))),[])
        wrong=transfer.rotate(msg)
        self.assertEqual(len(transfer.packet(msg)),len(transfer.packet(wrong)))
        self.assertNotEqual(msg,wrong)
        for mutation in ([[2,0,0,1]],[[1,15,0,0]],[[1,1,0,1]],[[1,0,0,1,2]],msg*2):
            with self.assertRaises(ValueError):
                transfer.packet(mutation)

    def test_device_rebinding(self):
        g=692303
        old,_=c.draw(g-100,'Staged')
        new,_=transfer.equipment(g,'Staged','shared')
        src,dest=transfer.socket(g)
        self.assertEqual(transfer.terms(old,src),transfer.terms(new,dest[:15]))
        self.assertNotEqual(old,new)
        self.assertEqual(transfer.equipment(g,'Through','stranger')[0],c.draw(g,'Through')[0])

    def test_mistakes(self):
        t=late.orders(692400,'Through')
        s=late.orders(692400,'Staged')
        self.assertEqual(t['y'],s['y'])
        self.assertNotEqual(t['branches']['actual']['y'][0][0],s['branches']['actual']['y'][0][0])
        self.assertEqual(t['branches']['replay']['x'],t['x'][2:10])
        self.assertEqual(t['moves'],1248)
        for k,mode in (('Through',1),('Staged',2)):
            spec,h=c.draw(692400,k)
            x=t['x']+t['branches']['actual']['x']
            penalty=u.packed_cases(x,c.actual(692400,k,x).tolist())
            self.assertEqual(penalty(*spec),0)
            self.assertGreater(penalty(3-mode,spec[1]),0)

    def test_old_offer(self):
        g={'mode':2,'offers':[[1],[2]],'work':{'restarts':1}}
        self.assertEqual(late.prior_offer(g,[1,[2]]),'conflict')
        self.assertEqual(late.prior_offer(g,[2,[1]]),'duplicate')
        self.assertEqual(late.prior_offer(g,[2,[2]]),'kept')
        with self.assertRaises(ValueError):
            late.prior_offer(g,[2,[3]])

    def test_graph(self):
        raw=c.dump(dict(initial=[],nodes=[['input'],['gather',0,[j%2 for j in range(1024)]]],out=1))
        arm=dict(nodes=2,cells=0,spec=[0,[20]],raw=raw.decode(),bytes=len(raw),
                 sha=c.sha(raw),charge=1026)
        x=[[1<<20,1<<10,1,0,0,0,0,0]]
        z=np.array([[0,1<<20]*8])
        v,_=u.run_vm(arm,x,z,Counter(),{})
        self.assertEqual(v.tolist(),[[1,0,0,0,0,0,0,0]])
        for change in (dict(spec=[0,[0]]),dict(charge=1024),dict(sha='changed')):
            with self.assertRaises(ValueError):
                u.run_vm(dict(arm,**change),x,z,Counter(),{})


if __name__=='__main__':
    unittest.main()
