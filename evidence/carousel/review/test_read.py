"""Counterexamples, tariff and finite conditional checks. No development data required."""
import unittest
import os
import numpy as np
if __package__:
    from .read_motion import INITIAL,artifact,eligible,machine,exercise,tokens,step,trajectory
    from .read_grade import calibrate
    from .read_limits import causal,contact,histogram,invert,windows
    from .read_genie import best,conceal,outputs
    from .read_factor import forecast,menu_hist,unpack,posterior
else:
    from read_motion import INITIAL,artifact,eligible,machine,exercise,tokens,step,trajectory
    from read_grade import calibrate
    from read_limits import causal,contact,histogram,invert,windows
    from read_genie import best,conceal,outputs
    from read_factor import forecast,menu_hist,unpack,posterior


class Read(unittest.TestCase):
    def test_single_pass(self):
        s=step((INITIAL,(0,)*6),(0,-1,-1,0,0,0),1)
        self.assertEqual(s[0][:3],(0,1,3))
        self.assertEqual(step(s,(1,1,-1,0,0,0),1)[0][:3],(1,1,3))
        self.assertEqual(step(s,(1,-1,0,0,0,0),1)[0][:3],(1,0,3))

    def test_window(self):
        repeat=(12,0,0,2,12,5)
        self.assertEqual(histogram(repeat),invert(windows(repeat)))
        self.assertEqual(windows(repeat)[12],5)
        self.assertEqual(causal()[-1],[[2,3],[2,2]])
        self.assertFalse(contact([(-1,-1,-1,1,1,1)],7))
        self.assertTrue(contact([(-1,-1,-1,1,1,1)],8))

    def test_bytecode(self):
        for mode in range(3):
            spec=[mode,[[v]*7 for v in (-1,0,1,-1,1,1)]]
            data=artifact(spec)
            vm=machine(data)
            for key,value in [('charge',0),('sha','bad'),('raw',data['raw']+' ')]:
                with self.assertRaises(ValueError):
                    machine(data|{key:value})
            state=vm.initial
            for cmd in (0,1,7,4,0,1):
                options={vm.step(state,cmd+8*q)[0] for q in range(13)}
                self.assertEqual(len(options),1)
                state=options.pop()
        for spec in [[3,[[0]*7]*6],[2,[[True]*7]*6],[0,[[2]*7]*6]]:
            with self.assertRaises(ValueError): artifact(spec)
        for word in ([0]*5+[13],[8]+[0]*5,[-1]*6):
            with self.assertRaises(ValueError): tokens([word])

    def test_offset(self):
        self.assertEqual(calibrate(np.array([2,2,2]),[0,4]),(2,[0,0,1,0,0,1,0]))
        bill=dict(cpu=2.5,wall=3.,kib=512*1024)
        self.assertTrue(eligible(bill,bill))
        self.assertFalse(eligible(bill,bill|{'cpu':2.51}))
        self.assertFalse(eligible(bill|{'kib':bill['kib']+1}))

    def test_difference(self):
        f=np.array([[0,3],[3,6],[5,6],[2,4]])
        ok=np.array([True]*4)
        count=best(ok,((f[:,1]-f[:,0])%7)[:,None]).item()
        self.assertEqual(count,2)
        for j in range(7):
            # Across four environments, first contestant output is arbitrary zero.
            hits=sum(max(int(d==a)+int((j+d)%7==b) for d in range(7)) for a,b in f)
            both=sum((b-a)%7==j for a,b in f)
            self.assertLessEqual(both,count)
            self.assertEqual(hits,4+both)
        x=[[1,2,3,4,5,0]]
        targets=[[[1,1,0,0,6,0],[6,6,1,0,0,0]]]
        self.assertEqual(conceal(x,targets,pair=True).tolist(),[5])

    @unittest.skipUnless('CAROUSEL_READ_COLUMN' in os.environ,'column kernel')
    def test_replacement(self):
        spec=[2,[[v]*7 for v in (1,-1,0,0,0,0)]]
        x=[[1,0,3,1,0,1],[1,1,1,0,1,0]]
        self.assertEqual(outputs(spec,1,x).shape,(729,2))

    @unittest.skipUnless('CAROUSEL_READ_FACTOR' in os.environ,'factor kernel')
    def test_factors(self):
        x=[[0,0,0,0,0,0],[0,0,0,0,0,9]]
        boards,laws,fees,_=posterior(x,[3,2],24)
        self.assertEqual([s.mass for s in laws],[3**42]*3)
        self.assertEqual(fees['conditional_entries'],24*729*7)
        probe=[1,0,2,1,2]
        words=[probe+[p] for p in range(13)]
        s=forecast(words,boards)
        self.assertTrue(np.array_equal(menu_hist([probe],boards)[0],
                                       np.stack([(s==i).sum(0) for i in range(7)],1)))
        for row,a in zip(boards,s):
            self.assertTrue(np.array_equal(trajectory(unpack(row),words)[0][:,-1],a))


if __name__=='__main__':
    unittest.main()
