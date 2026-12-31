from copy import deepcopy
import unittest
import numpy as np
if __package__:
    from . import service_check as sc
else:
    import service_check as sc


class ServiceChecks(unittest.TestCase):
    def test_context_grid(self):
        p=np.arange(13)
        roots=(1,2)
        word=[9,18,27,4,28,10,22,29]
        raw,k=sc.hypotheses([word],p,roots)
        self.assertEqual(k.tolist(),[3])
        for r,(m,a,b,c,d)in enumerate(sc.CTX.tolist()):
            for i in (0,19,50,95):
                z,f,t=sc.LOCAL[i].tolist()
                if (m<3 and t)or(m<2 and f):
                    continue
                spec=[m,[1,2,z]+[0]*9,[a,c,f]+[0]*9 if m>1 else [],
                      [b,d,t]+[0]*9 if m==3 else []]
                self.assertEqual(raw[0,r,i].tolist(),sc.w.scalar(spec,word))
        with self.assertRaisesRegex(ValueError,'local structure'):
            sc.hypotheses([[9,18,27,36,28,10,22,29]],p,roots)

    def test_memory_tag(self):
        x=sc.START+[sc.START[0]]*3
        y=[[1.]*8]*16
        state=sc.tag(x,y)+sc.encode(sc.prior())
        self.assertEqual(len(state),209897)
        self.assertEqual(sc.encode(sc.unpack(state,16,x,y)),state[65:])
        corrupt=deepcopy(x)
        corrupt[2][0]=72
        with self.assertRaisesRegex(ValueError,'increment memory'):
            sc.unpack(state,16,corrupt,y)
        with self.assertRaises(ValueError):
            sc.unpack(state[:-1],16,x,y)

    def test_trigger(self):
        x=sc.START+[sc.START[0]]*7
        raw=sc.w.signal(sc.w.D01,x)[0]
        y=raw.tolist()
        t={'x':x,'y':y}
        prev=sc.tag(x[:16],y[:16])+sc.w.binary(sc.w.D01)
        expected=(sc.w.D01,sc.w.D01,None)
        for mode in ('fast','cache'):
            _,_,decision=sc.perform(t,expected,mode,16,prev,20)
            self.assertEqual((decision['action'],decision['ticks']),('reuse',0))
        t['y'][19][0]+=10.
        for mode,count in (('fast',1),('cache',3)):
            _,_,decision=sc.perform(t,expected,mode,16,prev,20)
            self.assertEqual((decision['action'],decision['ticks']),('rebuild',count*20*sc.TRIALS))

    def test_caps(self):
        step=dict(cpu=4.75,kib=512*1024,wall=8.)
        goal=dict(fee=dict(cpu=.25,kib=2,wall=.5),execution=dict(step))
        past=dict(cpu=15.,kib=100,wall=20.)
        self.assertTrue(sc.prices(past,step,goal)[1])
        self.assertFalse(sc.prices(past,dict(step,kib=step['kib']+1),goal)[1])
        self.assertFalse(sc.prices(None,dict(step,cpu=4.751),goal)[1])
        self.assertFalse(sc.prices(dict(past,cpu=15.1),step,goal)[1])
