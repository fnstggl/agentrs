"""Negative tests for repeated and suppressed histories and the delayed-read intervention."""
import unittest
import numpy as np
if __package__:
    from . import read_delay as rd
else:
    import read_delay as rd


class Delay(unittest.TestCase):
    def test_branch(self):
        self.assertEqual(rd.branch(32,'suppress').tolist(),list(range(24))+[0]*8)
        self.assertEqual(rd.branch(24,'repeat').tolist(),list(range(16))+list(range(8)))
        self.assertEqual(rd.branch(32,'empty').tolist(),list(range(16))+[0]*16)
        self.assertEqual(rd.branch(24,'reopen').tolist(),list(range(24)))

    def test_first(self):
        stream=np.zeros((32,8),int)
        stream[:,0]=6
        raw=stream.tolist()
        stream[24:,0]=5
        stream[24:,1]=1
        self.assertEqual(rd.deviation(raw,[[1]*3]*32,stream)['order'],25)
        self.assertIsNone(rd.deviation(raw[:24],[[1]*3]*24,stream))

    def test_cuts(self):
        spec=[1,[list(range(8))]*6]
        v=rd.rg.assemble(spec)
        cuts=[]
        for i,node in enumerate(v['nodes']):
            if node[0]=='select' and v['nodes'][node[2]][0]=='read':
                cuts.append(i)
                v['nodes'][i]=('select',node[1],node[3],node[3])
        raw=rd.pack(v)
        proposal=dict(spec=spec,cuts=cuts,sha=rd.sha(raw),bytes=len(raw),raw=raw.decode())
        vm,law=rd.cut_check(proposal)
        post=rd.simulate(vm,law,rd.PULSES)
        self.assertTrue(np.array_equal(*post))
        with self.assertRaises(ValueError):
            rd.cut_check(dict(proposal,cuts=cuts[1:]))


if __name__=='__main__':
    unittest.main()
