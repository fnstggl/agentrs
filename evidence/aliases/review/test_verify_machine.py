"""Defects in frame boundaries, trigger halves and delayed aliases."""
import json
import unittest

if __package__:
    from . import verify_machine as v
else:
    import verify_machine as v

r=v.r


class MachineTests(unittest.TestCase):
    def test_bounds(self):
        for bad in ([],[[1,0]],[[False]],[[0,1,4096],[1]],[[0,0,3],[0]],[[0],[1]],[[4]]):
            for f in (r.encode,v.pack,v.host.validate):
                with self.assertRaises(ValueError):
                    f(bad)
        too_long=[[0,0]]*6+[[1]]
        with self.assertRaises(ValueError):
            r.price([too_long])
        self.assertEqual(r.price([[[0]]]*32)['readings'],32)
        with self.assertRaises(ValueError):
            r.price([[[0]]]*33)

    def test_timing(self):
        trigger=[[5,6,11]]
        fire=96
        stop=96+2048
        word=[[0,1,fire],[2,1,stop],[1,1]]
        for law in ('Subscribe','Share'):
            graph=v.build(law,trigger)
            test=r.Machine(graph.dump().encode())
            batch=[word+[[j]] for j in range(4)]
            self.assertEqual(test.run(batch),[1,1,0,0])
            self.assertEqual(test.run([[[t]] for t in range(4)]),[0]*4)
        lag=dict(nodes=[['input'],['write',0,0],['read',0]],initial=[7],out=2)
        state,out,_=r.Machine(r.canonical(lag)).tick([[7]],[5])
        self.assertEqual((state.tolist(),out.tolist()),([[5]],[7]))

    def test_damaged_trigger(self):
        graph=json.loads(v.build('Share',v.FIXTURE).dump())
        low=next(j for j,op in enumerate(graph['nodes']) if op==['read',4])
        gate=next(op for op in graph['nodes'] if op[:2]==['gather',low])
        gate[2][:]=[0]*len(gate[2])
        with self.assertRaises(ValueError):
            v.context(r.Machine(r.canonical(graph)),v.FIXTURE)

    def test_damaged_initial(self):
        obj=json.loads(v.build('Share',v.FIXTURE).dump())
        obj['initial'][6]=3
        with self.assertRaises(ValueError):
            v.transitions('Share',v.FIXTURE,r.canonical(obj))

    def test_long(self):
        word=[[j%4,(j+1)%4,4095 if j%2 else 129] for j in range(12)]+[[0]]
        self.assertEqual(len(r.encode(word)),37)
        for law in r.KINDS:
            vm=r.Machine(v.build(law,v.FIXTURE if law in r.KINDS[3:] else []).dump().encode())
            self.assertEqual(vm.run([word]),[0])


if __name__=='__main__':
    unittest.main()
