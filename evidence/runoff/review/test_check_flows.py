"""Stress delayed writes, terminal timing, drainage, grading and legal domains."""
import json
import unittest
if __package__:
    from . import check_flows as c
else:
    import check_flows as c


class TestFlows(unittest.TestCase):
    def model(self,law='Transit'):
        return [law,[2,6,4,4,4,4,4,4],[[0,1],[2,3],[4,5],[6,7]]]

    def verify(self,model,line,expected):
        self.assertEqual(c.trace(model,line),expected)
        self.assertEqual(c.Interpreter(c.assemble(model)).run(line),expected)

    def test_delay(self):
        self.verify(self.model(),[16,16],[0,0])
        self.verify(self.model(),[16,16,0],[0,0,8])
        self.verify(self.model('Direct'),[16,16],[0,8])
        # Full sink, a queued eight and simultaneous local eight reach address 22.
        self.verify(self.model(),[34,16,16,34],[2,2,8,24])
        # Dry the full sink before a new delivery. No evaporation inside the queue.
        self.verify(self.model(),[34,16,1],[2,2,7])
        # Delivery to a dry, empty sink is not evaporated on arrival.
        self.verify(self.model(),[16,1,34],[0,0,8])
        # The second dry event is clipped at zero for an empty source.
        self.verify(self.model(),[16,1,1,1,1,1,1,1,34],[0]*8+[2])

    def test_read_after_write(self):
        legal=dict(initial=[3],nodes=[['input'],['write',0,0],['read',0]],out=2)
        vm=c.Interpreter(c.canonical(legal))
        self.assertEqual(vm.run([4,5]),[3,4])
        self.assertEqual(vm.run([5,4]),[3,5])
        raw=c.assemble(self.model())
        changed=json.loads(raw)
        idx=next(i for i,v in enumerate(changed['nodes']) if v[0]=='read'
                 and any(u[:2]==['write',v[1]] for u in changed['nodes'][:i]))
        write=next(u for u in changed['nodes'][:idx] if u[:2]==['write',changed['nodes'][idx][1]])
        next_use=next(node for node in changed['nodes'][idx+1:] if node[0]=='combine' and idx in node[1:])
        next_use[next_use.index(idx)]=write[2]
        self.assertNotEqual(c.Interpreter(c.canonical(changed)).run([16,16]),[0,0])

    def test_bad_input(self):
        m=self.model()
        for line in ([-1],[144],[True],list(range(7)),[]):
            with self.assertRaises(ValueError):
                c.bill([line])
        m[2][-1]=[0,7]
        with self.assertRaises(ValueError):
            c.assemble(m)
        for nodes,out in [([['input'],['write',0,0],['write',0,0]],0),
                          ([['input'],['write',0,0]],1),
                          ([['combine',0,0]],0),
                          ([['input'],['gather',0,[1]*16385]],1)]:
            with self.assertRaises(ValueError):
                c.Interpreter(c.canonical(dict(initial=[0],nodes=nodes,out=out)))
        vm=c.Interpreter(c.canonical(dict(initial=[],nodes=[['input'],['combine',0,0]],out=1)))
        with self.assertRaises(ValueError):
            vm.run([1<<30])

    def test_calibration(self):
        self.assertEqual(c.fit([0,0],[-17,-17]),1.)
        self.assertEqual(c.fit([2,2],[-10,-10]),-1.15)
        self.assertEqual(c.fit([2,2],[-1,-1]),-.5)
        self.assertEqual(c.fit([2,2],[10,10]),1.15)
        self.assertEqual(c.score([0,1],1,[2,3.00001])[0],1)
        self.assertEqual(c.expected_hits([0,0],-1,[0,1,2]),2)
        self.assertAlmostEqual(c.expected_hits([1],1.15,[10]),
                               1-c.gaussian_error(.4))
        self.assertEqual(c.gaussian_error(0),.5)


if __name__=='__main__':
    unittest.main()
