import unittest
from lab.graph import Program
from lab.integer_batch import run
from . import host
from .compile import normalize,build,key,separate


class Test(unittest.TestCase):
    def test_twin(self):
        for h in (13260,13261,13262):
            a,b,c=host.public(h)
            law=host.group(h)
            x,y=law['dose'][0],law['recovery'][0]
            self.assertEqual([host.read(x,0,w) for w in a],[host.read(y,0,w) for w in a])
            q=separate(x,y)
            self.assertEqual((host.read(x,0,q),host.read(y,0,q)),(32,1))
            self.assertEqual(host.read(y,0,q),host.read(y,0,q[:1]+[192]*31))
            self.assertEqual(host.read(x,0,q[:1]+[192]*31),1)
            self.assertEqual(key(x),key([x[1],x[0],0]))

    def test_vm(self):
        h=13260
        prefix,passive,late=host.public(h)
        paid=prefix+passive+late
        words=host.goals(h)
        for g,f in host.group(h).values():
            vm=Program.load(build(g).dump())
            tape=[[q,host.read(g,f,q)] for q in paid]
            norm,head=normalize(tape)
            self.assertEqual(f,head)
            for q,v in norm:
                self.assertEqual(vm.run(q)[-1],v)
            self.assertEqual(run(vm,words)[:,-1].tolist(),[host.read(g,0,q) for q in words])

    def test_separation(self):
        for h in range(602450,602480):
            x=host.group(h)['dose'][0]
            y=host.group(h+1)['dose'][0]
            q=separate(x,y)
            self.assertIsNotNone(q)
            self.assertNotEqual(build(x).run(q)[-1],build(y).run(q)[-1])
            self.assertIsNone(separate(x,[x[1],x[0],0]))


if __name__=='__main__':
    unittest.main()
