"""Check D01 against a root-first rotation matrix calculation on full prefixes."""
from itertools import product
from random import Random
import unittest

from lab.graph import Program

if __package__:
    from .compile import build, pack, unpack
else:
    from compile import build, pack, unpack


UNIT = ((1,0,0),(0,1,0),(0,0,1))
TURN = {1:((1,0,0),(0,0,-1),(0,1,0)),
        2:((0,0,1),(0,1,0),(-1,0,0)),
        3:((0,-1,0),(1,0,0),(0,0,1))}


def dot(left,right):
    return sum(a*b for a,b in zip(left,right,strict=True))


def pose(links,prefix):
    position = [0]*3
    frame = UNIT
    for axis,offset,drives,play in links:
        pulses = [1 if k<6 else -1 for k in prefix if k!=12 and k%6 in drives]
        turns = sum(s for i,s in enumerate(pulses) if not play or i==0 or pulses[i-1]==s)
        count = (-turns if axis<0 else turns)%4
        for _ in range(count):
            columns = list(zip(*TURN[abs(axis)]))
            frame = [[dot(row,column) for column in columns] for row in frame]
        position = [v+dot(row,offset) for v,row in zip(position,frame,strict=True)]
    return position


class ArmCompiler(unittest.TestCase):
    def exercise(self,links,tape):
        graph = build(links)
        self.assertIs(type(graph),Program)
        vm = Program.load(graph.dump())
        self.assertEqual(vm.dump(),graph.dump())
        self.assertEqual(vm.dump(),build(links).dump())
        stream = list(tape)+[12]
        expected = [pose(links,stream[:i]) for i in range(len(stream))]
        actual = [unpack(v) for v in vm.run(stream)]
        self.assertEqual(actual,expected)
        self.assertEqual(vm.run(stream),[pack(v) for v in expected])
        return actual

    def test_signed_axes(self):
        for axis,drive,play in product((-3,-2,-1,1,2,3),range(6),(0,1)):
            with self.subTest(axis=axis,drive=drive,play=play):
                self.exercise([[axis,[-1,2,4],[drive],play]],[drive]*5+[6+drive]*6+[drive]*2)

    def test_order(self):
        x,y,z = [1,0,0],[0,-1,0],[0,0,1]
        a = [[1,[0,0,0],[0],0],[2,z,[1],0]]
        b = [[2,[0,0,0],[1],0],[1,z,[0],0]]
        self.assertEqual(self.exercise(a,[0,1]),[z,y,x])
        self.assertEqual(self.exercise(b,[0,1]),[z,y,y])

    def test_reversal(self):
        arm = [[3,[1,0,0],[0,2],1]]
        x,y,z = [1,0,0],[0,1,0],[-1,0,0]
        self.assertEqual(self.exercise(arm,[0,1,12,8,6,2,2,0,12]),[x,y,y,y,y,x,x,y,z,z])
        # A read never clears a previously engaged direction.
        self.assertEqual(self.exercise(arm,[6,12,0,0]),[x,[0,-1,0],[0,-1,0],[0,-1,0],x])

    def test_simultaneous(self):
        arm = [[3,[1,0,0],[1],0],[3,[2,0,0],[1],1]]
        self.assertEqual(self.exercise(arm,[1,7,7]),[[3,0,0],[-2,1,0],[1,2,0],[0,-3,0]])

    def test_random_chains(self):
        rng = Random(887306)
        for n in range(1,7):
            for _ in range(12):
                links = [[rng.choice(list(TURN))*rng.choice([-1,1]),
                          [rng.randint(-4,4) for _ in range(3)],
                          sorted(rng.sample(range(6),rng.choice([1,2]))),
                          rng.randrange(2)] for _ in range(n)]
                self.exercise(links,[rng.randrange(13) for _ in range(48)])


    def test_packing(self):
        for x,y,z in product(range(-24,25),repeat=3):
            encoded = ((x+32)*64+y+32)*64+z+32
            self.assertEqual(pack(x,y,z),encoded)
            self.assertEqual(unpack(encoded),[x,y,z])
        for bad in ([True,0,1],[1.0,2,3],[-25,0,0],[0,25,0],[0,0,25],[],[0,0],None):
            with self.assertRaises(ValueError):
                pack(bad)
        for bad in (-1,0,64**3,True,float(pack(0,0,0)),pack(24,24,24)+1):
            with self.assertRaises(ValueError):
                unpack(bad)
        for bound in (-4,4):
            links = [[1,[bound]*3,[i],0] for i in range(6)]
            self.assertEqual(self.exercise(links,[]),[[bound*6]*3])

    def test_framing(self):
        link = [1,[0,1,2],[1,2],1]
        invalid = [None,[],[link]*7,tuple([link]),[link[:3]],[link+[1]],[tuple(link)],[0]]
        for j,options in enumerate(((True,0,4,-4,1.0),
                ((0,1,2),[True,1,2],[5,0,1],[1,-5,1],[0,0,1.0],[0,1],None),
                ([],[6],[0,-1],[1,0],[1,1],[0,1,2],(0,1),[False],[1.0]),
                (True,1.0,-1,2,None))):
            for bad in options:
                invalid.append([link[:j]+[bad]+link[j+1:]])
        for obj in invalid:
            with self.subTest(obj=obj),self.assertRaises(ValueError):
                build(obj)
        vm = build([link])
        for bad in (-1,13,True,2.0):
            with self.assertRaises(ValueError):
                vm.run([1,bad,12])

    def test_fresh_state(self):
        arm = [[3,[2,0,0],[0],1]]
        vm = build(arm)
        original = vm.dump()
        arm[0][1][0] = -3
        arm[0][2][0] = 4
        self.assertEqual(vm.dump(),original)
        self.assertNotEqual(build(arm).dump(),original)
        self.assertEqual(vm.run([0])[0],pack(2,0,0))
        self.assertEqual(vm.run([6,12]),[pack(2,0,0),pack(0,-2,0)])
        forward,rest = vm.step(vm.initial,0)
        self.assertEqual(rest,pack(2,0,0))
        reverse,moved = vm.step(forward,6)
        self.assertEqual(moved,pack(0,2,0))
        self.assertEqual(vm.step(reverse,12),(reverse,moved))
        self.assertEqual(vm.run([0]*4095+[12])[-1],pack(0,-2,0))

    def test_resource_bounds(self):
        links = [[1+i%3,[1,2,3],[i],1] for i in range(6)]
        vm = build(links)
        charge = len(vm.ops)+sum(len(node[-1]) for node in vm.ops if node[0]=='gather')
        self.assertEqual((len(vm.initial),len(vm.ops),charge,len(vm.dump())),(12,171,285,3402))
        self.assertTrue(all(len(node[-1]) in (6,13) for node in vm.ops if node[0]=='gather'))


if __name__=='__main__':
    unittest.main()
