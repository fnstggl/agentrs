"""Finite VM checks with a backward search over each paid prefix."""
from random import Random
import unittest

from lab.graph import Program

if __package__:
    from .compile import Emitter, build, flatten
else:
    from compile import Emitter, build, flatten


STATUS = ('status',0,1,2,3,1,2,3)
BALANCE = ('balance',0,1,2,3,4,1,2,3,4)


def direct(spec,rows):
    answers = []
    for i,row in enumerate(rows):
        op = spec[0]
        if op in ('keep','invert','wire'):
            answers.append(row[8+spec[1]] if op=='wire' else row[8]^int(op=='invert'))
            continue
        if op=='status':
            _,q,p,a,b,f,g,w = spec
        else:
            _,q,p,a,b,c,f,g,w,u = spec
        address = next((t[a] for t in reversed(rows[:i]) if t[8+f] and t[p]==row[q]),row[q])
        if op=='status':
            bit = next((t[8+w] for t in reversed(rows[:i]) if t[8+g] and t[b]==address),0)
        else:
            start = max((j for j,t in enumerate(rows[:i]) if t[8+g] and t[c]==address),default=0)
            bit = int(sum(t[8+w]-t[8+u] for t in rows[start:i] if t[b]==address)>0)
        answers.append(row[8]^bit)
    return answers


def random_rows(rng,count):
    return [[rng.randrange(4) for _ in range(8)]+[rng.randrange(2) for _ in range(8)]
            for _ in range(count)]


def row(q=0,p=0,a=0,b=0,c=0,v=0,f=0,g=0,w=0,u=0):
    return [q,p,a,b,c,0,0,0,v,f,g,w,u,0,0,0]


class CompileTest(unittest.TestCase):
    def exercise(self,spec,rows):
        built = build(spec)
        self.assertIs(type(built),Program)
        serialized = built.dump()
        vm = Program.load(serialized)
        self.assertEqual(serialized,vm.dump())
        self.assertEqual(serialized,build(list(spec)).dump())
        self.assertNotIn(spec[0],serialized)
        result = vm.run(flatten(rows))
        self.assertEqual(len(result),16*len(rows))
        self.assertFalse(any(y for i,y in enumerate(result) if i%16!=15))
        self.assertEqual(result[15::16],direct(spec,rows))
        return result[15::16]

    def test_bindings(self):
        rng = Random(484710)
        for j in range(56):
            # Every key and flag role sees every column, including token 16.
            keys = [(j+a)%8 for a in range(5)]
            flags = [1+(j+a)%7 for a in range(4)]
            tape = random_rows(rng,24)
            self.exercise(('status',*keys[:4],*flags[:3]),tape)
            self.exercise(('balance',*keys,*flags),tape)
        for op in [('keep',),('invert',)]+[('wire',w) for w in range(1,8)]:
            self.exercise(op,random_rows(rng,24))


    def test_status_timing(self):
        tape = [row(q=2,p=2,a=1,b=1,f=1,g=1,w=1),
                row(q=2,p=2,a=3,b=1,f=1,g=1),
                row(q=2,p=2,a=1,b=3,g=1,w=1),
                row(q=2,p=2,a=1,b=3),
                row(q=2,b=3,g=1,v=1),
                row(q=2,v=1),row(q=1)]
        self.assertEqual(self.exercise(STATUS,tape),[0,1,0,1,0,1,0])
        # Remap once, even when the destination has a mapping of its own.
        tape = [row(p=1,a=2,b=2,f=1,g=1,w=1),row(p=0,a=1,f=1),row(q=0),row(q=1)]
        self.assertEqual(self.exercise(STATUS,tape),[0,0,0,1])

    def test_reset_inclusive(self):
        tape = [row(q=3,b=1,c=1,g=1,w=1,p=3,a=1,f=1),
                row(q=3,b=1,u=1),row(q=3,b=1,u=1),
                row(q=3,b=1,c=1,g=1,w=1),
                row(q=3,b=2,c=1,g=1,w=1),
                row(q=3,b=2,w=1,u=1),
                row(q=2,b=1,c=2,g=1,w=1),
                row(q=2,b=1,w=1,u=1,v=1),row(q=3,b=2,v=1)]
        self.assertEqual(self.exercise(BALANCE,tape),[0,1,0,0,1,0,1,1,0])

    def test_balance_limits(self):
        for w,u in ((1,0),(0,1)):
            rows = [row(w=w,u=u)]*24
            self.assertEqual(self.exercise(BALANCE,rows),[0]+[w]*23)
            vm = build(BALANCE)
            state = vm.initial
            for token in flatten(rows):
                state,_ = vm.step(state,token)
            self.assertIn(24*(w-u),state)
        self.assertEqual(self.exercise(BALANCE,[row(w=1,u=1)]*24),[0]*24)

    def test_no_history_leakage(self):
        source = list(STATUS)
        vm = build(source)
        source[1] = 7
        fresh = build(STATUS)
        self.assertIsNot(vm,fresh)
        self.assertEqual(vm.dump(),fresh.dump())
        tape = [row(b=0,g=1,w=1),row(q=0)]
        self.assertEqual(vm.run(flatten(tape))[15::16],[0,1])
        self.assertEqual(vm.run(flatten(tape[1:]))[15::16],[0])
        self.assertEqual(fresh.run(flatten(tape[1:]))[15::16],[0])
        rows = random_rows(Random(1903),24)
        complete = vm.run(flatten(rows))
        for n in range(1,25):
            self.assertEqual(vm.run(flatten(rows[:n])),complete[:16*n])
        changed = [r.copy() for r in rows]
        for line in changed:
            line[8] ^= 1
        self.assertEqual(vm.run(flatten(changed))[15::16],[1-b for b in complete[15::16]])

    def test_types(self):
        broken = [None,(),{},'invert',(0,),(['keep'],),('unknown',),('keep',0),
                  ('wire',),('wire',0),('wire',8),('wire',True),('wire',1.0),
                  STATUS[:-1],BALANCE+(0,),('balance',*STATUS[1:])]
        for spec,n in ((STATUS,4),(BALANCE,5)):
            for i in range(1,len(spec)):
                for bad in ((False,1.0,8,-1) if i<=n else (True,0,8,'1')):
                    broken.append(spec[:i]+(bad,)+spec[i+1:])
                if i not in (1,n+1):
                    broken.append(spec[:i]+(spec[i-1],)+spec[i+1:])
        for spec in broken:
            with self.subTest(spec=spec),self.assertRaises(ValueError):
                build(spec)

    def test_frame_and_alphabets(self):
        for rows in (None,[],[row()]*25,[row()[:-1]],[row()+[0]],[None]):
            with self.assertRaises(ValueError):
                flatten(rows)
        self.assertEqual(flatten((tuple(row()),)),row())
        vm = build(('wire',7))
        for i in range(16):
            for bad in (-1,True,1.0,4 if i<8 else 2):
                line = row()
                line[i] = bad
                with self.subTest(i=i,bad=bad):
                    with self.assertRaises(ValueError):
                        flatten([line])
                    with self.assertRaises(ValueError):
                        vm.run(line)

    def test_emitter_delay(self):
        emitter = Emitter()
        slot = emitter.cell(3)
        emitter.write(slot,emitter.node('input'))
        before = emitter.read(slot)
        self.assertEqual(emitter.finish(before).run([7,1,2]),[3,7,1])
        emitter.write(slot,before)
        with self.assertRaises(ValueError):
            emitter.finish(before)


if __name__=='__main__':
    unittest.main()
