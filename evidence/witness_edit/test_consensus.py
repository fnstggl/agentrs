import json
from itertools import product
import unittest
from challenge import Challenger
from test_witness import root
from lab.graph import Program
from separate import Learner,HEADS
from edits import fitted

seed = [(b,)*n for n in range(2,6) for b in range(2)]
domain = ((0,1),2,6,1500)
def label(w,j):return int(w[-j]==0)
def start(j=1,cap=22,buys=8):
    a=Challenger([root()],seed,attempts=cap,purchases=buys)
    a.seed([(w,label(w,j)) for w in seed])
    return a

def arm(j):
    a=start(j)
    for _ in range(9):
        d=a.move(lambda w:label(w,j),domain,22)
        if d.action is None:break
    return a

class TestConsensus(unittest.TestCase):
    def test_controlled_fork(self):
        unchanged,changed=arm(1),arm(2)
        self.assertEqual(unchanged.offers[0],changed.offers[0])
        f=changed.offers[0]
        self.assertEqual(f.before.status,'agreement on declared domain')
        self.assertEqual(f.edits,22)
        self.assertEqual(f.choice.action,(0,1))
        self.assertEqual(f.choice.forecast[0],0)
        self.assertTrue(any(Program.load(p).initial and y==1
            for (p,h),y in zip(f.alternatives,f.choice.forecast)))
        for a,j in [(unchanged,1),(changed,2)]:
            self.assertEqual(a.offers[-1].choice.status,'agreement on declared domain')
            self.assertEqual(len(a.bills),22)
            self.assertEqual(len(a.tried),22)
            for offer in a.offers[:-1]:
                d=offer.choice
                self.assertEqual(tuple(int(HEADS[h,Program.load(p).run(d.action)[-1]])
                    for p,h in offer.alternatives),d.forecast)
            idx,h,vm=a.deploy()
            self.assertEqual(len(vm.initial),j-1)
            # Refit from all true observations, even for the frozen control.
            tape=[(a.pool[t],y) for t,y in zip(a.t,a.y)]
            restart=Learner([root()],a.pool)
            restart.seed(tape)
            restart.extend(22)
            self.assertEqual(restart.deploy()[2].dump(),vm.dump())
            self.assertEqual(len(restart.bills),len(a.bills))
            # Select best possible binary head on true paid labels.
            old=min((fitted(root(),head) for head in HEADS),
                    key=lambda p:sum(p.run(w)[-1]!=bit for w,bit in tape))
            test=list(product((0,1),repeat=9))
            score=lambda p:sum(p.run(w)[-1]==label(w,j) for w in test)
            self.assertEqual(score(vm),512)
            self.assertEqual(score(old),512 if j==1 else 256)
            if j==2:
                obj=json.loads(vm.dump())
                obj['nodes'][3][1]=1 # read current input instead of stored value
                self.assertEqual(score(Program(obj)),256)
                obj['nodes'][3][1]=0
                self.assertEqual(Program(obj).dump(),vm.dump())
                self.assertEqual(score(Program(obj)),512)
                self.assertEqual(score(unchanged.deploy()[2]),256)
            print('delay',j-1,'paid',tape[8:],'transitions',a.transitions,
                  'product search',a.explored,'fresh',restart.transitions,
                  'live',score(vm),'cold',score(restart.deploy()[2]),'old',score(old))
    def test_no_free_access(self):
        a=start(cap=0)
        def reject(w):self.fail('unexpected purchase')
        self.assertIsNone(a.move(reject,domain,22).action)
        self.assertFalse(a.bills)
        a=start(buys=0)
        self.assertEqual(a.move(reject,domain,22).status,'purchase cap')
        a=start()
        self.assertEqual(a.move(reject,domain[:-1]+(1,),22).status,'inconclusive: cap')
        self.assertEqual(a.explored,1)
        self.assertFalse(a.bills)
        self.assertIsNone(a.move(reject,None,22).action)
        self.assertEqual(len(a.bills),22)
        self.assertNotIn((0,1),a.pool)
    def test_handshake(self):
        a=start(buys=1)
        f=a.propose(domain,22)
        self.assertIs(a.pending,f)
        self.assertFalse(a.trace)
        with self.assertRaises(ValueError):a.propose(domain,22)
        with self.assertRaises(ValueError):a.receive(f,3)
        a.receive(f,1)
        with self.assertRaises(ValueError):a.receive(f,0)
        self.assertEqual(a.propose(domain,22).choice.status,'purchase cap')
        self.assertEqual(len(a.t),9)
        a=start()
        offer=a.propose(domain,22)
        a.y[0]=1-a.y[0]
        with self.assertRaises(ValueError):a.receive(offer,1)
    def test_progressive_cap(self):
        a=start()
        for _ in range(22):a.expand(1)
        self.assertEqual(len(a.tried),22)
        self.assertEqual(len(a.bills),22)
        a.expand(1)
        self.assertEqual(len(a.bills),22)

if __name__=='__main__':unittest.main()
