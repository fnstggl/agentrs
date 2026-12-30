"""Membership and graph fixtures. No true device enters the learner."""
from itertools import combinations_with_replacement,product
from random import Random
import unittest
from lab.polarity import Limit,compile_relation
from splice.review.polarity_check import rotating
if __package__:
    from . import forward as f
else:
    import forward as f


def last(a,world,w):
    table,decoder=world
    z=0
    for x in w:
        z=table[a*z+x]
    return decoder[z]


class Port:
    def __init__(self,a,worlds):
        self.a,self.worlds=a,worlds
        self.calls={}
        self.events=0

    def buy(self,j,w):
        if not (type(w) is tuple and w and len(w)<=256 and all(0<=x<self.a for x in w)):
            raise AssertionError("invalid paid word")
        if (j,w) in self.calls:
            raise AssertionError("repeated payment")
        self.events+=len(w)
        if self.events>2**22 or len(self.calls)>=65536:
            raise Limit("purchases",dict(calls=len(self.calls)))
        self.calls[j,w]=last(self.a,self.worlds[j],w)
        return self.calls[j,w]

    def ask(self,w):
        return bytes(self.buy(i,w) for i in range(len(self.worlds)))


def agree(a,F,G):
    # Only run after acquisition. Test all positive paths in a component pair.
    t,b=F
    u,h=G
    todo=[(0,0)]
    for i,j in todo:
        for x in range(a):
            z,k=t[a*i+x],u[a*j+x]
            if b[z]!=h[k]:
                return False
            if (z,k) not in todo:
                todo.append((z,k))
    return True


def smoke_probes():
    rng=Random(64731)
    return [tuple(rng.randrange(3) for _ in range(rng.randint(1,64))) for _ in range(128)]


class Forward(unittest.TestCase):
    def test_two_state_pairs(self):
        choices=list(product(product(range(2),repeat=4),product(range(2),repeat=2)))
        for options in combinations_with_replacement(choices,2):
            port=Port(2,options)
            actual=f.fit(2,port.ask,())
            expected,_=compile_relation(2,options)
            self.assertEqual(actual.dump(),expected.dump())

    def test_stress(self):
        for m in (3,5,8,15):
            family=rotating(m)
            for scalar in ((False,True) if m<=5 else (True,)):
                port=Port(3,family)
                qs=iter(smoke_probes())
                if scalar:
                    fitted=f.fit_scalar_model(3,m,port.buy,qs)
                else:
                    fitted=f.fit_model(3,port.ask,qs)
                for (j,w),b in port.calls.items():
                    self.assertEqual(last(3,fitted[j],w),b)
                for old,new in zip(family,fitted,strict=True):
                    self.assertTrue(agree(3,old,new))
                if m<=5:
                    self.assertEqual(compile_relation(3,family,state_cap=256)[0].dump(),
                                     compile_relation(3,fitted,state_cap=256)[0].dump())
                else:
                    with self.assertRaises(Limit) as err:
                        compile_relation(3,fitted,state_cap=256)
                    self.assertEqual(err.exception.kind,"states")

    def test_alias(self):
        # Two responders agree on every purchased observation. The second
        # emits a one only on a single specific word.
        goal=(0,1,0,1,1,0,1)
        n=len(goal)
        table=[i+1 if i<n and goal[i]==x else n+1 for i in range(n+2) for x in range(2)]
        target=(table,[int(i==n) for i in range(n+2)])
        hidden=Port(2,[target])
        plain=Port(2,[([0,0],[0])])
        probes=[(0,1),(0,1,1,0,1)]
        fitted=f.fit_model(2,hidden.ask,probes)
        self.assertEqual(fitted,f.fit_model(2,plain.ask,probes))
        self.assertEqual(hidden.calls,plain.calls)
        self.assertFalse(agree(2,target,fitted[0]))
        self.assertNotEqual(last(2,target,goal),last(2,fitted[0],goal))
        extra=Port(2,[target])
        revealed=f.fit_model(2,extra.ask,probes+[goal])
        self.assertTrue(all(last(2,revealed[j],w)==b for (j,w),b in extra.calls.items()))
        self.assertEqual(last(2,revealed[0],goal),1)
        # Paying for the missed word can still leave an unseen false positive.
        self.assertEqual(last(2,revealed[0],(1,)+goal),1)
        self.assertEqual(last(2,target,(1,)+goal),0)

    def test_permutation(self):
        family=rotating(4)
        altered=[(v,[x^int(i%2) for x in b]) for i,(v,b) in enumerate(reversed(family))]
        port=Port(3,family)
        graph=f.fit(3,port.ask,smoke_probes())
        for mode in ("scalar","vector"):
            other=Port(3,altered)
            if mode=="scalar":
                restored=f.fit_scalar(3,4,other.buy,smoke_probes())
            else:
                restored=f.fit(3,other.ask,smoke_probes())
                self.assertEqual({w for j,w in other.calls},{w for j,w in port.calls})
            self.assertEqual(restored.dump(),graph.dump())

    def test_failure(self):
        def stop(w):
            raise Limit("driver",dict(interrupted=1))
        with self.assertRaises(Limit) as err:
            f.fit(2,stop,())
        self.assertEqual(err.exception.kind,"driver")
        with self.assertRaises(ValueError):
            f.fit(2,lambda w:b"\x02",())
        for q in ((),(-1,),(2,),(False,)):
            with self.assertRaises(ValueError):
                f.fit(2,lambda w:b"\x00",[q])


if __name__=="__main__":
    unittest.main()
