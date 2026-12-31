"""Small independent exercises of the finite bounds and dynamics."""
from fractions import Fraction
from random import Random
from itertools import product,combinations
import unittest
from aliases.host import effects
if __package__:
    from . import alias_expect as d,alias_states as st,alias_limits as l,alias_orbit as orbit
else:
    import alias_expect as d,alias_states as st,alias_limits as l,alias_orbit as orbit


class Diagnostics(unittest.TestCase):
    def test_states(self):
        # Compare bit masks and graph semantics to object identity at every edit.
        rng=Random(214744)
        for mode,expected in zip(d.KINDS,(3320,94)):
            self.assertEqual(st.states(mode)['total'],expected)
            for _ in range(250):
                state=d.start(mode),0
                words=[]
                traces=[]
                for step in range(12):
                    i,j=rng.sample(range(4),2)
                    bit=rng.getrandbits(1)
                    op=[i,bit] if rng.randrange(3)==0 else [i,j,bit]
                    state=st.move(mode,state,op)
                    words.append(op if len(op)==2 else [i,j,3*bit])
                    traces.append([(state[1]>>i)&1 for i in range(4)])
                host,_=effects((mode,l.RULE,0),words+[[1]])
                self.assertEqual(host,traces)

    def test_pair(self):
        row=l.paired()
        self.assertEqual(row['bill']['readings'],32)
        self.assertEqual(row['different'],64)
        self.assertGreater(row['fresh_accuracy'],.99999)
        # Balanced binary disagreement, all frozen templates and both signs.
        a,b=0b0011,0b0101
        def dist(y,z):
            errors=(y^z).bit_count()
            return min(errors,4-errors)
        self.assertEqual(min(dist(a,q)+dist(b,q) for q in range(16)),2)

    def test_small_channel(self):
        for n,k in product((14,30),range(1,5)):
            a=l.converse(n,k)
            self.assertEqual(Fraction(*a['fraction']),orbit.bound(l.cardinality(4),n,a['allowed_per_leaf']))
        # Compare branch and bound to all subsets on a small artificial metric.
        patterns=[0,1,2,7,15,19,32,127,(1<<4096)-2]
        def feasible(subset):
            for a,b in combinations(subset,2):
                r=(a^b).bit_count()
                if min(r,4096-r)>2:
                    return False
            return True
        best=max(k for k in range(10) if any(feasible(x) for x in combinations(patterns,k)))
        self.assertEqual(orbit.clique(patterns,1),best)

    def test_average(self):
        # Two random background edits, one fixed pair and a fresh mark.
        # Exchangeability supplies the average over pairs for the recurrence.
        for mode in d.KINDS:
            clauses=2
            other=l.RULE[:clauses]
            representatives={(0,0):0,(1,0):192,(1,1):3}
            freq=d.context(clauses)
            words=[([i,b],d.D//16) for i,b in product(range(4),range(2))]
            words.extend(([i,j,representatives[t]],n) for i,j in d.PAIRS for t,n in freq.items())
            self.assertEqual(sum(n for _,n in words),d.D)
            mass=[0,0]
            for (u,p),(v,q) in product(words,repeat=2):
                for t,n in freq.items():
                    for who,bit in product(range(2),repeat=2):
                        line=[u,v,[0,1,representatives[t]],[who,bit],[1-who]]
                        if effects((mode,l.RULE,0),line)[1]!=effects((mode,other,0),line)[1]:
                            mass[who]+=p*q*n
            state={(d.start(mode),d.start(mode)):[1,0,0,0,0]}
            for _ in range(2):
                state=d.push(mode,mode,state,freq)
            self.assertEqual(d.endings(mode,mode,state,freq,2),[Fraction(n,2*4096*d.D*d.D) for n in mass])


if __name__=='__main__':
    unittest.main()
