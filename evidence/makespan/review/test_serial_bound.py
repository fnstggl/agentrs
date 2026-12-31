from collections import Counter
from itertools import combinations
from random import Random
import unittest
if __package__:
    from . import serial_bound as v,stop_check as s
else:
    import serial_bound as v, stop_check as s


class ConditionalLimits(unittest.TestCase):
    def test_tight_serial_cover(self):
        lines=v.cover()
        self.assertEqual(len(lines),31)
        for a,b in combinations(range(24),2):
            assignments=[(0,2)]*24
            assignments[a]=(0,1)
            assignments[b]=(2,3)
            detected=False
            for line in lines:
                missing=any({u//8,t//8}=={a,b} for u,t in zip(line,line[1:]))
                self.assertEqual(missing,v.timing(assignments,line)<2*len(line))
                detected|=missing
            self.assertTrue(detected)

    def test_graph_count(self):
        edges=list(combinations(range(5),2))
        for cap in range(5):
            counts=Counter()
            for p in range(1<<len(edges)):
                occupied=[e for i,e in enumerate(edges) if p>>i&1]
                degrees=[sum(a in e for e in occupied) for a in range(5)]
                if max(degrees)<=cap:
                    counts[len(occupied)]+=1
            self.assertEqual(counts,v.capped_graphs((cap,)*5))

    def test_split_and_alias(self):
        fixed=[(0,1),(0,2)]
        self.assertEqual(v.timing(fixed,[7,15],True),24)
        self.assertEqual(v.timing(fixed,[7,15]),32)
        self.assertEqual(v.signatures(),[2,2,7,7])
        self.assertLess(v.star_bound(13)['worst_mean_hits'],101)
        # Give every type in each lane one of two disjoint pairs.
        gen=Random(199)
        for b in range(5):
            edges=[(2*(i>>b&1),2*(i>>b&1)+1) for i in range(24)]
            for n in range(21):
                line=[gen.randrange(192) for _ in range(n)]
                self.assertEqual(v.timing(edges,line),s.profile(line,b))

    def test_prefix_symmetry(self):
        states={(0,)*8:1}
        for n,total in enumerate((1,3,16,139,1739,28432)):
            self.assertEqual(s.expand_count(states),total)
            states=s.expand(states,n)
            self.assertEqual(len(states),total)
            self.assertEqual(sum(states.values()),28**(n+1))
        self.assertGreater(s.expand_count(states),s.LIMIT)


if __name__=='__main__':
    unittest.main()
