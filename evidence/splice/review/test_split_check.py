"""Small refinements, empty reset exceptions and independent binary checks."""
from itertools import product
import unittest

if __package__:
    from . import fiber_check as f, split_check as s
else:
    import fiber_check as f, split_check as s


def endpoint(table,word):
    state = 0
    for t in word:
        state = table[3*state+t]
    return state


def exhaustive_single(hidden,bits,paid):
    # For a one-state base any unary update at each event is legal.
    # Enumerate all 64 two-state machines and test all positive histories
    # with a finite product closure.
    feasible = [False]*4
    fallback = int(sum(y for w,y in paid[:16])>8)
    for op in product(range(2),repeat=6):
        reachable = set(zip(op[:3],hidden[:3]))
        while True:
            following = {(op[3*u+j],hidden[3*v+j]) for u,v in reachable for j in range(3)}
            if following<=reachable:
                break
            reachable |= following
        if any(len({bits[k] for i,k in reachable if i==z})>1 for z in (0,1)):
            continue
        feasible[0] = True
        def decode(size,state):
            sample = [y for q,y in paid[:size] if endpoint(op,q)==state]
            labels = sample or [y for q,y in paid[:size]]
            return int(sum(labels)>len(labels)/2)
        early = [decode(16,z) for z in range(2)]
        late = [decode(32,z) for z in range(2)]
        feasible[1] |= all(early[z]==bits[v] for z,v in reachable)
        accurate = all(late[z]==bits[v] for z,v in reachable)
        feasible[2] |= accurate
        feasible[3] |= accurate and all(early[z]==fallback for z,v in reachable)
    return feasible


class TestSplit(unittest.TestCase):
    def test_recurrence_signature(self):
        words = [w for n in range(1,7) for w in product(range(2),repeat=n)]
        def read(maps,w):
            bit = 0
            for x in w:
                bit = (maps[x]>>bit)&1
            return bit
        observed = {}
        for w in words:
            result = tuple(read(p,w) for p in product(range(4),repeat=2))
            self.assertEqual(observed.setdefault(s.universal(w),result),result)
        self.assertEqual(len(set(observed.values())),len(observed))

    def test_empty_reset(self):
        for hidden,width,extra in (([1]*6,1,False),([1]*3+[2]*6,3,True)):
            y = [0,1,0][:len(hidden)//3]
            paid = [[(0,)*n,y[endpoint(hidden,(0,)*n)]] for n in range(1,33)]
            result = f.minimum([0]*3,hidden,y,paid)
            self.assertEqual((result["width"],result["reset_only"]),(width,extra))

    def test_explicit_binary(self):
        words = [w for size in range(1,5) for w in product(range(3),repeat=size)]
        cases = [([1]*6,[0,1]),([1]*3+[2]*6,[0,1,0]),([0,1,1,1,0,0],[1,0]),
                 ([0]*3,[1]),([1,0,0,0,1,1],[0,1]),([1,2,0,1,1,1,2,0,1],[1,0,1])]
        for hidden,labels in cases:
            for sample in (words[:32],[(1,)*j for j in range(1,33)]):
                paid = [(w,labels[endpoint(hidden,w)]) for w in sample]
                result = f.minimum([0]*3,hidden,labels,paid)
                small = result["width"]<=2
                self.assertEqual([small,small and result["exact16"],small and result["exact32"],
                                  small and result["exact32"] and result["preserve"]],
                                 exhaustive_single(hidden,labels,paid))

    def test_incoming_is_not_recurrence(self):
        # Every word ends in the same event. One toggle remembers the
        # difference between prefixes despite identical incoming edges.
        unmarked = [q+(2,) for q in product((1,2),repeat=6)][:48]
        marked = [(0,)+q for q in unmarked]
        paid = [(q,0) for q in unmarked[:16]]+[(q,1) for q in marked[:16]]
        goals = unmarked[16:]+marked[16:]
        truth = [0]*32+[1]*32
        op = [0]*3
        traces = [s.path(op,q) for q in [w for w,y in paid]+goals]
        edge,_ = s.global_bound(op,paid,truth,traces)
        self.assertEqual(edge["ceiling"],32)
        self.assertEqual(edge["late"][1],32)
        hidden = [1,0,0,0,1,1]
        ability = f.minimum(op,hidden,[0,1],paid)
        self.assertEqual(ability["width"],2)
        self.assertTrue(ability["preserve"] and ability["exact32"])
        self.assertEqual(s.recurrent(op,traces,paid,truth)[3],64)


if __name__ == "__main__":
    unittest.main()
