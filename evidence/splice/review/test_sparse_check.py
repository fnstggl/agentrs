"""Finite falsification checks using public synthetic fixtures only."""
from collections import Counter
from dataclasses import replace
from itertools import product
import unittest

if __package__:
    from . import sparse_check as check
else:
    import sparse_check as check


def direct(model,source):
    """Explicit product of full D01 register vectors with a single source."""
    op,labels = source
    vm = model.graph.program()
    frontier = [(vm.initial,0)]
    for cell,s in frontier:
        for x in range(3):
            nxt,tag = vm.step(cell,x)
            j = op[3*s+x]
            if model.values[tag//2][0]^(tag%2)!=labels[j]:
                return False
            if (nxt,j) not in frontier:
                frontier.append((nxt,j))
    return True


class TestSparseCheck(unittest.TestCase):
    def test_all_two_state(self):
        probes = [w for k in range(1,4) for w in product(range(3),repeat=k)]
        for op in product(range(2),repeat=6):
            for bits in product(range(2),repeat=2):
                fam = [(op,bits)]
                meter = check.Meter(fam)
                fit = check.learn(3,1,meter,probes,"sparse",Counter(),[])
                for model in (fit,replace(fit,values=(bytes([fit.values[0][0]^1]),))):
                    witness,_ = check.certify(model,fam)
                    self.assertEqual(witness is None,direct(model,fam[0]))

    def test_wrong_order(self):
        fam = check.challenge()
        probes = check.public_words()
        meter = check.Meter(fam)
        check.learn(3,1,meter,probes,"sparse",Counter(),[])
        reversed_calls = dict(reversed(list(meter.paid.items())))
        with self.assertRaisesRegex(ValueError,"out-of-order"):
            check.replay(1,reversed_calls,probes)

    def test_refutation(self):
        fam = check.challenge()
        probes = check.public_words()
        self.assertEqual(check.audit(fam,probes)["outcome"],"wrong")
        result = check.audit(fam,[*probes,(0,0)])
        self.assertEqual(result["outcome"],"exact")
        self.assertGreater(result["repairs"],0)

    def test_no_duplicate_billing(self):
        meter = check.Meter(check.challenge())
        self.assertEqual(meter(0,(0,0)),1)
        with self.assertRaisesRegex(ValueError,"repeated"):
            meter(0,(0,0))


if __name__=="__main__":
    unittest.main()
