"""Mutation checks on archived purchases, with optional local checkpoint input."""
from copy import deepcopy
import json
import os
import unittest

if __package__:
    from . import bid_check as review
else:
    import bid_check as review


class TestPurchases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get("STRATA_REVIEW_LOCAL") == "1":
            cls.a, cls.d = [json.loads((review.LOCAL/f"measure-100-dose-credit-{n}.json").read_bytes())
                            for n in (16,32)]
        else:
            paths = review.archive(review.ROOT/"market-100.xz.b64")[0]["paths"]["credit"]
            cls.a, cls.d = paths["before"], paths["after"]

    def invalid(self, mutate):
        z = deepcopy(self.a["log"][0])
        mutate(z)
        z["seal"] = review.sha(z["decision"])
        with self.assertRaises(ValueError):
            review.verify_choice("credit",100,self.a["paid"],0,z)

    def test_intact(self):
        review.verify_rows(100,"dose",self.d["paid"])
        for j,item in enumerate(self.a["log"]):
            review.verify_choice("credit",100,self.a["paid"],j,item)

    def test_late_and_paid_mutations(self):
        paid = deepcopy(self.d["paid"])
        paid[-1][0][0] = (paid[-1][0][0]+1)%192
        with self.assertRaisesRegex(ValueError,"late schedule"):
            review.verify_rows(100,"dose",paid)
        paid = deepcopy(self.d["paid"])
        paid[8][1] += 1
        with self.assertRaisesRegex(ValueError,"instrument response"):
            review.verify_rows(100,"dose",paid)

    def test_resealed_decision(self):
        self.invalid(lambda z:z["decision"].update(head=1))
        self.invalid(lambda z:z["decision"].update(prefix=review.sha(self.a["paid"][:9])))
        self.invalid(lambda z:z.update(prob=z["prob"]+.01))
        self.invalid(lambda z:z["decision"].update(predictions=1))
        self.invalid(lambda z:z["decision"]["native"].update(evaluated=1))
        self.invalid(lambda z:z["decision"]["stats"].update(scored=1))
        self.invalid(lambda z:z["decision"]["common"].update(horizon=1))
        self.invalid(lambda z:z["decision"].update(edits=review.sha([])))
        self.invalid(lambda z:z["decision"]["final"].update(pick=194))
        self.invalid(lambda z:z["decision"].update(expected=[.04]*33))

    def test_polynomial(self):
        for w in ([3,3,4,5,192,9], [9,4,9,192,192,7,7], [192,192]):
            for kind in ("recovery","dose"):
                terms = review.polynomial(w,kind)
                self.assertEqual(terms,review.polynomial(w[::-1],kind))
                for field in range(1<<10):
                    flags = [int((field>>v)&1) for v in w]
                    result = sum(flags)
                    if kind=="recovery":
                        result -= sum(a*b for a,b in zip(flags,flags[1:]))
                    prediction = sum(weight for key,weight in terms.items()
                                     if all((field>>bit)&1 for bit in key))
                    self.assertEqual(prediction,result)
        self.assertEqual(review.polynomial([1,1],"recovery"),review.polynomial([1],"recovery"))
        self.assertNotEqual(review.polynomial([1,1],"dose"),review.polynomial([1],"dose"))

    def test_repeated_or_blank_tokens(self):
        q = [2,1,2,1]+[192]*28
        v = review.substitutions(q)
        self.assertEqual(len(v),194)
        self.assertEqual(v[2],q)
        self.assertEqual(v[1+37][:4],[2,37,2,37])
        self.assertEqual(review.substitutions(review.ZERO)[1+37],[37]*32)


if __name__ == "__main__":
    unittest.main()
