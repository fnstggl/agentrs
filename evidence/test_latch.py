import unittest
from lab.latch import *
from lab.latch_trial import case,KINDS
from lab.latch_verify import audit


class Feedback(unittest.TestCase):
    def test_scalar_and_parallel(self):
        rng=Random(885)
        ids=np.array(rng.sample(range(len(GRAPHS)),80))
        for i in range(1,15):
            w=[rng.randrange(16) for _ in range(i)]
            self.assertEqual(predict(ids,w).tolist(),
                [terminal(GRAPHS[j].tolist(),w) for j in ids])

    def test_program(self):
        for kind in KINDS:
            r=case(70,0,kind,[14,104,174],[138,234,14])
            self.assertTrue(audit(r,clean=True))
            self.assertEqual(r['arms']['cold'],r['arms']['live'])
            self.assertEqual(len(r['events']),r['work']['paid'])

    def test_bank_is_optional(self):
        p=weights([14,46])
        self.assertTrue((p>0).all())
        self.assertEqual(p.sum().round(),len(ALL)*2)
        self.assertTrue(np.array_equal(p,weights([46,14,14])))
