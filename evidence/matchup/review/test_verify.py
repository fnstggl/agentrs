"""Differential examples and tampered copies, never mutate an archive."""
from copy import deepcopy
from pathlib import Path
import unittest
import numpy as np

if __package__:
    from . import verify as v
else:
    import verify as v


class Challenge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.row = v.records(Path("matchup"))[3]
        if cls.row["kind"]!="recode":
            raise ValueError("fixture")

    def test_update_direction_and_separator(self):
        z = [[0,1,1,-1]]
        q = [[[1,2],[3,0]],[[2,1],[3,0]],[[0,1],[2,0]],[[3,3],[3,3]]]
        self.assertEqual([v.answer(z,0,*p) for p in q],[0,1,1,1])
        np.testing.assert_array_equal(v.run(v.compile_bytes(z),[v.encode(*p) for p in q]),[0,1,1,1])

    def test_all_primitive_probes(self):
        x = list(v.isolated())
        words = [v.encode(*p) for p in x]
        for i,e in enumerate(v.E):
            expected = np.ones(len(x),int)
            expected[i] = 0
            np.testing.assert_array_equal(v.run(v.compile_bytes([e]),words),expected)
            self.assertEqual([v.answer([e],0,*p) for p in x],expected.tolist())
        with self.assertRaisesRegex(ValueError,"duplicate"):
            v.compile_bytes([[1,2,0,-1],[2,1,1,1]])

    def test_inversion_and_sealed_tampering(self):
        row = self.row
        pub = v.public(row["group"])
        design = list(v.stream(row["group"],"design",128,10))
        def replay(d):
            return v.transcript(None,d,[],1,pub,"active",design)
        source = row["paths"]["active"]
        replay(source)
        for mutation in ("response","value","pick","prefix","late"):
            path = deepcopy(source)
            log = path["session"]["log"][0]
            if mutation=="prefix":
                log["prefix"] = "0"*64
            elif mutation=="pick":
                log["pick"] = 1
            elif mutation=="late":
                path["paid"][31][2] ^= 1
            else:
                log["forecast"][mutation][0] += .25
            log["seal"] = v.sha({k:z for k,z in log.items() if k!="seal"})
            with self.subTest(change=mutation), self.assertRaises(ValueError):
                replay(path)

    def test_solver_and_lock(self):
        d = self.row["paths"]["passive"]
        v.solve(None,d,d["paid"][:16],1,16)
        for key in ("lock","frozen","beam","inverse","library"):
            p = deepcopy(d)
            sol = p["solves"]["16"]
            if key=="lock":
                p["lock"] = "0"*64
            elif key=="frozen":
                p["frozen"]["inverse"] = [[0,1,0,1]]
                p["lock"] = v.sha(p["frozen"])
            elif key=="beam":
                sol["controls"]["beam"]["levels"][1]["raw"] += 1
            elif key=="library":
                sol["controls"]["library"]["pick"] += 1
            else:
                sol["inverse"]["direct"] += 1
            with self.subTest(change=key), self.assertRaises(ValueError):
                v.solve(None,p,p["paid"][:16],1,16)

    def test_score_and_charges(self):
        row = deepcopy(self.row)
        v.case(None,row)
        row["paths"]["active"]["scores"]["16"]["start"]["iid"] -= 1
        with self.assertRaisesRegex(ValueError,"grade"):
            v.case(None,row)
        row = deepcopy(self.row)
        row["judge"]["16"]["frames"] -= 1
        with self.assertRaisesRegex(ValueError,"judge charges"):
            v.case(None,row)


if __name__=="__main__":
    unittest.main()
