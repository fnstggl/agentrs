"""Focused mutations for the offline deployment reviewer."""
from itertools import product
import unittest
if __package__:
    from . import paired_check as p
else:
    import paired_check as p


class TestGrade(unittest.TestCase):
    def test_exact_language(self):
        # The start bit alone is irrelevant when reset has no incoming edge.
        a=(1,1,1)*2
        self.assertEqual(p.language(a,(0,1)),p.language(a,(1,1)))
        self.assertEqual(p.language(a,(0,1)),p.language((0,0,0),(1,)))
        self.assertNotEqual(p.language(a,(0,1)),p.language((0,0,0),(0,)))
        words=[q for n in (1,2,3,4) for q in product(range(3),repeat=n)]
        signatures={}
        for table in product(range(2),repeat=6):
            for bit in product(range(2),repeat=2):
                trace=tuple(bit[p.t.step(table,q)] for q in words)
                key=p.language(table,bit)
                self.assertEqual(signatures.setdefault(trace,key),key)
        self.assertEqual(len(signatures),len(set(signatures.values())))

    def test_majority_after_new_conflicts(self):
        states=p.np.array([[0,0,0,1]])
        a=p.heads(states[:,:2],[0,1])
        b=p.heads(states,[0,1,1,0])
        self.assertEqual(a[0,:2].tolist(),[0,0])
        self.assertEqual(b[0,:2].tolist(),[1,0])
        self.assertEqual(p.execute("000",[[0,1],[2],[1,2]]),[0,0,0])

    def test_invalid_return_or_tampered_digest(self):
        with self.assertRaises(ValueError):
            p.parse("020")
        data={name:dict(pool=["000"],export="0"*64) for name in p.ARMS}
        data["last"]["pool"]=["012012012"]
        data["two"]["pool"]=["012345678"*3]
        for name in p.SEARCH:
            data[name]["work"]=dict(full=1,tested=1,proposals=0)
        with self.assertRaisesRegex(ValueError,"selected bytes"):
            p.candidates(dict(bank=data))


if __name__=="__main__":
    unittest.main()
