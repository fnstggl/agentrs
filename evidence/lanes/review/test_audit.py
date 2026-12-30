"""Adversarial inversion fixtures and altered-record checks."""
from copy import deepcopy
from hashlib import sha256
import importlib.util
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from lanes import design,equivalence as eq

if __package__:
    from . import audit
else:
    import audit


def fixture(active=(),constrained=()):
    # Nonuniform target orientations. Force every stage to stay within
    # these four unordered pairs using repeated-wave isolation tests.
    ordered = [(5,2),(0,7),(4,1),(3,6)]
    mask = [sum(1<<i for i in p) for p in ordered]
    digs = [1<<i for i in range(8)]
    probes = digs+[255-z for z in digs]+mask
    probes += [(1<<a[0])+(1<<b[0]) for a,b in combinations(ordered,2)]
    def reply(x,changed=()):
        v = list(x)
        for k,(i,j) in enumerate(ordered):
            v[i],v[j] = sorted([x[i],x[j]],reverse=k in changed)
        return v
    paid = []
    for m in probes:
        x = [(m>>i)&1 for i in range(8)]
        paid.append([x,x,reply(x)])
    x = [3]*8
    for k,(i,j) in enumerate(ordered):
        if k in set(active)|set(constrained):
            x[i],x[j] = 6,1
    paid.append([[0]*8,x,reply(x,active)])
    return paid


class Challenge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Compile the reviewed native implementation outside the checkout.
        cls.tmp = TemporaryDirectory()
        dest = Path(cls.tmp.name)
        hashes = {"cpp":"a3ce604638b0428a2fce0dcdac2896e6a310b2e2001b9b153d34a558ca685b74",
                  "py":"69251a67cb6d2ec4066f1cdb2966a92f566301522bbc7596606d39afd828e2b1"}
        for ext,expected in hashes.items():
            path = "inverse."+ext
            raw = (Path("lanes")/path).read_bytes()
            if sha256(raw).hexdigest()!=expected:
                raise ValueError("changed search source")
            (dest/path).write_bytes(raw)
        spec = importlib.util.spec_from_file_location("checked_inverse",dest/"inverse.py")
        cls.inv = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.inv)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_selective_witnesses(self):
        for must,forbid in [([],[]),([2],[]),([1],[0,2]),([2,0],[3]),([],[0,2,3]),([0,2,3],[])]:
            rows = fixture(must,forbid)
            expected = []
            for size in (0,1,2):
                for switched in combinations(range(4),size):
                    if set(must)<=set(switched) and not set(forbid)&set(switched):
                        count = [6,3,1][size]*1024
                        expected.append((4096 if size==0 else 0,count))
            programs,record = self.inv.bank(rows)
            self.assertTrue(record["complete"])
            self.assertEqual(len(programs),len(expected))
            self.assertEqual(sorted(expected),sorted(zip(record["direct_by_class"],record["delayed_by_class"])))
            for g in programs:
                self.assertTrue(all(eq.predict(g,0,[a,b])==y for a,b,y in rows))

    def test_caps(self):
        rows = fixture([1,2],[0,3])
        for arg,n,reason in (("supports",1024,"support"),("triples",1,"triples"),("joins",1,"joins")):
            raw,stats = self.inv.enumerate_codes(rows,**{arg:n})
            self.assertFalse(stats["complete"])
            self.assertEqual(stats["stop"],reason)
            self.assertLessEqual(len(raw),1024)
        raw,stats = self.inv.enumerate_codes(rows,supports=1025)
        self.assertTrue(stats["complete"])
        self.assertEqual(len(raw),1024)

    def test_rare_bound(self):
        for high in combinations(range(8),4):
            a,b = design.rare_twin(high)
            value = sum(1<<i for i in high)
            incoming = self.inv.signature(b)
            self.assertEqual([q for x,y,q in incoming if q],[1<<value]*2)
            self.assertEqual(eq.disagreement(a,b)[0]*2450,69*40320**2)

    def test_altered_pilot(self):
        root = Path("lanes")
        record = audit.read(root,0,not (root/"pilot-0.xz.b64").exists())["direct"]["active"]
        with TemporaryDirectory() as tmp:
            import subprocess
            exe = Path(tmp)/"challenge"
            subprocess.run(["g++","-O2","-std=c++17",Path(__file__).with_name("reverse.cpp"),"-o",exe],check=True)
            support = audit.expand(audit.reverse(exe,record["paid"][1:8]))
        def check(row):
            audit.path(0,"direct","active",row,support,audit.Counter())
        check(record)
        for field in ("gains","count","head","weights","selection"):
            d = deepcopy(record)
            if field=="gains":
                item = d["session"]["log"][0]
                item["decision"]["gains"][0] += 1
                item["seal"] = audit.sha({k:item[k] for k in ("prefix","query","decision")})
            elif field=="count":
                d["cap"]["16"]["structural"]["direct"] += 1
            elif field=="head":
                d["cap"]["16"]["head"] ^= 1
            elif field=="weights":
                d["cap"]["16"]["structural"]["weights"][0] += 1
            else:
                d["cap"]["16"]["rank"]["chosen"] += 1
            d["lock"] = audit.sha(d["cap"]["16"])
            with self.subTest(label=field), self.assertRaises(ValueError):
                check(d)


if __name__=="__main__":
    unittest.main()
