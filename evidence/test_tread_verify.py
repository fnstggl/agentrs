"""Synthetic worlds only. No outcomes from a research panel."""
from itertools import product
import json
import unittest
from unittest.mock import patch

from lab.tread_verify import grade, unique_object


class Checker(unittest.TestCase):
    def setUp(self):
        g = [[0, 1, 0, 1], [0, 1, 0, 1]]
        self.world = dict(graph=g, labels=[0, 1])
        self.job = dict(rows=[[[i % 2], i % 2] for i in range(16)] + [[[1], 1]]*16,
                        exam=list(map(list, product(range(4), repeat=4))),
                        graphs=dict(good=g, collapsed=[[0]*4], extra=g+[[2]*4],
                                    early=g, late=g), only16=["early"], only32=["late"])

    def test_refits(self):
        r = grade(self.job, self.world)
        for k in ("16", "32"):
            a, b, c = [r[x][k] for x in ("good", "collapsed", "extra")]
            self.assertTrue(a["exact"])
            self.assertEqual((a["hits"], a["floor"], a["pred"]), (256, 0, "01"*128))
            self.assertFalse(b["exact"])
            self.assertEqual((b["hits"], b["floor"], b["labels"]), (128, 128, [int(k=="32")]))
            self.assertEqual((c["states"], c["occupied"], c["labels"]), (3, 2, [0, 1, 0]))
            self.assertTrue(c["exact"])
        self.assertEqual(list(r["early"]), ["16"])
        self.assertEqual(list(r["late"]), ["32"])

    def test_exact_looks_beyond_exam(self):
        # This model differs at reset, yet matches every length-four word.
        self.job["graphs"]["prefix"] = [[1, 2, 1, 2]]*3
        self.job["rows"][0] = [[], 0]
        self.world = dict(graph=[[1, 2, 1, 2]]*3, labels=[0, 0, 1])
        self.job["graphs"]["other"] = [[1, 0, 1, 0]]*2
        score = grade(self.job, self.world)["other"]["16"]
        self.assertEqual(score["hits"], 256)
        self.assertFalse(score["exact"])
        self.assertEqual(score["floor"], 0)

    def test_rejects(self):
        for change in (dict(rows=self.job["rows"][:-1]),
                       dict(rows=[[[0], 1]]*32),
                       dict(rows=[[[True], 1]]*32),
                       dict(rows=[[[1], True]]*32),
                       dict(exam=[[1]]+self.job["exam"][1:]),
                       dict(exam=[[2]]*256),
                       dict(graphs=dict(x=[[0]*4]*33), only16=[], only32=[]),
                       dict(graphs=dict(x=[[0, 1, 0, 0]]), only16=[], only32=[]),
                       dict(only16=["late"]), dict(only16=["missing"])):
            with self.assertRaises(ValueError):
                grade(dict(self.job, **change), self.world)
        with self.assertRaises(ValueError):
            json.loads('{"x":1,"x":2}', object_pairs_hook=unique_object)

    def test_broken_execution(self):
        with patch("lab.tread_verify.Program.run", return_value=[0]):
            with self.assertRaisesRegex(ValueError, "independent walk"):
                grade(self.job, self.world)
