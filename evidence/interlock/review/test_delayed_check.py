"""Deliberately corrupt in-memory rows, no archive writes."""
from copy import deepcopy
import unittest
import numpy as np
if __package__:
    from . import delayed_check as d
else:
    import delayed_check as d


class Delayed(unittest.TestCase):
    def test_negative(self):
        row = d.read("late")[0]
        other = next(x for x in d.read("postlate") if d.key(x) == d.key(row))
        rank = np.array(d.read("training")[0]["rank"])
        prior = np.array(d.read("priors")[0]["mass"])
        for path, val, why in [
            ((0,"first"), 5, "delayed onset"),
            ((0,"original",23,1), 0, "reply or input"),
            ((0,"mutation",0,1), 1, "reply or input"),
            ((0,"checkpoint"), "stale", "checkpoint"),
            ((0,"support","neutral"), 0, "support"),
            ((0,"work","late"), 0, "first ranking"),
            ((0,"recipient","witness"), [], "binding ambiguity"),
            ((1,"trace","late",12,0), -1, "second ranking"),
            ((1,"outputs","late",2), -1, "common readout"),
        ]:
            args = deepcopy([row,other])
            obj = args
            for k in path[:-1]:
                obj = obj[k]
            obj[path[-1]] = val
            with self.subTest(path=path), self.assertRaisesRegex(ValueError,why):
                d.verify(*args,rank,prior)


if __name__ == "__main__":
    unittest.main()
