"""Run from evidence/ with python work/test_c14_replay.py."""
import json
import unittest
from copy import deepcopy
from pathlib import Path

if __package__:
    from .c14_replay import panel, training
else:
    from c14_replay import panel, training


class Defects(unittest.TestCase):
    def test_rejects_defects(self):
        data = [json.loads(Path(f"again_{seed}.json").read_bytes()) for seed in range(101, 109)]
        for keys, value, reason in [
            (("base",), 840101001, "recipient"),
            (("goal", "both"), False, "goal match"),
            (("cut", "substitute"), 0, "cut membership"),
            (("cut", "sham", "restored", 1), 50, "cut restoration"),
            (("copies", "exact", "quality"), 1.0, "score"),
            (("copies", "fixed", "fee"), 0, "fee"),
            (("copies", "restart", "digest"), "stale", "digest"),
            (("copies", "buyer", "novel"), 42, "novel"),
            (("copies", "priority", "seq"), "8", "divergence"),
        ]:
            with self.subTest(reason=reason):
                changed = deepcopy(data[0])
                x = changed["rows"][0]
                for key in keys[:-1]:
                    x = x[key]
                x[keys[-1]] = value
                with self.assertRaisesRegex(ValueError, reason):
                    panel([changed, *data[1:]], 840000000)
        data[0]["trees"][0]["low"] = 0.5
        with self.assertRaisesRegex(ValueError, "practice returns"):
            training(data[0])


if __name__ == "__main__":
    unittest.main()
