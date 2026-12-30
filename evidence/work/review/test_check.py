"""Mutations of the retired fixture in memory only."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch
if __package__:
    from .check import main
else:
    from check import main


class Check(unittest.TestCase):
    def test_planted(self):
        source = Path("work/regression.json").read_text()
        for keys, corrupt, reason in [
            (("replay", "paid", 0, 1, 0), 1, "action and reply"),
            (("replay", "prefixes", 1, "state"), "", "inference or forecast"),
            (("replay", "prefixes", 0, "forecast", 2), 0, "inference or forecast"),
            (("replay", "search", 1, "rows"), 500, "inference or forecast"),
            (("replay", "refit", 1, 0), 3, "refit"),
            (("witness", "floor"), 0, "loss decomposition"),
            (("witness", "greedy", 0, 0, 0), 1, "paid responses"),
            (("witness", "histories", 1), [2], "minimum total length"),
            (("witness", "future"), [7, 7, 0], "no disagreement"),
        ]:
            data = json.loads(source)
            slot = data
            for key in keys[:-1]:
                slot = slot[key]
            slot[keys[-1]] = corrupt
            with self.subTest(keys=keys), patch.object(Path, "read_text", return_value=json.dumps(data)):
                with self.assertRaisesRegex(ValueError, reason):
                    main()


if __name__ == "__main__":
    unittest.main()
