"""choice.py ROWS.jsonl: independent judgement of public rows on the choice of computations (R000035/F82), after the check of the owner's contract. The format is described in swm2/v3cpu/choice.py."""
import hashlib
import json
import os
import sys

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src")]

from swm2.v3cpu import choice as CH                                                          # noqa: E402
from swm2.v3cpu import pins                                                                  # noqa: E402

if __name__ == "__main__":
    receipt, body = pins.preflight(suite=True), open(sys.argv[1], "rb").read()
    print(json.dumps({"read_with": receipt, "rows_sha256": hashlib.sha256(body).hexdigest(), "result": CH.judge([json.loads(l) for l in body.splitlines() if l.strip()])}, indent=1))
