"""Command for challenge C3 (swm2/v3cpu/scarce.py).

  scarce.py seal LAWS KEY PUBLIC PRIVATE     CPU worker only
  scarce.py rows PUBLIC OUT                  X [64, 2, 2048, 8, 4], y, k, Xq [64, 256, 8, 4]
  scarce.py judge PUBLIC PRIVATE ANSWERS     report"""
import hashlib
import json
import sys

import numpy as np

import transfer as TC                                                                        # the command beside this one: read, paths
from swm2.v3cpu import pins, scarce as SC
from swm2.v3cpu.challenge import digest

if __name__ == "__main__":
    receipt = pins.preflight()
    what, a = sys.argv[1], sys.argv[2:]
    if what == "seal":
        o = TC.seal(*a, make=SC.make)
    elif what == "rows":
        p = TC.read(a[0])
        X, Xq = SC.rows(p)
        np.savez(a[1], X=X, y=p["y"], k=p["k"], Xq=Xq)
        o = {"public_digest": digest(p), "rows_digest": digest(dict(X=X, Xq=Xq))}
    else:
        o = {"public_digest": digest(TC.read(a[0])), "answers_sha256": hashlib.sha256(open(a[2], "rb").read()).hexdigest(), "result": SC.judge(*(TC.read(f) for f in a[:3]))}
    print(json.dumps({"read_with": receipt, **o}, indent=1))
