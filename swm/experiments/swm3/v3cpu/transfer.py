"""Command for the transfer test (swm2/v3cpu/transfer.py, R000038/F85).

  transfer.py seal LAWS KEY PUBLIC PRIVATE     CPU worker only: LAWS is a private file with ``mechanism(r, i)``
  transfer.py rows PUBLIC OUT                  the rows of all problems from seeds and answers: OUT.npz with source_X [S, 2048, 8, 4], source_Xq, X [R, 32, 8, 4], Xq
  transfer.py judge PUBLIC PRIVATE ANSWERS     report"""
import hashlib
import importlib.util
import json
import os
import sys

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src")]

from swm2.v3cpu import pins, transfer as TR                                                  # noqa: E402
from swm2.v3cpu.challenge import digest                                                     # noqa: E402


def read(f):
    z = np.load(f)
    return {k: str(z[k]) if z[k].ndim == 0 else z[k] for k in z.files}


def seal(laws, key, public, private):
    s = importlib.util.spec_from_file_location("laws", laws)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    pub, priv = TR.make(m.mechanism, open(key, "rb").read())
    np.savez_compressed(public, **pub)
    np.savez_compressed(private, **priv)
    sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
    return {"public_digest": digest(pub), "laws_sha256": sha(laws), "key_sha256": sha(key), "private_digest": digest(priv), "sources": len(pub["source_k"]), "recipients": len(pub["k"])}


def rows(public, out):
    p = read(public)
    a, b = (np.stack([TR.inputs(s, n) for s in p[w]]) for w, n in (("source_seed", TR.ROWS), ("seed", TR.AFTER)))
    o = dict(source_X=a[:, :TR.ROWS], source_Xq=a[:, TR.ROWS:], X=b[:, :TR.AFTER], Xq=b[:, TR.AFTER:])
    np.savez(out, **o)
    return {"public_digest": digest(p), "rows_digest": digest(o)}


if __name__ == "__main__":
    receipt = pins.preflight()
    what, a = sys.argv[1], sys.argv[2:]
    o = seal(*a) if what == "seal" else rows(*a) if what == "rows" else {"public_digest": digest(read(a[0])), "answers_sha256": hashlib.sha256(open(a[2], "rb").read()).hexdigest(), "result": TR.judge(read(a[0]), read(a[1]), read(a[2]))}
    print(json.dumps({"read_with": receipt, **o}, indent=1))
