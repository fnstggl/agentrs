"""Command for the exchange of bodies (swm2/v3cpu/swap.py, R000041/F88 to R000044/F91).

  swap.py make KEY PUBLIC PRIVATE            CPU worker only: finds the bodies on fresh histories and seals the names
  swap.py parity PUBLIC                      reads every table at the given places and compares
  swap.py judge PUBLIC PRIVATE ANSWERS.npz   report"""
import hashlib
import json
import os
import sys

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src")]

from swm2.v3cpu import pins, swap as SW                                                      # noqa: E402
from swm2.v3cpu.challenge import digest                                                     # noqa: E402

SALT, RECIPIENTS = 3751, 4


def read(f):
    z = np.load(f)
    return {k: z[k] for k in z.files}


def make(key, public, private):
    import torch
    torch.set_num_threads(1)
    from swm2.investigation import episodes as E
    from swm2.v3cpu import bodies as BO, invent as IN, lives as LI, practice as PR, propose as PO, space as SP
    space, learned, blind, H = SP.load("space.waves12"), PO.load("ask.space.waves12"), PO.load("askfree.space.waves12"), []
    ops, found = list(LI.UNKNOWN), {}
    for s in (1, 2, 3, 4):
        m = PR.load(f"rel.learned.{s}")
        for op in ops:
            _, _, L = BO.lived(m, ("swap", SALT, s, "donors"), 4, 8, op, E.HELD_FAM)
            made = BO.bodies_of(space, [IN.Origin(l) for l in L], learned, blind, seed=s, arms=("learned", "blind", "random", "random, again"))
            found[op, s] = {a: v[0] for a, v in made.items()}
            print("---", op, s, flush=True, file=sys.stderr)
    for (op, s), b in found.items():
        H.append((op, s, b | {"true": LI.UNKNOWN[op], "other": found[ops[(ops.index(op) + 1 + s % 3) % 4], s]["learned"]}))
    pub, prv = SW.pack(H, open(key, "rb").read(), RECIPIENTS, E.HELD_FAM, E.C, E._score)
    np.savez_compressed(public, **pub)
    np.savez_compressed(private, **prv)
    return {"public_digest": digest(pub), "private_digest": digest(prv), "key_sha256": hashlib.sha256(open(key, "rb").read()).hexdigest(), "histories": len(H), "recipients a history": RECIPIENTS}


def parity(public):
    p = read(public)
    w = max(float(np.abs(SW.read(p["table"][h, a], *p["parity_in"][h, a].T) - p["parity_out"][h, a]).max()) for h in range(len(p["table"])) for a in range(p["table"].shape[1]))
    return {"public_digest": digest(p), "largest difference": w, "first row of the first recipient": SW.inputs(p["seed"][0, 0], p["d"][0, 0])[0].round(5).tolist()}


if __name__ == "__main__":
    receipt = pins.preflight()
    what, a = sys.argv[1], sys.argv[2:]
    o = make(*a) if what == "make" else parity(*a) if what == "parity" else {"public_digest": digest(read(a[0])), "answers_sha256": hashlib.sha256(open(a[2], "rb").read()).hexdigest(), "result": SW.judge(read(a[0]), read(a[1]), read(a[2]))}
    print(json.dumps({"read_with": receipt, **o}, indent=1))
