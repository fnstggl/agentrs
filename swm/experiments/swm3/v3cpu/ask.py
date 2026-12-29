"""Is a chosen row worth more than a row by chance, if what it teaches is used in all later origins? (results/swm3/v3cpu/DESIGN_ASK.md)
  ask.py run SALT OUT.jsonl FROM TO     ask.py read OUT.jsonl ..."""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src")]
from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import ask as AS                                                             # noqa: E402
from swm2.v3cpu import lives as LI                                                           # noqa: E402
from swm2.v3cpu import pins                                                                  # noqa: E402
from swm2.v3cpu import practice as PR                                                        # noqa: E402
from swm2.v3cpu import revise as RV                                                          # noqa: E402
from swm2.v3cpu import space as SP                                                           # noqa: E402

OPS, AT = ("length", "angle", "wave", "nearer"), (1, 2, 4)
OTHER = {"length": "wave", "wave": "length", "angle": "nearer", "nearer": "angle"}


def run(salt, out, a, b):
    space = SP.load("space.waves12")
    with open(out, "a") as h:
        for i in range(int(a), int(b)):
            for op in OPS:
                t, key = time.process_time(), ("ask", salt, op, i)
                words, bought = AS.history(space, key, op, OTHER[op], E.HELD_FAM, at=AT)
                m = PR.load(f"rel.learned.{1 + i % 4}", True)
                loss = AS.worth(m, {**{f"{a} {n}": w for (a, n), w in words.items()}, "true": LI.UNKNOWN[op], "none": lambda a, b: 0 * a}, key, op, E.HELD_FAM)
                same = {a: round(float(np.mean([len(set(x) & set(y)) for x, y in zip(bought[a], bought["chance"])])), 1) for a in bought}
                h.write(json.dumps(dict(operation=op, history=i, loss=loss, rows_shared_with_chance=same, seconds=round(time.process_time() - t))) + "\n")
                h.flush()


def read(*files):
    R = [json.loads(l) for f in files for l in open(f)]
    H = sorted({r["history"] for r in R})
    L = lambda n: np.array([[next(r["loss"][n] for r in R if r["operation"] == o and r["history"] == i) for o in OPS] for i in H])                # [histories, operations]
    mean = lambda a: np.mean([L(f"{a} {n}") for n in AT], 0)
    o = {"histories of an operation": len(H), "loss at 32 rows in fresh origins, rows by chance": {n: {**{q: round(float(v), 4) for q, v in zip(OPS, L(n).mean(0))}, "mean": round(float(L(n).mean()), 4)} for n in R[0]["loss"]}}
    each = lambda a, b, n=None: RV.interval(((mean(b) - mean(a)) if n is None else L(f"{b} {n}") - L(f"{a} {n}")).ravel())
    o["over chance, mean of 1, 2 and 4 origins; histories as units"] = {a: each(a, "chance") for a in AS.ARMS[1:]}
    o["over chance by origins"] = {a: {n: each(a, "chance", n) for n in AT} for a in AS.ARMS[1:]}
    o["over chance by operation"] = {a: {q: RV.interval((mean("chance") - mean(a))[:, j]) for j, q in enumerate(OPS)} for a in AS.ARMS[1:]}
    o["word over"] = {a: each("word", a) for a in ("spread", "word, wrong", "answer")}
    left = float((mean("chance") - L("true")).mean())
    g = o["over chance, mean of 1, 2 and 4 origins; histories as units"]["word"]
    o["what the true operation would still save over chance"], o["share of it saved by word"] = round(left, 4), round(g[0] / left, 3)
    o["room by the rule of DESIGN_ASK.md"] = bool(g[0] >= .1 * left and g[1] > 0 and o["word over"]["spread"][0] > 0 and o["word over"]["word, wrong"][0] > 0)
    o["seconds a history"] = round(float(np.mean([r["seconds"] for r in R])))
    return o


if __name__ == "__main__":
    receipt = pins.preflight()
    torch.set_num_threads(1)
    run(*sys.argv[2:]) if sys.argv[1] == "run" else print(json.dumps({"read_with": receipt, **read(*sys.argv[2:])}, indent=1))
