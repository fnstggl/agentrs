"""Round 35, read by its rule: shared, untied and flat cores on the same problems (record of shelf.py). python cores.py NAME SHELF shared=v3_read_c3s untied=v3_read_c3u flat=v3_read_c3f
Positive = the shared core is better. 16 blocks of 32 problems. No network is run here."""
import sys

import torch

from swm2.v3gpu import contract, records as RD
import evidence

contract.check()
name, shelf, kw = sys.argv[1], RD.facts(f"v3_shelf_{sys.argv[2]}"), dict(a.split("=", 1) for a in sys.argv[3:])
S, res, ok = kw["shared"], {}, shelf["problems"] == 512 and all(len(v) == 512 for q in ("known", "new") for v in shelf["results"][q]["by_problem"].values())      # the record is written once, after the last problem
for part in ("known", "new"):
    P = {k: torch.tensor(v) for k, v in shelf["results"][part]["by_problem"].items()}
    get = lambda r, word, n: P[f"{r}, {word} {n}"]
    say = lambda k, a, b: (res.__setitem__(k, evidence.pair(a, b, 16)), print(k.ljust(60), res[k], flush=True))      # b better than a: positive
    for n in (8, 32, 128):
        print(part, n, {w: round(float(get(r, "at once", n).mean()), 4) for w, r in kw.items()}, "library", round(float(P[f"library {n}"].mean()), 4), flush=True)
        for w in ("untied", "flat"):
            say(f"{part} {n}: shared over {w}", get(kw[w], "at once", n), get(S, "at once", n))
            say(f"{part} {n}: shared with library over {w} with library", P[f"{kw[w]} and library, fitted {n}"], P[f"{S} and library, fitted {n}"])
        for x in (1, 3, 4, 8):
            if f"{S}, at once, {x} passes {n}" in P:
                say(f"{part} {n}: {x} passes over 2", get(S, "at once", n), get(S, f"at once, {x} passes", n))
low = lambda k: res[k][1]
a = all(low(f"new {n}: shared over {w}") > 0 for n in (32, 128) for w in ("untied", "flat"))
b = all(low(f"new {n}: shared over {w}") > -.01 for n in (32, 128) for w in ("untied", "flat")) and all(low(f"new {n}: 3 passes over 2") > 0 for n in (32, 128))
close = min(abs(res[f"new {n}: shared over {w}"][0]) for n in (32, 128) for w in ("untied", "flat")) < .02
print("VERDICT", dict(quality=a, thinks_longer=b, repeat_with_a_second_seed=close), flush=True)
RD.save(f"v3_cores_{name}", dict(shelf=sys.argv[2], cores=kw, pairs=res, verdict=dict(quality=a, thinks_longer=b, repeat_with_a_second_seed=close), complete=ok))
