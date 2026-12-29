"""Round 24 by its written rule. python carry.py SHELF RIVALS START AMOUNT VARIETY  (names of the readers in the shelf's record) -> v3_carry_SHELF
Readers "at once" (all rows in one stage). (a) variety: VARIETY over AMOUNT on new mechanisms at 32 AND 128 rows, lower bounds above zero; (b) amount: AMOUNT over START on new ones at both, VARIETY not over AMOUNT; (c) neither.
Absolute: a reader, or its mixture with the library whose weight was fitted on practice, against the blend of ordinary learners that was put together on practice (rivals.py), the same problems and questions. 16 blocks of 32."""
import sys

import torch

from swm2.v3gpu import contract, records as RD
from evidence import pair

ROWS = (8, 32, 128)

if __name__ == "__main__":
    contract.check()
    shelf, rivals, start, amount, variety = sys.argv[1:6]
    S, V, out = RD.facts(f"v3_shelf_{shelf}"), RD.facts(f"v3_rivals_{rivals}"), {}
    assert S["complete"] and V["complete"] and S["seed"] == V["seed"] and S["problems"] == V["problems"]
    for part in ("known", "new"):
        s, v = S["results"][part], V["results"][part]
        assert s["families"] == v["families"], "not the same problems"
        a = lambda k: torch.tensor(s["by_problem"][k])
        for n in ROWS:
            r = {w: a(f"{x}, at once {n}") for w, x in (("start", start), ("amount", amount), ("variety", variety))}
            mix = {w: a(f"{x} and library, fitted {n}") for w, x in (("start", start), ("amount", amount), ("variety", variety))}
            b, l = torch.tensor(v["by_problem"][f"blend {n}"]), a(f"library {n}")
            assert (torch.tensor(v["by_problem"][f"library {n}"]) - l).abs().mean() < 0.01, "the library differs between the two records"
            o = out[f"{part} {n}"] = dict(loss={"library": round(float(l.mean()), 4), "ordinary blend": round(float(b.mean()), 4), **{w: round(float(x.mean()), 4) for w, x in r.items()}, **{f"{w} and library": round(float(x.mean()), 4) for w, x in mix.items()}},
                                          variety_over_amount=pair(r["amount"], r["variety"], 16), amount_over_start=pair(r["start"], r["amount"], 16), variety_over_start=pair(r["start"], r["variety"], 16),
                                          over_blend={**{w: pair(b, x, 16) for w, x in r.items()}, **{f"{w} and library": pair(b, x, 16) for w, x in mix.items()}})
            o["variety_over_amount, by family"] = {f: round(float((r["amount"] - r["variety"])[[i for i, x in enumerate(s["families"]) if x == f]].mean()), 4) for f in sorted(set(s["families"]))}
            for k in ("amount", "variety"):                                                  # is a reader's forecast of its own rows worth anything? own evidence over one weight of the same state
                x = {"amount": amount, "variety": variety}[k]
                if n > 8:
                    o[f"own evidence, {k}"] = pair(a(f"{x} and library, one weight {n}"), a(f"{x} and library, by evidence {n}"), 16)
            for k, x in o.items():
                print(part, n, k, x)
    up = lambda k: all(out[f"new {n}"][k][1] > 0 for n in (32, 128))
    verdict = dict(decision="a: variety" if up("variety_over_amount") else "b: amount" if up("amount_over_start") else "c: neither",
                   absolute={p: {k: v[1] > 0 for k, v in o["over_blend"].items()} for p, o in out.items()})
    print(verdict)
    RD.save(f"v3_carry_{shelf}", dict(shelf=shelf, rivals=rivals, start=start, amount=amount, variety=variety, results=out, verdict=verdict, complete=True))
