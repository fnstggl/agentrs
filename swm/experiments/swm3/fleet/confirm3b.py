"""The third look, once more, on problems that nobody has touched (PREREG_CONFIRM3.md, amendment 6). The look r3 died of too little memory in its third condition (00:00 UTC on 2026-12-28, my
mistake: it was given 5.5 GB). It had printed no number and stored none, but by the registered rule an interrupted look has used its bank up. So ``bank_third`` stays spent, and the same researchers,
rules, factors, claims and code are judged on ``bank_fourth``, drawn like ``bank_third`` from the same held-out tables and kinds with a stream of its own.
confirm3.py is not changed by a letter; only the name of the bank is another. What this file adds, before the new bank is touched:
 - the plan must equal the frozen plan r3 in everything but name, bank and the note about it;
 - a dress rehearsal in the same process and with the same memory: the first batch of every researcher and fixed rule under every condition, on the development bank. If it fails, nothing is used up.
python confirm3b.py build            the bank, and that it shares no problem with any other
python confirm3b.py freeze r4        python confirm3b.py run r4        python confirm3b.py replay r4        python confirm3b.py report r4"""
import contextlib
import hashlib
import json
import os
import sys

import confirm as V
import confirm3 as W
from confirm import digest, need, sealed

BANK, OLD, ME = "bank_fourth", "r3", os.path.abspath(__file__)
WHY = "r3 stopped with an out-of-memory error in its third condition; no number was printed or stored; bank_third is spent by the registered rule"


@contextlib.contextmanager
def instead(bank):
    """confirm3.py with another bank."""
    usual, W.BANK = W.BANK, bank
    try:
        yield
    finally:
        W.BANK = usual


def known_to_the_code():
    from swm2.fleet import banks as BK, pool as PO
    BK.UNITS[BANK], PO.KIND[BANK] = BK.UNITS["bank_third"], dict(PO.KIND["bank_third"])


def plan(name):
    return json.load(open(os.path.join(V.MANIFESTS, f"confirm_{name}.json")))


def unchanged(new, old):
    """Name, bank and the note are all that may differ."""
    drop = lambda m: {k: v for k, v in m.items() if k not in ("name", "bank", "again")}
    need(sealed(drop(new)) == sealed(drop(old)), "not the plan of r3: " + str([k for k in {**drop(new), **drop(old)} if new.get(k) != old.get(k)]))
    need(new["bank"]["kind"] == BANK and new["bank"]["digest"] != old["bank"]["digest"] and new["bank"]["origins"] != old["bank"]["origins"], "not a bank of its own")
    need({k: new["bank"][k] for k in ("units", "each", "grid")} == {k: old["bank"][k] for k in ("units", "each", "grid")}, "a bank of another shape")
    need(new.get("again") == {"instead of": OLD, "manifest of it": sealed(old), "why": WHY, "code": digest(ME)}, "the note about the lost look is missing, or this file changed")


def problems(kind):
    """Digest of every problem of a pool."""
    import torch
    from swm2.fleet import pool as PO
    d = {k: v.numpy() for k, v in torch.load(os.path.join(PO.DIR, kind + ".pt"), map_location="cpu", weights_only=True).items() if k in ("X", "y", "Xq", "yq", "n", "k")}
    return {hashlib.sha256(b"".join(d[k][i].tobytes() for k in ("X", "y", "Xq", "yq", "n", "k"))).hexdigest() for i in range(len(d["n"]))}


def build():
    from swm2.fleet import banks as BK, pool as PO
    p = os.path.join(PO.DIR, BANK + ".pt")
    need(not os.path.exists(p), "the bank exists and is not made again")
    d, mine = BK.build(BANK), problems(BANK)
    shared = {k: len(mine & problems(k)) for k in PO.KIND if k != BANK and os.path.exists(os.path.join(PO.DIR, k + ".pt"))}
    print(BANK, len(d["n"]), "problems, different", len(mine), "digest", BK.full(d), "shared with", shared)
    need(len(mine) == len(d["n"]) and not any(shared.values()), "a problem twice, or shared with another pool")


def rehearse(m):
    """The first batch of everything on the development bank, in this process: is there room?"""
    from swm2.fleet import banks as BK
    with instead("bank_trial"):
        look = W.Look(dict(m, bank=W.plain(BK.Bank("bank_trial").about)), checked=True)
        for k in W.CONDITIONS:
            for a in look.arms:
                look(k, a, 0)
    import torch
    print("dress rehearsal on the development bank passed; most memory", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
    del look
    torch.cuda.empty_cache()


def main(what, name=None):
    known_to_the_code()
    if what == "build":
        return build()
    with instead(BANK):
        if what == "freeze":
            old = plan(OLD)
            W.freeze(name, old["family"], *(old["who"][k]["tag"] for k in W.WHO))
            m = dict(plan(name), again={"instead of": OLD, "manifest of it": sealed(old), "why": WHY, "code": digest(ME)})
            unchanged(m, old)
            json.dump(m, open(os.path.join(V.MANIFESTS, f"confirm_{name}.json"), "w"), indent=1)
            return print("same plan as", OLD, "but for name and bank")
        m = plan(name)
        unchanged(m, plan(OLD))
        if what == "run":
            need(BANK not in V.looks(), f"{BANK} is spent")
            W.preflight(m)
            rehearse(m)
            W.run(name)
        elif what == "replay":
            W.replay(name)
        elif what == "report":
            f = lambda end: json.load(open(f"{V.RUNS}/confirm_{name}{end}.json"))
            r = json.loads(json.dumps(W.report(f(""), m, f("_replay")), default=lambda x: x.item()))
            print(json.dumps(r, indent=1))
            json.dump(r, open(f"{V.RUNS}/verdict_confirm_{name}.json", "w"), indent=1)
        else:
            raise SystemExit(__doc__)


if __name__ == "__main__":
    main(*sys.argv[1:])
