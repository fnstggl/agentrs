"""Do two banks share a problem? (R000023/F67; no score is read or made.) Every pool that this program ever used is expected by name; one that is not on the disk is UNKNOWN and forbids the sentence
"no problem is shared". A problem is all of its learning and judging rows with their classes, in order, and its two counts, whatever its number in the pool. Apart from that: how many tables and
kinds of functions two pools have in common, because their problems are drawn from the same sources and claims are about these.
Bound to the frozen plans: the digest of every bank must be the one in the manifest of its look.          python bank_audit.py KIND     writes results/swm3/fleet/public/bank_audit_KIND.json"""
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "..", "results", "swm3", "fleet")
EXPECTED = ("practice", "near", "develop", "unseen", "bank_confirm", "bank_second", "bank_third", "bank_fourth", "bank_lineage", "bank_weak", "bank_trial")
FIELDS = ("X", "y", "Xq", "yq", "n", "k")


def problems(d):
    """[digest of every problem], in the order of the pool; independent of the order and of any label the pool carries."""
    d = {k: np.ascontiguousarray(d[k]) for k in FIELDS}
    return [hashlib.sha256(b"".join(d[k][i].tobytes() for k in FIELDS)).hexdigest() for i in range(len(d["n"]))]


def audit(kind, load, expected=EXPECTED):
    """``load(name)`` -> (arrays, names of the origins) or None if the pool is not there."""
    mine = load(kind)
    if mine is None:
        raise SystemExit(f"{kind} is not there")
    p, names = problems(mine[0]), set(mine[1])
    out = {"bank": kind, "problems": len(p), "different problems": len(set(p)), "with": {}}
    for k in expected:
        if k == kind:
            continue
        o = load(k)
        out["with"][k] = "UNKNOWN: not on the disk" if o is None else {"problems": len(o[0]["n"]), "shared problems": len(set(p) & set(problems(o[0]))), "shared tables and kinds": len(names & set(o[1])), "its tables and kinds": len(set(o[1]))}
    lost = [k for k, v in out["with"].items() if isinstance(v, str)]
    n = sum(v["shared problems"] for v in out["with"].values() if not isinstance(v, str))
    out["says"] = f"{n} shared problems" if n else f"UNKNOWN: {', '.join(lost)} missing" if lost else "no problem is shared with any other pool" if len(set(p)) == len(p) else "a problem twice in the bank itself"
    return out


if __name__ == "__main__":
    import torch
    from swm2.fleet import banks as BK, pool as PO

    def load(k):
        f = os.path.join(PO.DIR, k + ".pt")
        if not os.path.exists(f):
            return None
        d = torch.load(f, map_location="cpu", weights_only=True)
        full[k] = BK.full(d)
        return {x: d[x].numpy() for x in FIELDS}, d["names"]
    full, kind = {}, sys.argv[1]
    out = audit(kind, load)
    out["digest of every pool"] = full
    frozen = {m["bank"]["kind"]: m["bank"]["digest"] for n in ("r1", "r2", "r3", "r4") if os.path.exists(f := f"{OUT}/manifests/confirm_{n}.json") and (m := json.load(open(f))).get("bank")}
    out["as frozen in the manifests"] = {k: full.get(k) == v for k, v in frozen.items()}
    out["pools expected but not listed"] = sorted(set(PO.KIND) - set(EXPECTED))
    t = os.path.join(PO.DIR, f"{kind}.taken.json")
    out["receipt of the look"] = json.load(open(t)) if os.path.exists(t) else None
    json.dump(out, open(f"{OUT}/public/bank_audit_{kind}.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
