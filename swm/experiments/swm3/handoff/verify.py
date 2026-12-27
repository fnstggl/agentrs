"""Does a fresh checkout plus the unpacked archive reproduce the research state? Every check prints its numbers; the last line says how many failed.

    PYTHONPATH=src OMP_NUM_THREADS=1 python experiments/swm3/handoff/verify.py UNPACKED_DIR [--quick]

Exact equality is expected on a CPU with the same library versions; elsewhere numbers are compared with the tolerance printed."""
import glob
import hashlib
import json
import os
import sys

import numpy as np
import torch

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
from swm2.investigation import decide as D, evidence, invent as V, investigator as I, meta as M, nested as N, sources as S, supervision, upstream as U  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "investigation"))
bad = []


def check(name, ok, *what):
    print("ok  " if ok else "FAIL", name, *what, flush=True)
    if not ok:
        bad.append(name)


def close(name, new, old, tol=2e-3):
    d = float(np.max(np.abs(np.asarray(new, float) - np.asarray(old, float))))
    check(name, d <= tol, f"largest difference {d:.2g} over {np.size(old)} numbers", "(identical)" if d == 0 else "", f"mean {np.mean(new):.4f} recorded {np.mean(old):.4f}")


def main(top, quick):
    man = json.load(open(os.path.join(top, "MANIFEST.json")))
    place = {"repo/": os.path.abspath(os.path.join(M.RUNS, "..", "..", "..", "..", "..")) + "/", "data/agentrs_v2/": S.CACHE + "/", "upstream/": U.ROOT + "/"}
    wrong = {k: 0 for k in place}
    count = dict(wrong)
    for f in man["files"]:
        for k, d in place.items():
            if f["path"].startswith(k):
                p = os.path.join(d, f["path"][len(k):])
                count[k] += 1
                wrong[k] += not os.path.exists(p) or hashlib.sha256(open(p, "rb").read()).hexdigest() != f["sha256"]
    for k in place:
        check(f"files of {k} in place with the right content", count[k] > 0 and wrong[k] == 0, count[k], "files,", wrong[k], "wrong, at", place[k])
    for slug in U.PINS:
        try:
            check("upstream " + slug, bool(U.where(slug)))
        except RuntimeError as e:
            check("upstream " + slug, False, e)
    n = 0
    for p in sorted(glob.glob(os.path.join(M.ART, "*.pt"))):
        d = torch.load(p, map_location="cpu", weights_only=True)
        n += "state" in d and "cfg" in d
    check("all checkpoints load", n == len(glob.glob(os.path.join(M.ART, "*.pt"))) and n > 0, n)
    rec = lambda k: json.load(open(os.path.join(M.RUNS, k + ".json")))
    check("jobs are defined and records readable", len(__import__("jobs").J) > 200 and all(json.load(open(p)) is not None for p in glob.glob(os.path.join(M.RUNS, "*.json"))), len(glob.glob(os.path.join(M.RUNS, "*.json"))), "records")
    st = evidence.status()
    check("claims are decided from the records", all(v["execution"] == "NOT_TESTED" for v in st.values()), {k: v["execution"] for k, v in list(st.items())[:2]}, len(st), "claims, none may be tested yet")
    who, _ = N.Researcher(**torch.load(f"{M.ART}/researcher2_seen_0.pt", weights_only=True)["cfg"]), None
    who.load_state_dict(torch.load(f"{M.ART}/researcher2_seen_0.pt", weights_only=True)["state"])
    old = rec("researcher2_seen_0")
    ev = N.IndependentEvaluator(400, count=16, keep=0.25)
    check("evaluator digest", ev.digest == old["evaluator"], ev.digest, old["evaluator"])
    new = ev.measure(who, 0)
    close("researcher v2 seed 0, unseen targets", new["unseen"], old["curve"]["960"]["unseen"])
    d = torch.load(f"{M.ART}/inventor_full_0.pt", weights_only=True)
    net = V.Inventor(**d["cfg"])
    net.load_state_dict(d["state"])
    close("inventor seed 0, new pairs", V.judge(net, "newpairs", "full", salt=9)["log_ratio"][-1], rec("inventor_full_0")["trained"]["newpairs"]["log_ratio"][-1])
    if not quick:
        import twins as TW
        d = torch.load(f"{M.ART}/twins_full_0.pt", weights_only=True)
        pol = D.Policy(**d["cfg"])
        pol.load_state_dict(d["state"])
        close("twins seed 0, learned plan", [TW.report(pol, True, 0)["learned"]["loss"]], [rec("twins_full_0")["trained"]["learned"]["loss"]])
        d = torch.load(f"{M.ART}/sequences_full_0.pt", weights_only=True)
        net = V.Inventor(**{**d["cfg"], "ops": tuple(d["cfg"]["ops"])})
        net.load_state_dict(d["state"])
        q = V.judge(net, "longer", "full", salt=9, world=V.Long)
        close("sequence inventor seed 0, 96 steps", q["long_end"], rec("sequences_full_0")["trained"]["longer"]["long_end"])
        from swm2.investigation import exam as X
        ex = X.Exam("tables", 128, salt=0)
        net = M.load("main.gated.0")
        check("main investigator loads and predicts", np.isfinite(M.grades(ex, 128, M.adapt(net[0] if isinstance(net, tuple) else net, ex.public(128), (0,)))[0][0]).all())
    c = supervision.check(fetch=False) if os.environ.get("NO_FETCH") else supervision.check()
    check("supervisor reviews reachable, none unread", not c["unseen"] and not c["unanswered"], c["unseen"], c["unanswered"])
    print(len(bad), "checks failed", bad)
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], "--quick" in sys.argv))
