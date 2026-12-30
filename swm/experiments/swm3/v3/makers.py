"""Round 52: can learning a KIND be learned? A life meets many kinds of operation (one after another, H problems each, 24 paid labels a problem). What does it carry to a kind it never met?   python makers.py live NAME kinds=512 each=64 its=20000
      python makers.py new NAME lives=LIVE,POOLED fresh=8 H=8,32,128,512
live   learn one maker for all kinds of a stream (kindmaker.py); w=0: the same net without a code for the kind (pooled), equal data and work
new    fresh kinds (another salt): the ways to learn one from H past problems, loss of new operations of it after 0, 8, 24, 48 labels: from nothing, pooled as it is, pooled and tuned, the kind's code only, code then net; covariance from the same H problems
       started at the stream's covariance; the kind known"""
import math
import sys
import time

import torch

from swm2.v3gpu import contract, inventor as I, kindmaker as KM, kinds as KI, maker as MK, records as RD, span as SP
import evidence
import family as FA

AT = (0, 8, 24, 48)


def stream(salt, kinds, each, seed, donors, say=print):
    """-> problems of ``kinds`` kinds, ``each`` a kind, the number of the kind of every problem"""
    FA.DRAWN[str(salt), "kinds"] = KI.draw(int(salt), kinds)
    t0, out = time.time(), []
    for k in range(kinds):
        out.append(FA.world(each, f"{salt}.{k}", seed + k, M=24, Q=1, donors=donors))
        if k % 128 == 127:
            say("   kinds", k + 1, round(time.time() - t0), "s", flush=True)
    return type(out[0])(**{q: torch.cat([getattr(D, q) for D in out]) for q in ("x", "curves", "y", "k", "z", "asked", "asked_y")}), torch.arange(kinds, device="cuda").repeat_interleave(each)


if __name__ == "__main__" and sys.argv[1] == "live":
    contract.check()
    name, kw, t0 = sys.argv[2], dict(a.split("=", 1) for a in sys.argv[3:]), time.time()
    print("card", RD.cap(float(kw.get("gb", 7))), "GB", flush=True)
    seed, kinds, each, salt = int(kw.get("seed", 40000)), int(kw.get("kinds", 512)), int(kw.get("each", 64)), kw.get("salt", "600")
    D, of = stream(salt, kinds, each, seed + 1000, I.readouts(int(kw.get("donors", 1024)), seed + 1))
    print("stream", kinds, "kinds,", len(of), "problems", round(time.time() - t0), "s", flush=True)
    torch.manual_seed(int(kw.get("init", 0)))
    how = dict(z=int(kw.get("z", 8)), w=int(kw.get("w", 16)), wide=int(kw.get("wide", 128)), layers=int(kw.get("layers", 3)), deep=int(kw.get("deep", 128)))
    how["rest"] = int(kw.get("rest", 0))
    M, note = KM.live(KM.Kindred(kinds, **how).cuda(), D, of, FA.cut, its=int(kw.get("its", 20000)), batch=int(kw.get("batch", 96)), codes=int(kw.get("codes", 1024)), K=int(kw.get("K", 32)), lr=float(kw.get("lr", 3e-3)), log=lambda b: print("  ", b, flush=True))
    note["evidence"] = KM.evidence(M, D, of, FA.cut)
    print("evidence", round(note["evidence"], 4), round(time.time() - t0), "s", flush=True)
    n, note2 = SP.practise(SP.Span(), FA.cut(D, torch.randperm(len(of), device="cuda")[:8192]), FA.cut)                                                   # the stream's covariance
    torch.save(dict(m=M.state_dict(), kinds=kinds, how=how, note=note, span=(n.m, n.L), settings=kw), f"{RD.RUNS}/v3_makers_{name}.pt")
    print("done", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB")


def loaded(name):
    q = torch.load(f"{RD.RUNS}/v3_makers_{name}.pt", weights_only=False)
    M = KM.Kindred(q["kinds"], **q["how"]).cuda()
    if "net.rough" not in q["m"]:                                                            # learned before a code could be unsure of itself
        q["m"]["net.rough"] = q["m"]["rough"] = torch.tensor([20., 0., 0., 0.])
    M.load_state_dict(q["m"])
    return M.eval(), q


if __name__ == "__main__" and sys.argv[1] == "new":
    contract.check()
    name, kw, t0 = sys.argv[2], dict(a.split("=", 1) for a in sys.argv[3:]), time.time()
    print("card", RD.cap(float(kw.get("gb", 6))), "GB", flush=True)
    seed, salt, fresh, Hs, B = int(kw.get("seed", 47000)), kw.get("salt", "3"), int(kw.get("fresh", 8)), [int(h) for h in kw.get("H", "8,32,128,512").split(",")], int(kw.get("problems", 64))
    lives, L, secs = {n: loaded(n) for n in kw["lives"].split(",")}, {}, {}
    pool, test, how = I.readouts(1024, seed + 1), I.readouts(768, seed + 2), dict(its=int(kw.get("its", 300)))
    base = SP.Span()
    base.m, base.L = next(iter(lives.values()))[1]["span"]

    def put(arm, H, k, l, s=0.):
        for m, v in l.items():
            L.setdefault((arm, H, m), []).append(v.cpu())
        secs.setdefault((arm, H), []).append(s)
    for k in range(int(kw.get("first", 0)), int(kw.get("first", 0)) + fresh):
        f = f"{salt}.{k}"
        D, past = FA.world(B, f, seed + 100 + k, donors=test), FA.world(max(Hs), f, seed + 300 + k, M=24, Q=1, donors=pool)
        put("the kind known", 0, k, FA.known(D, FA.Table(f)))
        put("covariance of the stream", 0, k, {m: -SP.read(base, D, m).mean(1) for m in AT})
        for n, (M, q) in lives.items():
            if not M.w:
                put(f"{n} as it is", 0, k, MK.examined(M.of(None), D, AT, FA.cut))
            else:                                                                            # a kind not yet met: its code is unknown, any row of the table
                pass
        for H in Hs:
            P = FA.cut(past, torch.arange(H, device="cuda"))
            if H >= 32:
                c, note = SP.practise(base, P, FA.cut)
                put("covariance, learned on", H, k, {m: -SP.read(c, D, m).mean(1) for m in AT}, note["seconds"])
            for n, (M, q) in lives.items():
                for way in (tuple(kw.get("ways", "code,doubt,tuned").split(",")) if M.w else ("net",)):
                    if way == "tuned" and H < 128:
                        continue
                    N, note = KM.learned(M, P, FA.cut, how=way, **how)
                    put(f"{n}, {way}", H, k, MK.examined(N, D, AT, FA.cut), note["seconds"])
                if M.w:
                    G, w, note = KM.guessed(M, P, FA.cut)                                    # each with its own doubt
                    put(f"{n}, eight guesses", H, k, MK.together(G, D, AT, FA.cut, before=w), note["seconds"])
                    print("     weights of the guesses", H, note["weights"], "rough", note["rough"], round(time.time() - t0), "s", flush=True)
            if kw.get("scratch", "1") == "1" and H >= 128:
                torch.manual_seed(k)
                t1 = time.time()
                N, note = MK.practise(MK.Maker(wide=96).cuda(), P, FA.cut, its=int(kw.get("own", 1500)))
                put("from nothing", H, k, MK.examined(N, D, AT, FA.cut), time.time() - t1)
        print(f, round(time.time() - t0), "s", {f"{a}, {H}" if H else a: [round(float(L[a, H, m][-1].mean()), 3) for m in AT if (a, H, m) in L] for a, H in dict.fromkeys((q[0], q[1]) for q in L)}, flush=True)
    print("mean over the kinds, after", AT, "labels")
    for a, H in dict.fromkeys((q[0], q[1]) for q in L):
        print("  ", f"{a}, {H} past problems" if H else a, {m: round(float(torch.cat(L[a, H, m]).mean()), 4) for m in AT if (a, H, m) in L}, round(sum(secs[a, H]) / len(secs[a, H]), 1), "s", flush=True)
    RD.save(f"v3_makers_{name}", dict(what="learning a new kind after a life of many kinds, practice", settings=kw, seed=seed, by_kind={" / ".join(map(str, q)): [round(float(v.mean()), 4) for v in l] for q, l in L.items()}, seconds={" / ".join(map(str, q)): v for q, v in secs.items()},
                                      complete=True))
    print("done", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB")
