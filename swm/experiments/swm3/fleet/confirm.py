"""One look at the pool ``unseen`` with researchers trained from new seeds. Every seed (= unit) is judged on 512 problems of its own, everybody of that seed on the same ones:
the trained researcher, itself before practice, itself shown another problem's training, a researcher of the same seed that never observed, tuned AdamW, the searched fixed rule, and
the best of nine AdamW step sizes picked for each unit WITH knowledge of the result (in the opponent's favour). Raw losses of every problem are stored; ``report`` reads only those.
python confirm.py run NAME FAMILY TAG BLIND_TAG STEP_SIZE      python confirm.py report NAME"""
import json
import sys

import numpy as np
from scipy import stats

MARGIN = 0.005


def test(d):
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    m, lo, hi = d.mean(), d.mean() - h, d.mean() + h
    return dict(verdict="SUPPORTED" if lo > 0 and m >= MARGIN else "UNSUPPORTED" if hi < MARGIN else "INCONCLUSIVE", mean=round(m, 5), low=round(lo, 5), high=round(hi, 5), wins=int((d > 0).sum()), units=len(d))


def report(d):
    L = {k: np.array(v, float) for k, v in d["loss"].items()}                                # [unit, problem]; the grid [rule, unit, problem]
    ids, org, n = np.array(d["problems"]), np.array(d["origin"]), len(L["researcher"])
    if any(v.shape[-2:] != ids.shape or not np.isfinite(v).all() for v in L.values()) or len({tuple(x) for x in ids}) != n:
        raise RuntimeError("incomplete record or shared problems")
    grid, me = L.pop("grid"), L["researcher"].mean(1)
    opp = {k: v.mean(1) for k, v in L.items() if k != "researcher"}
    opp["best AdamW in hindsight"] = grid.mean(2).min(0)
    out = {"loss": {k: round(float(v.mean()), 4) for k, v in {"researcher": me, **opp}.items()}, "claims": {f"researcher against {k}": test(v - me) for k, v in opp.items()}}
    # the same contrast with the table or kind of function as unit: is it carried by a few origins?
    x, by = (L["searched rule"] - L["researcher"]).ravel(), {}
    for o in np.unique(org):
        by[d["names"][o]] = float(x[(org == o).ravel()].mean())
    v = np.array(list(by.values()))
    out["by origin, against the searched rule"] = dict(test(v), worst=sorted((round(b, 4), a) for a, b in by.items())[:3])
    return out


if __name__ == "__main__":
    if sys.argv[1] == "report":
        import os
        r = report(json.load(open(f"{os.environ['FLEET_RUNS']}/confirm_{sys.argv[2]}.json")))
        print(json.dumps(r, indent=1))
        sys.exit()
    import torch

    from headroom import LRS
    from probe import other
    from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
    from swm2.investigation import rule as R
    _, _, name, fam, tag, blind, lr = sys.argv
    o, P = json.load(open(f"{RD.RUNS}/opponents_{fam}.json")), PO.Pool(sys.argv[7] if len(sys.argv) > 7 else "unseen")

    def get(t):
        j, d = json.load(open(f"{RD.RUNS}/learn_{fam}_{t}.json")), RD.load(f"learn_{fam}_{t}")
        i = [k for k, r in enumerate(j["rows"]) if abs(r[1] - float(lr)) < 1e-9]
        if max(int(a) for a in j["curve"]) != j["planned"]:
            raise SystemExit(f"{t} is not finished")
        return F.Controller(j["width"], write=j.get("write", 12) > 12), d["P"][i].cuda(), [j["rows"][k][2] for k in i]
    (c, th, seeds), (cb, tb, sb) = get(tag), get(blind)
    if seeds != sb:
        raise SystemExit("other seeds")
    streams = [("confirm", s) for s in seeds]
    see = F.sight([False] * len(sb), cb.nf, "cuda")

    def run(who_of, seen=None):
        a = [RC.evaluate(who_of(slice(i, i + 16)), P, streams[i:i + 16], fam, 4, 128, name="confirm", raw=True, seen=seen) for i in range(0, len(seeds), 16)]
        return [torch.cat([x[k] for x in a]).reshape(len(seeds), -1).cpu().numpy() for k in (0, 1)]
    rule = lambda z: (lambda i: F.fixed(torch.as_tensor(np.asarray(z), dtype=torch.float32, device="cuda")[None].expand(len(seeds[i]), -1)))
    me, ids = run(lambda i: c.bind(th[i]))
    new = c.fresh(*[("learn", s) for s in seeds])
    L = {"researcher": me, "itself before practice": run(lambda i: c.bind(new[i]))[0], "itself seeing another training": run(lambda i: c.bind(th[i]), other(16))[0],
         "one that never observed": run(lambda i: cb.bind(tb[i], see[i]))[0], "tuned AdamW": run(rule(R.inverse(lr=o["adamw"], wd=1e-4)))[0], "searched rule": run(rule(o["universal"]))[0]}
    L["grid"] = np.stack([run(rule(R.inverse(lr=x, wd=1e-4)))[0] for x in LRS])
    d = dict(tag=tag, blind=blind, lr=lr, seeds=seeds, family=fam, pool=[P.kind, P.digest], problems=ids.tolist(), origin=P.origin[ids].tolist(), names=P.names, loss={k: np.round(v, 5).tolist() for k, v in L.items()})
    RD.save(f"confirm_{name}", d)
    print(json.dumps(report(d), indent=1))
