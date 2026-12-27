"""One look at the bank ``bank_confirm`` with researchers trained from 64 new seeds. Every seed (= unit) owns 480 problems nobody else gets; everybody of that seed is judged on the
same ones: the trained researcher, itself before practice, itself shown another problem's training, a researcher of the same seed that never observed (trained that way), tuned AdamW,
the searched fixed rule, and nine AdamW step sizes, of which the best is picked for each unit WITH knowledge of the result (in the opponent's favour).
python confirm.py freeze NAME FAMILY TAG BLIND_TAG   writes the manifest: checkpoints, seeds, sight, recipe, every tensor of the bank, who gets which problems, rules, all code that
                                  is used. To be committed before the look.
python confirm.py run NAME        refuses if anything differs from the manifest or if the bank was already looked at under any name (manifests/looks.json)
python confirm.py report NAME     numpy and json only; reads the raw losses and the manifest"""
import hashlib
import json
import os
import sys

import numpy as np
from scipy import stats

RUNS, HERE = os.environ.get("FLEET_RUNS", "runs"), os.path.dirname(os.path.abspath(__file__))
MANIFESTS = os.path.join(HERE, "..", "..", "..", "results", "swm3", "fleet", "manifests")
MARGIN, UNITS, EACH, BANK, SEEDS = 0.005, 64, 480, "bank_confirm", list(range(1000, 1064))
RECIPE = {"width": 48, "steps": 256, "step_size": 0.01, "guard": [0.3, 0.1]}                 # as registered in PREREG_CONFIRM.md
RULES = "b4aad79c352068b0"                                                                 # digest of the two fixed rules, chosen before the registration (393 tries)
FILES = ("confirm.py", "probe.py", "learn.py")
ARMS = ("researcher", "itself before practice", "itself seeing another training", "one that never observed", "tuned AdamW", "searched rule")
GRID = (1e-4, 3e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2, 2e-2, 5e-2)


class Refused(RuntimeError):
    pass


def need(ok, why):
    if not ok:
        raise Refused(why)


def digest(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def test(d):
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    m, lo, hi = d.mean(), d.mean() - h, d.mean() + h
    return dict(verdict="SUPPORTED" if lo > 0 and m >= MARGIN else "UNSUPPORTED" if hi < MARGIN else "INCONCLUSIVE", mean=round(m, 5), low=round(lo, 5), high=round(hi, 5), wins=int((d > 0).sum()), units=len(d))


def same(x):
    """Digest of integers in their order, as in banks.py."""
    return hashlib.sha256(",".join(str(int(i)) for i in np.ravel(x)).encode()).hexdigest()[:16]


def sealed(m):
    return hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()[:16]


def check_manifest(m):
    need(m["observing"]["seeds"] == m["blind"]["seeds"] == SEEDS, "other seeds than registered")
    need(all(m[k][a] == b for k in ("observing", "blind") for a, b in RECIPE.items()), "another recipe than registered")
    need(sealed(m.get("rules")) == RULES, "other fixed rules than registered")
    b = m.get("bank") or {}
    need(b.get("kind") == BANK and b.get("units") == UNITS and b.get("each") == EACH and all(b.get(k) for k in ("digest", "plan", "origins", "grid", "tables and kinds")), "bank missing or not the registered one")
    need(set(m.get("files") or {}) == set(FILES) and m.get("engine"), "code not bound")
    need(m["observing"]["checkpoint"] != m["blind"]["checkpoint"] and m["observing"]["tag"] != m["blind"]["tag"], "the control is the researcher itself")
    need(m["observing"]["sees"] is True and m["blind"]["sees"] is False, "the control was allowed to observe, or the researcher was not")
    need(all(m["observing"][k] == m["blind"][k] for k in ("width", "steps", "guard", "step_size", "made_by", "target_steps")), "researcher and control practised differently")
    need(m["grid"] == list(GRID) and m["arms"] == list(ARMS) and m["units"] == UNITS and m["each"] == EACH, "other arms, grid or numbers than registered")


def report(d, m):
    check_manifest(m)
    need(d["manifest"] == sealed(m), "judged under another manifest")
    ids, org = np.array(d["problems"]["researcher"]), np.array(d["origin"])
    need(same(ids) == m["bank"]["plan"], "other problems, or in another order, than allotted")
    need(org.shape == ids.shape and same(org) == m["bank"]["origins"] and len(np.unique(org)) == m["bank"]["tables and kinds"], "origins differ from the bank's")
    need(ids.shape == (UNITS, EACH) and len(np.unique(ids)) == ids.size, "problems missing or used twice")
    need(set(d["loss"]) == set(ARMS) and d["grid_rates"] == list(GRID), "arms or step sizes missing")
    need(set(d["problems"]) == set(ARMS) | {f"grid {x}" for x in GRID} and all(np.array_equal(ids, v) for v in d["problems"].values()), "arms judged on different problems")
    L, grid = {k: np.array(v, float) for k, v in d["loss"].items()}, np.array(d["grid"], float)
    need(all(v.shape == ids.shape and np.isfinite(v).all() for v in L.values()) and grid.shape == (len(GRID), *ids.shape) and np.isfinite(grid).all(), "numbers missing")
    need(all(not np.array_equal(L["researcher"], v) for k, v in L.items() if k != "researcher"), "a control has the researcher's results")
    me = L["researcher"].mean(1)
    opp = {k: v.mean(1) for k, v in L.items() if k != "researcher"}
    opp["best AdamW in hindsight"] = grid.mean(2).min(0)
    c = {f"researcher against {k}": test(v - me) for k, v in opp.items()}
    left = test(opp["searched rule"] - opp["itself seeing another training"])
    out = {"loss": {k: round(float(v.mean()), 4) for k, v in {"researcher": me, **opp}.items()}, "claims": c,
           "lead over the searched rule that remains when it sees another training": dict(left, nothing_left=left["low"] > -MARGIN and left["high"] < MARGIN)}
    out["conclusion"] = ("SUPPORTED: learned to construct training rules that beat the best fixed one, and observing is part of it" if all(c[f"researcher against {k}"]["verdict"] == "SUPPORTED" for k in ("searched rule", "one that never observed"))
                         else "a better schedule or rule, use of observation not shown" if c["researcher against searched rule"]["verdict"] == "SUPPORTED" else "NOT SUPPORTED: no lead over the best fixed rule shown")
    # the same contrast with the table or kind of function as unit: is it carried by a few origins?
    for k in ("searched rule", "one that never observed"):
        x = L[k] - L["researcher"]
        by = {d["names"][o]: float(x[org == o].mean()) for o in np.unique(org)}
        out[f"by origin, against {k}"] = dict(test(np.array(list(by.values()))), worst=sorted((round(b, 4), a) for a, b in by.items())[:3])
    return out


def part(t, fam, sees):
    from swm2.fleet import records as RD
    j = json.load(open(f"{RD.RUNS}/learn_{fam}_{t}.json"))
    need(max(int(a) for a in j["curve"]) == j["planned"], f"{t} is not finished")
    need({r[0] for r in j["rows"]} == {sees}, f"{t}: other sight than its part in the test")
    need(len({r[1] for r in j["rows"]}) == 1, f"{t}: several step sizes")
    return dict(tag=t, width=j["width"], seeds=[r[2] for r in j["rows"]], step_size=j["rows"][0][1], sees=sees, steps=j["planned"], guard=j["guard"], made_by=j["made_by"], target_steps=j["target_steps"], checkpoint=digest(f"{RD.RUNS}/learn_{fam}_{t}.pt"))


def code():
    return {f: digest(os.path.join(HERE, f)) for f in FILES}


def looks():
    p = os.path.join(MANIFESTS, "looks.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def freeze(name, fam, tag, blind):
    from swm2.fleet import banks as BK, records as RD
    from swm2.investigation import rule as R
    p, o = os.path.join(MANIFESTS, f"confirm_{name}.json"), json.load(open(f"{RD.RUNS}/opponents_{fam}.json"))
    need(not os.path.exists(p), "already frozen")
    m = dict(name=name, family=fam, observing=part(tag, fam, True), blind=part(blind, fam, False), weights="last", bank=BK.Bank(BANK, "cpu").about, units=UNITS, each=EACH, arms=list(ARMS), grid=list(GRID),
             rules={"tuned AdamW": R.inverse(lr=o["adamw"], wd=1e-4).tolist(), "searched rule": list(o["universal"])}, tries=o["tries"], margin=MARGIN, engine=RD.SOURCE, files=code(), rows="only judging rows that are new")
    check_manifest(m)
    os.makedirs(MANIFESTS, exist_ok=True)
    json.dump(m, open(p, "w"), indent=1)
    print("frozen", p)


def run(name):
    import torch

    from probe import other
    from swm2.fleet import banks as BK, engine as F, records as RD, recurse as RC
    from swm2.investigation import rule as R
    m = json.load(open(os.path.join(MANIFESTS, f"confirm_{name}.json")))
    fam, seen = m["family"], looks()
    check_manifest(m)
    need(BANK not in seen, f"{BANK} is spent: it was looked at under manifest {seen.get(BANK)}")                # wherever results are written (R000009/F28); a look that was interrupted is spent too
    need(not os.path.exists(f"{RD.RUNS}/confirm_{name}.json"), "the look was already taken")
    need(m["engine"] == RD.SOURCE and m["files"] == code(), "the code changed after freezing")
    P = BK.Bank(BANK)
    need(json.loads(json.dumps(P.about)) == m["bank"], "other bank than frozen")
    json.dump({**seen, BANK: sealed(m)}, open(os.path.join(MANIFESTS, "looks.json"), "w"), indent=1)
    who = {}
    for k in ("observing", "blind"):
        x = m[k]
        need(part(x["tag"], fam, x["sees"]) == x, f"{k}: not the frozen checkpoint")
        who[k] = RD.load(f"learn_{fam}_{x['tag']}")["P"].cuda()
    c, seeds = F.Controller(m["observing"]["width"]), m["observing"]["seeds"]
    streams, see = [("confirm", u) for u in range(UNITS)], F.sight([False] * UNITS, c.nf, "cuda")

    def judge(who_of, seen=None):
        a = [RC.evaluate(who_of(slice(i, i + 16)), P, streams[i:i + 16], fam, B=EACH // len(BK.GRID), name="confirm", raw=True, seen=seen, grid=BK.GRID) for i in range(0, UNITS, 16)]
        return [torch.cat([x[k] for x in a]).reshape(UNITS, -1).cpu().numpy() for k in (0, 1)]
    rule = lambda z: (lambda i: F.fixed(torch.as_tensor(np.asarray(z), dtype=torch.float32, device="cuda")[None].expand(16, -1)))
    new = c.fresh(*[("learn", s) for s in seeds])
    got = {"researcher": judge(lambda i: c.bind(who["observing"][i])), "itself before practice": judge(lambda i: c.bind(new[i])), "itself seeing another training": judge(lambda i: c.bind(who["observing"][i]), other(16)),
           "one that never observed": judge(lambda i: c.bind(who["blind"][i], see[i])), **{k: judge(rule(z)) for k, z in m["rules"].items()}, **{f"grid {x}": judge(rule(R.inverse(lr=x, wd=1e-4))) for x in GRID}}
    ids = got["researcher"][1]
    RD.save(f"confirm_{name}", dict(manifest=sealed(m), problems={k: v[1].tolist() for k, v in got.items()}, origin=P.origin[ids].tolist(), names=P.names,
                                    loss={k: np.round(got[k][0].astype(float), 5).tolist() for k in ARMS}, grid=[np.round(got[f"grid {x}"][0].astype(float), 5).tolist() for x in GRID], grid_rates=list(GRID)))
    print("stored; read it with: confirm.py report", name)


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze(*sys.argv[2:])
    elif sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        r = report(json.load(open(f"{RUNS}/confirm_{sys.argv[2]}.json")), json.load(open(os.path.join(MANIFESTS, f"confirm_{sys.argv[2]}.json"))))
        print(json.dumps(r, indent=1))
        json.dump(r, open(f"{RUNS}/verdict_confirm_{sys.argv[2]}.json", "w"), indent=1)
