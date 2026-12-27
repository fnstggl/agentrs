"""Second registered look (PREREG_CONFIRM2.md): is it worth something to a researcher to SEE a training, when the training is unlike those it practised on? 64 new pairs; the two of a pair
have the same start weights, practice problems and number of steps; one saw every training, the other never anything but time, horizon and kind of tensor. No further learning.
Every pair owns 480 problems of ``bank_second`` and trains fresh networks on them under three conditions:
  home      as practised
  changed   everything changed at once: deeper, wider, longer, worse scaled, noisier. In this condition the effect was found on other pairs and other problems
  other     another combination, never tried with any researcher before this look: shallow, very wide, all tanh, up to 256 steps, narrow start scales, minibatches of 8
python confirm2.py freeze NAME FAMILY TAG BLIND_TAG    the manifest, to be committed before the look
python confirm2.py run NAME                            refuses if anything differs from the manifest or the bank was looked at
python confirm2.py report NAME                         numpy and json only; reads raw losses and manifest"""
import json
import os
import sys

import numpy as np

import confirm as V
from confirm import Refused, digest, need, same, sealed, test  # noqa: F401

MARGIN, UNITS, EACH, BANK, SEEDS = V.MARGIN, 64, 480, "bank_second", list(range(3000, 3064))
FILES = ("confirm2.py", "confirm.py", "probe.py", "learn.py")
ARMS = ("sees", "never saw any", "sees another training", "before practice", "searched rule")
GRID = V.GRID
CONDITIONS = {"home": dict(layers=(1, 2, 3), hidden=(8, 32), T=(32, 64), scale=2.0, mb=16, tanh=0.5, n=(32, 256)),
              "changed": dict(layers=(4, 5), hidden=(48, 64), T=(128, 192), scale=3.0, mb=4, tanh=0.5, n=(32, 256)),
              "other": dict(layers=(1, 2), hidden=(96, 128), T=(96, 256), scale=1.0, mb=8, tanh=1.0, n=(32, 256))}
SETS = {"home": [(l, t) for l in (1, 2, 3) for t in (32, 64)], "changed": [(l, t) for l in (4, 5) for t in (128, 160, 192)], "other": [(l, t) for l in (1, 2) for t in (96, 160, 256)]}
plain = lambda x: json.loads(json.dumps(x))


def check_manifest(m):
    a, b = m["observing"], m["blind"]
    need(a["seeds"] == b["seeds"] == SEEDS, "other seeds than registered")
    need(all(x[k] == v for x in (a, b) for k, v in V.RECIPE.items()), "another recipe than registered")
    need(sealed(m.get("rules")) == V.RULES, "other fixed rules than registered")
    k = m.get("bank") or {}
    need(k.get("kind") == BANK and k.get("units") == UNITS and k.get("each") == EACH and all(k.get(x) for x in ("digest", "plan", "origins", "tables and kinds")), "bank missing or not the registered one")
    need(set(m.get("files") or {}) == set(FILES) and m.get("engine"), "code not bound")
    need(a["checkpoint"] != b["checkpoint"] and a["tag"] != b["tag"], "the control is the researcher itself")
    need(a["sees"] is True and b["sees"] is False, "the control was allowed to observe, or the researcher was not")
    need(all(a[x] == b[x] for x in ("width", "steps", "guard", "step_size", "made_by", "target_steps")), "researcher and control practised differently")
    need(m["conditions"] == plain(CONDITIONS) and m["sets"] == plain(SETS) and m["arms"] == list(ARMS) and m["grid"] == list(GRID), "other conditions, arms or step sizes than registered")


def report(d, m):
    check_manifest(m)
    need(d["manifest"] == sealed(m), "judged under another manifest")
    ids, org = np.array(d["problems"]), np.array(d["origin"])
    need(ids.shape == (UNITS, EACH) and len(np.unique(ids)) == ids.size and same(ids) == m["bank"]["plan"], "problems missing, used twice or other than allotted")
    need(org.shape == ids.shape and same(org) == m["bank"]["origins"], "origins differ from the bank's")
    need(set(d["loss"]) == set(d["grid"]) == set(CONDITIONS) and all(d["same problems"].values()) and set(d["same problems"]) == {f"{c}: {a}" for c in CONDITIONS for a in (*ARMS, *(f"grid {x}" for x in GRID))}, "a condition or an arm is missing or was judged on other problems")
    out, worth = {"units": UNITS, "problems per unit and condition": EACH}, {}
    for c in CONDITIONS:
        L, g = {k: np.array(v, float) for k, v in d["loss"][c].items()}, np.array(d["grid"][c], float)
        need(set(L) == set(ARMS) and all(v.shape == ids.shape and np.isfinite(v).all() for v in L.values()) and g.shape == (len(GRID), *ids.shape) and np.isfinite(g).all(), f"{c}: numbers missing")
        need(all(not np.array_equal(L["sees"], v) for k, v in L.items() if k != "sees"), f"{c}: a control has the researcher's results")
        me, opp = L["sees"].mean(1), {k: v.mean(1) for k, v in L.items() if k != "sees"}
        opp["best AdamW in hindsight"] = g.mean(2).min(0)
        worth[c], x = opp["never saw any"] - me, L["never saw any"] - L["sees"]
        by = {d["names"][o]: float(x[org == o].mean()) for o in np.unique(org)}
        out[c] = {"loss": {k: round(float(v.mean()), 4) for k, v in {"sees": me, **opp}.items()}, "worst unit": {"sees": round(float(me.max()), 3), "never saw any": round(float(opp["never saw any"].max()), 3)}, "lead of the one that sees over": {k: test(v - me) for k, v in opp.items()},
                  "worth of seeing, tables and kinds as units": dict(test(np.array(list(by.values()))), worst=sorted((round(b, 4), a) for a, b in by.items())[:3])}
    out["more worth when changed than at home"], out["more worth in the other condition than at home"] = test(worth["changed"] - worth["home"]), test(worth["other"] - worth["home"])
    a, b = (out[c]["lead of the one that sees over"]["never saw any"]["verdict"] == "SUPPORTED" for c in ("changed", "other"))
    out["conclusion"] = ("SUPPORTED: seeing the training is worth something when the training is unlike the practised ones, also in a combination never tried before" if a and b else
                         "SUPPORTED ONLY WHERE IT WAS FOUND: seeing is worth something when everything is changed at once; not shown for the other combination" if a else
                         "NOT CONFIRMED where it was found, supported for the other combination" if b else "NOT CONFIRMED: no worth of seeing above the margin under changed conditions")
    return out


def freeze(name, fam, tag, blind):
    from swm2.fleet import banks as BK, records as RD
    from swm2.investigation import rule as R
    p, o = os.path.join(V.MANIFESTS, f"confirm_{name}.json"), json.load(open(f"{RD.RUNS}/opponents_{fam}.json"))
    need(not os.path.exists(p), "already frozen")
    m = plain(dict(name=name, family=fam, observing=V.part(tag, fam, True), blind=V.part(blind, fam, False), weights="last", bank=BK.Bank(BANK, "cpu").about, units=UNITS, each=EACH, arms=ARMS, grid=GRID, conditions=CONDITIONS, sets=SETS,
                   rules={"tuned AdamW": R.inverse(lr=o["adamw"], wd=1e-4).tolist(), "searched rule": list(o["universal"])}, tries=o["tries"], margin=MARGIN, engine=RD.SOURCE, files=code(), rows="only judging rows that are new"))
    check_manifest(m)
    json.dump(m, open(p, "w"), indent=1)
    print("frozen", p)


def code():
    return {f: digest(os.path.join(V.HERE, f)) for f in FILES}


def run(name):
    import torch

    from probe import other
    from swm2.fleet import banks as BK, engine as F, records as RD, recurse as RC
    from swm2.investigation import rule as R
    m, seen = json.load(open(os.path.join(V.MANIFESTS, f"confirm_{name}.json"))), V.looks()
    check_manifest(m)
    need(BANK not in seen, f"{BANK} is spent: it was looked at under manifest {seen.get(BANK)}")                # an interrupted look is spent too
    need(not os.path.exists(f"{RD.RUNS}/confirm_{name}.json"), "the look was already taken")
    need(m["engine"] == RD.SOURCE and m["files"] == code(), "the code changed after freezing")
    P, fam, who = BK.Bank(BANK), m["family"], {}
    need(plain(P.about) == m["bank"], "other bank than frozen")
    for k in ("observing", "blind"):
        need(V.part(m[k]["tag"], fam, m[k]["sees"]) == m[k], f"{k}: not the frozen checkpoint")
        who[k] = RD.load(f"learn_{fam}_{m[k]['tag']}")["P"].cuda()
    json.dump({**seen, BANK: sealed(m)}, open(os.path.join(V.MANIFESTS, "looks.json"), "w"), indent=1)
    c, made = F.Controller(m["observing"]["width"]), F.MADE[0]
    see, new = F.sight([False] * UNITS, c.nf, "cuda"), c.fresh(*[("learn", s) for s in m["observing"]["seeds"]])
    F.FAMILY.update({f"confirm2 {k}": v for k, v in CONDITIONS.items()})
    rule, searched = (lambda z: (lambda i: F.fixed(torch.as_tensor(np.asarray(z), dtype=torch.float32, device="cuda")[None].expand(4, -1)))), m["rules"]["searched rule"]
    arms = {"sees": (lambda i: c.bind(who["observing"][i]), None), "never saw any": (lambda i: c.bind(who["blind"][i], see[i]), None), "sees another training": (lambda i: c.bind(who["observing"][i]), other(4)),
            "before practice": (lambda i: c.bind(new[i]), None), "searched rule": (rule(searched), None), **{f"grid {x}": (rule(R.inverse(lr=x, wd=1e-4)), None) for x in GRID}}
    loss, grid, ok, ids = {k: {} for k in CONDITIONS}, {k: [] for k in CONDITIONS}, {}, None
    for k in CONDITIONS:
        for a, (w, seen_) in arms.items():
            x = [RC.evaluate(w(slice(i, i + 4)), P, [("confirm2", u) for u in range(i, i + 4)], f"confirm2 {k}", B=EACH // len(SETS[k]), name="confirm2", raw=True, seen=seen_, grid=SETS[k]) for i in range(0, UNITS, 4)]
            l, j = (torch.cat([y[n] for y in x]).reshape(UNITS, -1).cpu().numpy() for n in (0, 1))
            ids = j if ids is None else ids
            ok[f"{k}: {a}"] = bool(np.array_equal(ids, j))
            l = np.round(l.astype(float), 5).tolist()
            if a in ARMS:
                loss[k][a] = l
            else:
                grid[k].append(l)
        print(k, "judged", flush=True)                                                       # no number before the reader has all
    RD.save(f"confirm_{name}", {"manifest": sealed(m), "problems": ids.tolist(), "origin": P.origin[ids].tolist(), "names": P.names, "loss": loss, "grid": grid, "same problems": ok, "updates": F.MADE[0] - made})
    print("stored; read it with: confirm2.py report", name)


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze(*sys.argv[2:])
    elif sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        r = report(json.load(open(f"{V.RUNS}/confirm_{sys.argv[2]}.json")), json.load(open(os.path.join(V.MANIFESTS, f"confirm_{sys.argv[2]}.json"))))
        r = json.loads(json.dumps(r, default=lambda x: x.item()))
        print(json.dumps(r, indent=1))
        json.dump(r, open(f"{V.RUNS}/verdict_confirm_{sys.argv[2]}.json", "w"), indent=1)
