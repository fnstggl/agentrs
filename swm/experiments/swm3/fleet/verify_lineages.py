"""Independent reading of the lineage records: numpy and json only, nothing from the engine, no stored aggregate is used. Every worth is rebuilt from the loss of every single
judging problem of every identified recipient.
python verify_lineages.py NAME [NAME ..]          the registered analysis: exactly lineages 0-47, each once, one manifest, bank ``bank_lineage``; anything else is refused
python verify_lineages.py --development NAME ..   the same numbers without any verdict           (--damage: also show that broken records are refused)"""
import copy
import json
import os
import sys

import numpy as np
from scipy import stats

RUNS = os.environ.get("FLEET_RUNS", "runs")
NEED = ("live", "frozen0", "renamed0", "practised", "live_mem", "frozen0_mem", "adamw", "searched", "line0", "lineS")
FIXED = {"adamw": "adamw", "searched": "searched", "lineS": "searched"}
MARGIN, UNITS, BANK, EACH = 0.005, 48, "bank_lineage", 512
MANIFEST = ("family", "arms", "M", "MR", "deep", "guard", "recipient_B", "start", "along", "prepared", "prepared_digest", "lr", "pool", "rules", "source", "generations")


class Refused(RuntimeError):
    pass


def need(ok, why):
    if not ok:
        raise Refused(why)


def worth(loss, base):
    """Relative loss reduction per recipient; two young and two mature ones count the same. loss, base: [4 recipients, problems]"""
    return float(np.mean(1 - loss.mean(-1) / base.mean(-1)))


def one_result(prints, loss, what):
    """The same recipient on the same problems has one loss, whoever is said to have made it."""
    seen = {}
    for p, x in zip(prints, loss):
        need(p not in seen or np.array_equal(seen[p], x), f"{what}: one recipient, two results")
        seen[p] = x


def read(d, gens=3):
    need(d.get("complete") and d["generations"] == gens == len(d["gens"]), "unfinished record")
    arms, lin = list(d["arms"]), d["lineages"]
    need(tuple(arms) == NEED, "other arms")
    need(len(set(lin)) == len(lin), "a lineage twice")
    base, ids = np.array(d["R0"]["loss"], float), np.array(d["R0"]["problems"])
    L, A = len(lin), len(arms)
    need(base.shape[:2] == (L, 4) and ids.shape == base.shape, "R0 has another shape than the problems")
    need(np.isfinite(base).all() and (ids == ids[:, :1]).all(), "recipients of a lineage judged on different problems")
    ids = ids[:, 0]
    need(len(np.unique(ids)) == ids.size, "a problem is used twice")
    who, I0 = np.array(d["R0"]["who"]), np.array(d["I0"]["who"])
    need(len(set(who.ravel())) == L * 4 and len(set(I0)) == L, "recipients or first editors are not all different")
    W, N = {a: np.zeros((L, gens)) for a in arms}, {a: np.zeros((L, gens)) for a in arms}
    at = lambda a: np.arange(L) * A + arms.index(a)
    idle, last = 0, None
    for g, x in enumerate(d["gens"]):
        w, n = np.array(x["as_improver"], float), np.array(x["networks"], float)
        need(w.shape == (L * A, *base.shape[1:]) and n.shape == (L * A, base.shape[2]), "missing recipients or problems")
        need(np.isfinite(w).all() and np.isfinite(n).all(), "missing numbers")
        need(x["steps"] == d["M"] and np.shape(x["applied"])[2] * 8 == d["MR"] and np.shape(x["edit_rules"])[:2] == (L * A, d["M"] // 8), "other number of steps than registered")
        F = {k: np.array(x[k]) for k in ("recipient", "editor", "who", "edit_all", "memory_in", "memory_out", "developed", "applied_all")}
        need(all(len(v) == L * A for v in F.values()), "missing fingerprints")
        rec, ed, D, made = F["recipient"], F["editor"], F["who"], F["developed"]
        now = {a: I0 if last is None else last[at(a)] for a in ("live", "line0", "lineS")}
        for a in arms:
            need((rec[at(a)] == now[a if a in now else "live"]).all(), f"{a} edited another recipient")
            want = np.array(["rule " + d["rules"][FIXED[a]]] * L) if a in FIXED else now["live"] if a in ("live", "live_mem") else now["lineS"] if a == "practised" else I0
            need((ed[at(a)] == want).all(), f"{a}: another editor than it should be")
            mem = d["gens"][g - 1]["memory_out"] if g and a.endswith("_mem") else None
            need((F["memory_in"][at(a)] == (np.array(mem)[at("live")] if mem else "none")).all(), f"{a}: another memory than it should have")
        need((made != np.repeat(who, A, 0)).all() and (D != rec).all(), "an edit changed nothing")
        # one cause, one result: same editor, recipient and memory -> same edit; same edit -> same descendant; same recipient -> same losses
        for l in range(L):
            r = range(l * A, (l + 1) * A)
            for key, val, what in (([(ed[i], rec[i], F["memory_in"][i]) for i in r], [(F["edit_all"][i], D[i]) for i in r], "same editor and recipient, other edit"),
                                   ([(rec[i], F["edit_all"][i]) for i in r], [D[i] for i in r], "same recipient and updates, other descendant"),
                                   ([D[i] for i in r], [tuple(made[i]) for i in r], "same descendant, other development of R0")):
                got = {}
                for k, v in zip(key, val):
                    need(got.setdefault(k, v) == v, what)
            one_result(D[list(r)], n[list(r)], "descendant")
            one_result(np.concatenate([who[l], made[list(r)].ravel()]), np.concatenate([base[l], w[list(r)].reshape(-1, base.shape[2])]), "R0")
        need((D[at("renamed0")] == D[at("frozen0")]).all() and (w[at("renamed0")] == w[at("frozen0")]).all(), "a new name changed the result")
        need(g > 0 or (D[at("live")] == D[at("frozen0")]).all(), "in generation 1 the live editor is I0")
        idle += int(g > 0) * int((D[at("live")] == D[at("frozen0")]).sum())
        for a in arms:
            for l, i in enumerate(at(a)):
                W[a][l, g], N[a][l, g] = worth(w[i], base[l]), n[i].mean()
        last = D
    i0 = np.array([worth(x, b) for x, b in zip(np.array(d["I0"]["as_improver"], float), base)]), np.array(d["I0"]["networks"], float).mean(1)
    return dict(W=W, N=N, W0=i0[0], N0=i0[1], ids=ids, idle=idle, cost=sum(x["target_steps"] for x in d["gens"]))


def test(d, margin=MARGIN):
    d = np.asarray(d, float)
    m, h = d.mean(), stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return {"verdict": "SUPPORTED" if m - h > 0 and m >= margin else "UNSUPPORTED" if m + h < margin else "INCONCLUSIVE",
            "mean": round(m, 5), "low": round(m - h, 5), "high": round(m + h, 5), "wins": int((d > 0).sum()), "units": len(d), "signflip_p": round(flip(d), 4)}


def flip(d, n=20000):
    r = np.random.default_rng(0).choice([-1, 1], (n, len(d)))
    return float((np.abs((r * d).mean(1)) >= abs(d.mean()) - 1e-15).mean())


def report(names, registered=True):
    recs = [json.load(open(f"{RUNS}/lineages_{n}.json")) for n in names]
    need(all(r[k] == recs[0][k] for r in recs for k in MANIFEST), "files of different experiments")
    lin = sorted(l for r in recs for l in r["lineages"])
    if registered:
        need(lin == list(range(UNITS)) and recs[0]["pool"][0] == BANK and np.shape(recs[0]["R0"]["loss"])[1:] == (4, EACH), f"the registered analysis takes lineages 0-{UNITS - 1} once, on {BANK}, with {EACH} problems each")
    need(len(set(lin)) == len(lin), "a lineage twice")
    parts = [read(r) for r in recs]
    W, N = ({a: np.concatenate([p[k][a] for p in parts]) for a in NEED} for k in ("W", "N"))
    W0, N0, ids = (np.concatenate([p[k] for p in parts]) for k in ("W0", "N0", "ids"))
    need(len(np.unique(ids)) == ids.size, "a problem is used by two lineages")
    late = lambda x: x[:, 1:].mean(1)
    none = np.concatenate([W0[:, None], W["live"][:, :-1]], 1)                               # what the recipient was worth before the edit
    c = {"EVOLVED AGAINST FROZEN EDITOR": test(late(W["live"] - W["frozen0"])),
         "SELF-EDITED AGAINST EQUALLY PRACTISED EDITOR": test(late(W["live"] - W["practised"])),
         "live edit against no edit": test(late(W["live"] - none)),
         "I3 against I0 as improver": test(W["live"][:, -1] - W0), "I3 against I0 as researcher (relative loss)": test(1 - N["live"][:, -1] / N0),
         "live line against a line edited by I0 for ever, last generation": test(W["live"][:, -1] - W["line0"][:, -1]),
         "live line against a line edited by the searched rule for ever, last generation": test(W["live"][:, -1] - W["lineS"][:, -1]),
         "live against adamw": test(late(W["live"] - W["adamw"])), "live against searched": test(late(W["live"] - W["searched"])),
         "evolved against frozen, both with the live editor's memory": test(late(W["live_mem"] - W["frozen0_mem"])),
         "memory alone, frozen ancestor": test(late(W["frozen0_mem"] - W["frozen0"])), "memory alone, live editor": test(late(W["live_mem"] - W["live"])),
         "evolved against frozen editor, descendants as researchers": test(late(1 - N["live"] / N["frozen0"]))}
    a, b, up, use = c["EVOLVED AGAINST FROZEN EDITOR"], c["SELF-EDITED AGAINST EQUALLY PRACTISED EDITOR"], c["I3 against I0 as improver"], c["live line against a line edited by the searched rule for ever, last generation"]
    ok = lambda x: x["verdict"] == "SUPPORTED"
    # the sentence the numbers allow, strongest first; fixed before the first lineage
    say = ("NO RECURSIVE IMPROVEMENT SHOWN: the evolved editor is not shown to be better than its frozen ancestor" if not ok(a) else
           "NO RECURSIVE IMPROVEMENT: the evolved editor is better than its frozen ancestor, but the line as a whole did not become a better improver" if not ok(up) else
           "BETTER EDITOR THROUGH MORE PRACTICE: self-editing is not shown to do more than the same number of ordinary practice steps" if not ok(b) else
           "RECURSIVE IMPROVEMENT, BUT NOT YET A USEFUL WAY TO SPEND THE COMPUTE: a line edited by the best fixed rule is as good" if not ok(use) else
           "RECURSIVE IMPROVEMENT, also against a line edited by the best fixed rule")
    out = {"lineages": len(lin), "problems_per_lineage": ids.shape[1], "pairs where live and frozen editor made the same descendant (count as zero effect)": sum(p["idle"] for p in parts), "target_steps": sum(p["cost"] for p in parts),
           "manifest": {k: recs[0][k] for k in MANIFEST}, "conclusion": say, "claims": c, "worth": {"I0": round(W0.mean(), 4), **{k: W[k].mean(0).round(4).tolist() for k in NEED}},
           "networks": {"I0": round(N0.mean(), 4), **{k: N[k].mean(0).round(4).tolist() for k in NEED}}}
    if not registered:
        out["conclusion"] = "DEVELOPMENT, no conclusion"
        for x in c.values():
            x.pop("verdict")
    return out


def damage(d):
    """Broken copies of a record; every one must be refused."""
    A = list(d["arms"])

    def put(f):
        x = copy.deepcopy(d)
        f(x)
        return x

    def alias(x):                                                                            # the review's counterexample: the same edited recipients, the old losses
        for g in (1, 2):
            for k in ("developed", "applied", "applied_all"):
                x["gens"][g][k][A.index("live")] = copy.deepcopy(x["gens"][g][k][A.index("frozen0")])
    i = {a: A.index(a) for a in A}
    cases = {"recipients of the frozen editor under the losses of the live one": alias,
             "same descendant, other losses": lambda x: x["gens"][1]["who"].__setitem__(i["live"], x["gens"][1]["who"][i["frozen0"]]),
             "same updates, other descendant": lambda x: x["gens"][1]["edit_all"].__setitem__(i["live"], x["gens"][1]["edit_all"][i["frozen0"]]),
             "renamed editor differs": lambda x: x["gens"][1]["as_improver"][i["renamed0"]][0].__setitem__(0, 9.0),
             "arm missing": lambda x: x["arms"].__setitem__(i["practised"], "nothing"), "generation missing": lambda x: x["gens"].pop(),
             "recipient missing": lambda x: x["gens"][2]["as_improver"].pop(), "number missing": lambda x: x["gens"][2]["as_improver"][0][0].__setitem__(3, float("nan")),
             "other problems": lambda x: x["R0"]["problems"][0][1].__setitem__(0, -1), "unfinished": lambda x: x.__setitem__("complete", False),
             "problem used twice": lambda x: [r.__setitem__(0, r[1]) for r in x["R0"]["problems"][0]],
             "edit without effect": lambda x: x["gens"][0]["who"].__setitem__(i["adamw"], x["gens"][0]["recipient"][i["adamw"]]), "exchanged recipient": lambda x: x["gens"][1]["recipient"].__setitem__(i["frozen0"], "other"),
             "frozen editor exchanged": lambda x: x["gens"][1]["editor"].__setitem__(i["frozen0"], "other"), "practised editor is the live one": lambda x: x["gens"][1]["editor"].__setitem__(i["practised"], x["gens"][1]["editor"][i["live"]]),
             "memory never handed over": lambda x: x["gens"][1]["memory_in"].__setitem__(i["live_mem"], "none"), "live editor had memory": lambda x: x["gens"][1]["memory_in"].__setitem__(i["live"], x["gens"][0]["memory_out"][i["live"]]),
             "recipient never edited": lambda x: x["gens"][1]["developed"][2].__setitem__(0, x["R0"]["who"][0][0]), "fewer steps": lambda x: x["gens"][1].__setitem__("steps", 8)}
    out = {}
    for k, f in cases.items():
        try:
            read(put(f))
            out[k] = "ACCEPTED (wrong)"
        except Refused as e:
            out[k] = f"refused: {e}"
    return out


if __name__ == "__main__":
    names, dev = [a for a in sys.argv[1:] if a[:2] != "--"], "--development" in sys.argv
    r = report(names, not dev)
    if "--damage" in sys.argv:
        r["damage"] = damage(json.load(open(f"{RUNS}/lineages_{names[0]}.json")))
    print(json.dumps(r, indent=1))
    json.dump(r, open(f"{RUNS}/verdict_{names[0]}.json", "w"), indent=1)
