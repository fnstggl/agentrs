"""Independent reading of the lineage records: numpy and json only, nothing from the engine, no stored aggregate is used. Every worth is rebuilt from the loss of every
single judging problem of every identified recipient. python verify_lineages.py NAME [NAME ..]      (--damage: also show that broken records are refused)"""
import copy
import json
import os
import sys

import numpy as np
from scipy import stats

RUNS = os.environ.get("FLEET_RUNS", "runs")
NEED = ("live", "live_nomem", "frozen0", "frozen0_mem", "renamed0", "adamw", "searched", "random", "line0", "lineS")
MARGIN = 0.005


class Refused(RuntimeError):
    pass


def need(ok, why):
    if not ok:
        raise Refused(why)


def worth(loss, base):
    """Relative loss reduction per recipient, averaged over recipients. loss, base: [4 recipients, problems]"""
    return float(np.mean(1 - loss.mean(-1) / base.mean(-1)))


def read(d, gens=3):
    """-> {arm: [lineages, generations]} of worth as improver, of loss on networks, and the row of I0."""
    need(d.get("complete"), "unfinished record")
    arms, lin = list(d["arms"]), d["lineages"]
    need(set(arms) == set(NEED), f"arms {set(arms) ^ set(NEED)}")
    need(len(set(lin)) == len(lin) and len(d["gens"]) >= gens, "lineages or generations missing")
    need(d["pool"][0] == "unseen" or d["name"].startswith("dev"), "judged on development problems")
    base, ids = np.array(d["R0"]["loss"], float), np.array(d["R0"]["problems"])
    L, A = len(lin), len(arms)
    need(base.shape[:2] == (L, 4) and ids.shape == base.shape, "R0 has another shape than the problems")
    need(np.isfinite(base).all() and (ids == ids[:, :1]).all(), "recipients of a lineage judged on different problems")
    need(all(len(set(map(tuple, ids[:, 0]))) == L for _ in (0,)), "two lineages share their problems")
    who = np.array(d["R0"]["who"])
    need(len(set(who.ravel())) == L * 4, "recipients are not all different")
    W, N = {a: np.zeros((L, gens)) for a in arms}, {a: np.zeros((L, gens)) for a in arms}
    at = lambda a: np.arange(L) * A + arms.index(a)
    for g, x in enumerate(d["gens"][:gens]):
        w, n, e, ap = (np.array(x[k], float) for k in ("as_improver", "networks", "edit_rules", "applied"))
        need(w.shape == (L * A, *base.shape[1:]) and n.shape[0] == L * A, "missing recipients or problems")
        need(np.isfinite(w).all() and np.isfinite(n).all(), "missing numbers")
        need(x["steps"] == d["M"] and ap.shape[2] * 8 == d["MR"], "other number of steps than registered")
        rec, ed, D, made = (np.array(x[k]) for k in ("recipient", "editor", "who", "developed"))
        for a in set(NEED) - {"line0", "lineS"}:
            need((rec[at(a)] == rec[at("live")]).all(), f"{a} edited another recipient")
        parent = np.array(d["I0"]["who"]) if g == 0 else np.array(d["gens"][g - 1]["who"])[at("live")]
        need((rec[at("live")] == parent).all() and (ed[at("live")] == parent).all() and (ed[at("live_nomem")] == parent).all(), "the live editor or recipient is not the last descendant")
        need((ed[at("frozen0")] == np.array(d["I0"]["who"])).all() and (ed[at("frozen0_mem")] == ed[at("frozen0")]).all(), "the frozen editor is not I0")
        need(made.shape == (L * A, 4) and (made != np.repeat(who, A, 0)).all(), "a judged researcher was not edited")
        need((D[at("renamed0")] == D[at("frozen0")]).all(), "a new name changed the descendant")
        for r in (w, n, e, ap):
            need((r[at("renamed0")] == r[at("frozen0")]).all(), "a new name changed the result")
        same = {(a, b): (np.abs(e[at(a)] - e[at(b)]).reshape(L, -1).max(1) == 0) for a, b in (("live_nomem", "frozen0"), ("live", "frozen0_mem"))}
        if g == 0:
            need(all(v.all() for v in same.values()), "in generation 1 live and frozen must be one editor")
        else:
            need(not any(v.any() for v in same.values()), f"generation {g + 1}: two editors acted alike, nothing to credit")
        need(all(np.array(x["changed"])[at(a)].all() for a in ("live", "frozen0")), "an edit changed nothing")
        for a in arms:
            for l, i in enumerate(at(a)):
                W[a][l, g], N[a][l, g] = worth(w[i], base[l]), n[i].mean()
    i0 = {"worth": np.array([worth(x, b) for x, b in zip(np.array(d["I0"]["as_improver"], float), base)]), "networks": np.array(d["I0"]["networks"], float).mean(1)}
    return W, N, i0, ids[:, 0]


def test(d, margin=MARGIN):
    d = np.asarray(d, float)
    m, h = d.mean(), stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return {"verdict": "SUPPORTED" if m - h > 0 and m >= margin else "UNSUPPORTED" if m + h < margin else "INCONCLUSIVE",
            "mean": round(m, 5), "low": round(m - h, 5), "high": round(m + h, 5), "wins": int((d > 0).sum()), "units": len(d), "signflip_p": round(flip(d), 4)}


def flip(d, n=20000):
    r = np.random.default_rng(0).choice([-1, 1], (n, len(d)))
    return float((np.abs((r * d).mean(1)) >= abs(d.mean()) - 1e-15).mean())


def report(names):
    parts = [read(json.load(open(f"{RUNS}/lineages_{n}.json"))) for n in names]
    W, N = ({a: np.concatenate([p[k][a] for p in parts]) for a in NEED} for k in (0, 1))
    i0, late = {k: np.concatenate([p[2][k] for p in parts]) for k in parts[0][2]}, lambda x: x[:, 1:].mean(1)
    ids = np.concatenate([p[3] for p in parts])
    out = {"lineages": len(ids), "problems_per_lineage": ids.shape[1], "problems_used_by_two_lineages": int((np.unique(np.concatenate([np.unique(x) for x in ids]), return_counts=True)[1] > 1).sum())}
    no, mem = late(W["live_nomem"] - W["frozen0"]), late(W["live"] - W["frozen0_mem"])
    ed = test((no + mem) / 2)
    ed["strata"] = {"without memory": test(no), "with memory": test(mem)}
    if ed["verdict"] == "SUPPORTED" and min(no.mean(), mem.mean()) <= 0:
        ed["verdict"] = "INCONCLUSIVE"
    out["claims"] = {"live editor with its memory against frozen ancestor without": test(late(W["live"] - W["frozen0"])), "EVOLVED AGAINST FROZEN EDITOR at equal memory": ed,
                     "memory alone (frozen ancestor)": test(late(W["frozen0_mem"] - W["frozen0"])),
                     "live line against a line edited by I0 for ever, last generation": test(W["live"][:, -1] - W["line0"][:, -1]),
                     "live line against a line edited by the searched rule for ever, last generation": test(W["live"][:, -1] - W["lineS"][:, -1]),
                     **{f"live against {a}": test(late(W["live"] - W[a])) for a in ("adamw", "searched", "random")},
                     "I3 against I0 as improver": test(W["live"][:, -1] - i0["worth"]), "I3 against I0 as researcher (relative loss)": test(1 - N["live"][:, -1] / i0["networks"]),
                     "evolved against frozen editor, descendants as researchers": test(late(1 - (N["live"] + N["live_nomem"]) / (N["frozen0"] + N["frozen0_mem"])))}
    out["worth"] = {"I0": round(i0["worth"].mean(), 4), **{a: W[a].mean(0).round(4).tolist() for a in NEED}}
    out["networks"] = {"I0": round(i0["networks"].mean(), 4), **{a: N[a].mean(0).round(4).tolist() for a in NEED}}
    return out


def damage(d):
    """Broken copies of a real record; every one must be refused."""
    A = list(d["arms"])

    def put(f):
        x = copy.deepcopy(d)
        f(x)
        return x
    cases = {"renamed editor differs": lambda x: x["gens"][1]["as_improver"][A.index("renamed0")][0].__setitem__(0, 9.0),
             "editors acted alike": lambda x: x["gens"][1]["edit_rules"].__setitem__(A.index("live_nomem"), x["gens"][1]["edit_rules"][A.index("frozen0")]),
             "arm missing": lambda x: x["arms"].__setitem__(A.index("random"), "nothing"), "generation missing": lambda x: x["gens"].pop(),
             "recipient missing": lambda x: x["gens"][2]["as_improver"].pop(), "number missing": lambda x: x["gens"][2]["as_improver"][0][0].__setitem__(3, float("nan")),
             "other problems": lambda x: x["R0"]["problems"][0][1].__setitem__(0, -1), "unfinished": lambda x: x.__setitem__("complete", False),
             "edit without effect": lambda x: x["gens"][0]["changed"].__setitem__(A.index("live"), False), "exchanged recipient": lambda x: x["gens"][1]["recipient"].__setitem__(A.index("frozen0"), "other"),
             "frozen editor exchanged": lambda x: x["gens"][1]["editor"].__setitem__(A.index("frozen0"), "other"), "recipient never edited": lambda x: x["gens"][1]["developed"][2].__setitem__(0, x["R0"]["who"][0][0]),
             "fewer steps": lambda x: x["gens"][1].__setitem__("steps", 8)}
    out = {}
    for k, f in cases.items():
        try:
            read(put(f))
            out[k] = "ACCEPTED (wrong)"
        except Refused as e:
            out[k] = f"refused: {e}"
    return out


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if a != "--damage"]
    r = report(names)
    if "--damage" in sys.argv:
        r["damage"] = damage(json.load(open(f"{RUNS}/lineages_{names[0]}.json")))
    print(json.dumps(r, indent=1))
    json.dump(r, open(f"{RUNS}/verdict_{names[0]}.json", "w"), indent=1)
