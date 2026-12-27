"""Independent reading of the lineage records: numpy and json only, nothing from the engine, no stored aggregate is used. Every worth is rebuilt from the loss of every single
judging problem of every identified recipient.
python verify_lineages.py NAME [NAME ..]          the registered analysis: exactly the lineages 0-47 of the committed roster (settings, first editors, recipients, problems), each once,
                                                  the start and all generations of every file replayed under the same code; anything else is refused.
                                                  With lineages 0-23 alone: the registered check for futility (amendment 13). Either the experiment ends here, because in both outcomes
                                                  the lead of the evolved over the frozen editor is below the margin, or it goes on to 48 and no number is shown
python verify_lineages.py --weak NAME ..          the same for the second registered experiment, lineages from weak first editors (positive control)
python verify_lineages.py --development NAME ..   the same numbers without any verdict           (--damage: also show that broken records are refused)"""
import copy
import glob
import hashlib
import itertools
import json
import os
import sys

import numpy as np
from scipy import stats

RUNS = os.environ.get("FLEET_RUNS", "runs")
ROSTER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "results", "swm3", "fleet", "manifests", "lineages.json")
NEED = ("live", "frozen0", "renamed0", "practised", "live_mem", "frozen0_mem", "adamw", "searched", "line0", "lineS", "adamwN", "searchedN", "practisedN", "lineSN")
FIXED = {"adamw": "worth adamw", "searched": "worth searched", "lineS": "worth searched", "adamwN": "networks adamw", "searchedN": "networks searched", "lineSN": "networks searched"}
LINES, PRACTISED = ("live", "line0", "lineS", "lineSN"), {"practised": "lineS", "practisedN": "lineSN"}
# Two things are asked of a descendant, and each has its own best fixed rules (suffix of the arms) and its own sentence. Two chances, so every interval covers 97.5%.
OUTCOMES, CHANCES = {"as improver": "", "as trainer of networks": "N"}, 2
MARGIN, UNITS, GROUPS, BANK, EACH = 0.005, 48, 6, "bank_lineage", 480
HALF, SURE = 24, 0.99                                                                         # lineages before the check for futility, and what its interval covers
MANIFEST = ("family", "arms", "M", "MR", "deep", "guard", "recipient_B", "start", "along", "end", "untrained", "curved", "each", "length", "inputs", "draws", "early", "prepared", "prepared_digest", "lr", "pool", "plan", "grid", "rules", "source", "judged_updates", "prepared_updates", "prepared_total", "searched_updates", "generations")


class Refused(RuntimeError):
    pass


def need(ok, why):
    if not ok:
        raise Refused(why)


def worth(loss, base):
    """Relative loss reduction per recipient; two young and two mature ones count the same. loss, base: [4 recipients, problems]"""
    return float(np.mean(1 - loss.mean(-1) / base.mean(-1)))


def one(seen, keys, values, what):
    """One cause has one result, in all generations and arms: whoever is said to have made a recipient, it has one loss."""
    for k, v in zip(keys, values):
        v = v.tobytes() if isinstance(v, np.ndarray) else v
        need(seen.setdefault(k, v) == v, what)


def same(x):
    return hashlib.sha256(",".join(str(int(i)) for i in np.ravel(x)).encode()).hexdigest()[:16]


def content(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()[:16]


def receipts():
    """Every try at a generation, by runs and replays: {name: [receipt ..]}. A receipt's file is named after its content."""
    out = {}
    for p in sorted(glob.glob(f"{RUNS}/attempt_*.json")):
        x = json.load(open(p))
        need(os.path.basename(p) == "attempt_{kind}_{name}_{generation}_{attempt}.json".format(**x), f"{os.path.basename(p)}: receipt of something else")
        out.setdefault(x["name"], []).append(x)
    return out


def replayed(r, tries):
    """R000009/F27: every number of every generation came out again in another process, from the same parents, under the same code; the digest is taken from the record as it is now.
    R000011/F34: every try has its own receipt with the updates it made: a finished one exactly as many as the generation, an interrupted one not more, one that was killed without
    saying counts in full. A replay that came out differently is never outvoted by another. -> updates of (replays, interrupted tries of the run)"""
    again = lost = 0
    need(len(r.get("attempts", ())) == r["generations"] + 1, f"{r['name']}: a generation without a receipt")
    for g in range(r["generations"] + 1):
        now = {k: r[k] for k in ("updates_start", "R0", "I0")} if g == 0 else {k: v for k, v in r["gens"][g - 1].items() if k != "wall_s"}
        full, up = now["updates_start"]["made"] if g == 0 else now["updates_made"], "start" if g < 2 else content({k: r["gens"][g - 2][k] for k in ("who", "memory_out")})
        mine = [x for x in tries if x["generation"] == g]
        for x in mine:
            need(x["lineages"] == r["lineages"] and x["kind"] in ("run", "replay"), f"{r['name']} {g}: receipt of something else")
            m = x["updates_made"]
            need(m == full if x["finished"] else m is None or 0 <= m <= full, f"{r['name']} {g}: the updates of a {x['kind']} do not add up to those of the generation")
        cost = lambda xs: sum(full if x["updates_made"] is None else x["updates_made"] for x in xs)
        run, rep = ([x for x in mine if x["kind"] == k] for k in ("run", "replay"))
        rest = [x for x in run if x["attempt"] != r["attempts"][g]]
        need(len(run) == len(rest) + 1 and not any(x["finished"] for x in rest), f"{r['name']} {g}: not exactly one stored try")
        done = [x for x in rep if x["finished"]]
        need(done, f"{r['name']}: generation {g} was not replayed")
        for x in done:
            need((x.get("source"), x.get("parent")) == (r["source"], up), f"{r['name']} {g}: replay of something else")
            need(set(x["same"]) >= set(now) and all(x["same"].values()) and x["content"] == content(now), f"{r['name']} {g}: came out differently, or the record was changed after its replay")
        again, lost = again + cost(rep), lost + cost(rest)
    return again, lost


def bill(recs, replays=0, lost=0):
    """Updates of small networks. ``per lineage and arm``: "deployment" = the edits up to its last descendant (generation by generation as they were; a branch of the live line needs the
    live line before it, ``practised`` also the rule's own line that practised its editor); "to make" adds what must exist before: its I0 and its share of the search. ``research``:
    everything this experiment made, rejected candidates, all prepared editors, judging, padding of batches, replays and interrupted tries included."""
    r, n, G = recs[0], sum(len(x["lineages"]) for x in recs), recs[0]["generations"]
    edit = [float(np.mean([x["gens"][g]["updates_edit"][0] for x in recs])) for g in range(G)]
    arms = {}
    for a in NEED:
        d = sum(edit) + (sum(edit[:-1]) if a in PRACTISED else 0.0)
        arms[a] = {"deployment": round(d), "to make": round(d + r["prepared_updates"] + (r["searched_updates"] / n if a in FIXED or a in PRACTISED else 0.0))}
    start, made = sum(x["updates_start"]["made"] for x in recs), sum(x["updates_made"] for d in recs for x in d["gens"])
    res = {"preparing first editors": r["prepared_total"], "search of the fixed rules": r["searched_updates"], "start": start, "generations, all arms, with judging": made, "replays": replays, "interrupted tries": lost}
    return {"per lineage and arm": arms, "research": dict(res, total=round(sum(res.values())))}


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
    w0, n0 = np.array(d["I0"]["as_improver"], float), np.array(d["I0"]["networks"], float)
    need(w0.shape == base.shape and n0.shape == base[:, 0].shape and np.isfinite(w0).all() and np.isfinite(n0).all(), "the first editor's numbers are missing")
    know = [{k: {} for k in ("edit", "descendant", "R0 updates", "R0 result", "R0 loss", "networks")} for _ in lin]
    for l, m in enumerate(know):                                                             # the start: recipients before any edit, and what I0 makes of them
        one(m["R0 loss"], [*who[l], *d["I0"]["developed"][l]], [*base[l], *w0[l]], "R0: one recipient, two results")
        one(m["R0 updates"], [(I0[l], r) for r in who[l]], d["I0"]["applied_all"][l], "same editor and R0, other updates")
        one(m["R0 result"], zip(who[l], d["I0"]["applied_all"][l]), d["I0"]["developed"][l], "same R0 and updates, other result")
        one(m["networks"], [I0[l]], [n0[l]], "one descendant, two results as a trainer of networks")
    W, N = {a: np.zeros((L, gens)) for a in arms}, {a: np.zeros((L, gens)) for a in arms}
    at = lambda a: np.arange(L) * A + arms.index(a)
    idle, last = 0, None
    J = ids.shape[1] // len(d["judged_updates"]) * sum(d["judged_updates"])                  # updates behind one judging of one researcher
    u = d["updates_start"]
    need(u["R0"] == L * 4 * J and u["made"] == u["R0"] + u["I0"] + u["padding"] and u["I0"] == L * (d["I0"]["updates_worth"][0] + J), "the bill of the start does not add up")
    for g, x in enumerate(d["gens"]):
        w, n = np.array(x["as_improver"], float), np.array(x["networks"], float)
        need(w.shape == (L * A, *base.shape[1:]) and n.shape == (L * A, base.shape[2]), "missing recipients or problems")
        need(np.isfinite(w).all() and np.isfinite(n).all(), "missing numbers")
        need(all(len(set(x[k])) == 1 and len(x[k]) == L * A and x[k][0] > 0 for k in ("updates_edit", "updates_worth", "updates_networks")), "arms with different numbers of updates, or not counted")
        need(x["updates_networks"][0] == J and x["updates_worth"][0] > 4 * J, "other updates in judging than registered")
        need(sum(x["updates_edit"]) == x["target_steps"] and x["updates_made"] == sum(sum(x[k]) for k in ("updates_edit", "updates_worth", "updates_networks")), "the bill of a generation does not add up to the updates that were made")
        need(x["steps"] == d["M"] and np.shape(x["applied"])[2] * 8 == d["MR"] and np.shape(x["edit_rules"])[:2] == (L * A, d["M"] // 8), "other number of steps than registered")
        F = {k: np.array(x[k]) for k in ("recipient", "editor", "who", "edit_all", "memory_in", "memory_out", "developed", "applied_all")}
        need(all(len(v) == L * A for v in F.values()), "missing fingerprints")
        rec, ed, D, made = F["recipient"], F["editor"], F["who"], F["developed"]
        now = {a: I0 if last is None else last[at(a)] for a in LINES}
        for a in arms:
            need((rec[at(a)] == now[a if a in now else "live"]).all(), f"{a} edited another recipient")
            want = np.array(["rule " + d["rules"][FIXED[a]]] * L) if a in FIXED else now["live"] if a in ("live", "live_mem") else now[PRACTISED[a]] if a in PRACTISED else I0
            need((ed[at(a)] == want).all(), f"{a}: another editor than it should be")
            mem = d["gens"][g - 1]["memory_out"] if g and a.endswith("_mem") else None
            need((F["memory_in"][at(a)] == (np.array(mem)[at("live")] if mem else "none")).all(), f"{a}: another memory than it should have")
        need((made != np.repeat(who, A, 0)).all() and (D != rec).all(), "an edit changed nothing")
        # one cause, one result: editor, recipient, memory (and the practice of this generation) -> updates -> descendant -> updates of R0 -> edited R0 -> losses
        for l, m in enumerate(know):
            r = range(l * A, (l + 1) * A)
            one(m["edit"], [(g, ed[i], rec[i], F["memory_in"][i]) for i in r], [F["edit_all"][i] for i in r], "same editor and recipient, other edit")
            one(m["descendant"], [(g, rec[i], F["edit_all"][i]) for i in r], [D[i] for i in r], "same recipient and updates, other descendant")
            for i in r:
                one(m["R0 updates"], [(D[i], x) for x in who[l]], F["applied_all"][i], "same editor and R0, other updates")
                one(m["R0 result"], zip(who[l], F["applied_all"][i]), made[i], "same R0 and updates, other result")
                one(m["R0 loss"], made[i], w[i], "R0: one recipient, two results")
            one(m["networks"], [D[i] for i in r], [n[i] for i in r], "one descendant, two results as a trainer of networks")
        need((D[at("renamed0")] == D[at("frozen0")]).all() and (w[at("renamed0")] == w[at("frozen0")]).all(), "a new name changed the result")
        need(g > 0 or (D[at("live")] == D[at("frozen0")]).all(), "in generation 1 the live editor is I0")
        idle += int(g > 0) * int((D[at("live")] == D[at("frozen0")]).sum())
        for a in arms:
            for l, i in enumerate(at(a)):
                W[a][l, g], N[a][l, g] = worth(w[i], base[l]), n[i].mean()
        last = D
    return dict(W=W, N=N, W0=np.array([worth(x, b) for x, b in zip(w0, base)]), N0=n0.mean(1), who=who, first=I0, lin=lin, ids=ids, idle=idle, cost=sum(x["updates_made"] for x in d["gens"]))


def interval(d):
    h = stats.t.ppf(1 - 0.025 / CHANCES, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return d.mean() - h, d.mean() + h


def test(d, group=None, margin=MARGIN):
    """Over lineages: true for the practice schedules that were drawn. Over groups (lineages of a group share a schedule): also for other schedules."""
    d = np.asarray(d, float)
    m, (lo, hi) = d.mean(), interval(d)
    out = {"verdict": "SUPPORTED" if lo > 0 and m >= margin else "UNSUPPORTED" if hi < margin else "INCONCLUSIVE", "mean": round(m, 5), "low": round(lo, 5), "high": round(hi, 5), "wins": int((d > 0).sum()), "units": len(d)}
    if group is not None and len(set(group)) > 1:
        g = np.array([d[group == x].mean() for x in sorted(set(group))])
        lo, hi = interval(g)
        out["over groups"] = {"low": round(lo, 5), "high": round(hi, 5), "wins": int((g > 0).sum()), "units": len(g), "signflip_p": round(flip(g), 4), "holds": bool(lo > 0 and m >= margin)}
    return out


def futile(W, n=HALF):
    """``W``: outcomes {name: worth by arm, higher is better}. After the first ``n`` lineages: is the lead of the evolved over the frozen editor below the margin in EVERY outcome, by an
    interval that covers 99%? A stop can only end the search for an effect, never declare one, so it cannot raise the chance of a false success; an outcome with a true lead of at least the
    margin is given up with a probability of 0.5% at most."""
    top = []
    for w in W.values():
        d = (w["live"] - w["frozen0"])[:n, 1:].mean(1)
        top.append(d.mean() + stats.t.ppf(1 - (1 - SURE) / 2, n - 1) * d.std(ddof=1) / np.sqrt(n))
    return max(top) < MARGIN


def flip(g):
    """All sign changes of whole groups."""
    r = np.array(list(itertools.product((-1, 1), repeat=len(g))))
    return float((np.abs((r * g).mean(1)) >= abs(g.mean()) - 1e-15).mean())


def outcome(W, W0, n, test_, registered):
    """One outcome, higher is better: W[arm][lineages, generations], W0 the same of I0; ``n``: suffix of the arms with the fixed rules that were searched for this outcome."""
    late = lambda x: x[:, 1:].mean(1)
    none = np.concatenate([W0[:, None], W["live"][:, :-1]], 1)                               # what the recipient was worth before the edit
    c = {"EVOLVED AGAINST FROZEN EDITOR": test_(late(W["live"] - W["frozen0"])),
         "SELF-EDITED AGAINST EQUALLY PRACTISED EDITOR": test_(late(W["live"] - W["practised" + n])),
         "live edit against no edit, generations 2 and 3": test_(late(W["live"] - none)), "live edit against no edit, generation 1": test_(W["live"][:, 0] - none[:, 0]),
         "I3 against I0": test_(W["live"][:, -1] - W0),
         "live line against a line edited by I0 for ever, last generation": test_(W["live"][:, -1] - W["line0"][:, -1]),
         "live line against a line edited by the searched rule for ever, last generation": test_(W["live"][:, -1] - W["lineS" + n][:, -1]),
         "live against adamw": test_(late(W["live"] - W["adamw" + n])), "live against searched": test_(late(W["live"] - W["searched" + n])),
         "evolved against frozen, both with the live editor's memory": test_(late(W["live_mem"] - W["frozen0_mem"])),
         "memory alone, frozen ancestor": test_(late(W["frozen0_mem"] - W["frozen0"])), "memory alone, live editor": test_(late(W["live_mem"] - W["live"]))}
    # one generation at a time (R000010/F30): the mean over two hides that only one of them helped
    each = {f"generation {g + 1}": {"edit against no edit": test_(W["live"][:, g] - none[:, g]), "against the frozen editor": test_((W["live"] - W["frozen0"])[:, g]),
                                    "against the equally practised editor": test_((W["live"] - W["practised" + n])[:, g])} for g in range(1, W["live"].shape[1])}
    repeated = [x for v in each.values() for x in v.values()]
    a, b, late_, up, use = c["EVOLVED AGAINST FROZEN EDITOR"], c["SELF-EDITED AGAINST EQUALLY PRACTISED EDITOR"], c["live edit against no edit, generations 2 and 3"], c["I3 against I0"], c["live line against a line edited by the searched rule for ever, last generation"]
    ok = lambda x: x["verdict"] == "SUPPORTED"
    # the sentence the numbers allow, strongest first; fixed before the first lineage
    say = ("NO RECURSIVE IMPROVEMENT SHOWN: the evolved editor is not shown to be better than its frozen ancestor" if not ok(a) else
           "NO RECURSIVE IMPROVEMENT: the evolved editor is better than its frozen ancestor, but the line as a whole did not become a better improver" if not ok(up) else
           "GAIN NOT SUSTAINED: I3 is a better improver than I0, but the edits of generations 2 and 3 are not shown to beat no edit" if not late_["low"] > 0 else
           "BETTER EDITOR THROUGH MORE PRACTICE: self-editing is not shown to do more than the same number of ordinary practice steps" if not ok(b) else
           "NET GAIN BY SELF-EDITING, NOT SHOWN TO REPEAT: over generations 2 and 3 together, but not in each of them" if not all(x["low"] > 0 for x in repeated) else
           "RECURSIVE IMPROVEMENT, BUT NOT A BETTER WAY TO SPEND THE COMPUTE: the lead over a line edited by the best fixed rule is below the margin" if use["verdict"] == "UNSUPPORTED" else
           "RECURSIVE IMPROVEMENT; whether it beats a line edited by the best fixed rule stays open" if not ok(use) else
           "RECURSIVE IMPROVEMENT, also against a line edited by the best fixed rule")
    if registered and say.startswith(("RECURSIVE", "BETTER", "NET GAIN")):
        need_ = [a, up, late_] + ([b] if not say.startswith("BETTER") else []) + (repeated if say.startswith("RECURSIVE") else []) + ([use] if say.endswith("best fixed rule") else [])   # every contrast the sentence rests on
        say += ". Holds for other practice schedules too (groups as units)" if all(x["over groups"]["low"] > 0 for x in need_) else ". Shown only for the practice schedules drawn here: over groups of lineages the interval includes zero"
    if not registered:
        say = "DEVELOPMENT, no conclusion"
        for x in [*c.values(), *repeated]:
            x.pop("verdict")
    return {"conclusion": say, "claims": c, "each generation": each}


def report(names, registered=True, bank=BANK):
    recs = sorted((json.load(open(f"{RUNS}/lineages_{n}.json")) for n in names), key=lambda r: r["lineages"][0])
    need(all(r[k] == recs[0][k] for r in recs for k in MANIFEST), "files of different experiments")
    lin, again = sorted(l for r in recs for l in r["lineages"]), [(0, 0)]
    half = registered and lin == list(range(HALF))
    if registered:
        need((half or lin == list(range(UNITS))) and recs[0]["pool"][0] == bank and np.shape(recs[0]["R0"]["loss"])[1:] == (4, EACH), f"the registered analysis takes lineages 0-{UNITS - 1} (or, for the check, 0-{HALF - 1}) once, on {bank}, with {EACH} problems each")
        ro, tries = json.load(open(ROSTER if bank == BANK else os.path.join(os.path.dirname(ROSTER), "lineages_weak.json"))), receipts()
        need(all(recs[0][k] == v for k, v in ro["manifest"].items()) and set(MANIFEST) <= set(ro["manifest"]), "other settings than in the committed roster")
        need(all(x.get("rules_for_this_recipe") is True and x.get("recipe") and x["recipe"] == ro["manifest"].get("recipe") for x in (ro["manifest"], *recs)), "the fixed rules were searched for another recipe")
        need(all(x.get("search") and x["search"] == ro["manifest"].get("search") for x in recs), "the rules come from another search than the one checked for the roster")
        need(not set(ro["trial"]) & {x for r in recs for four in r["R0"]["who"] for x in four}, "recipients that were used before the registered lineages")
        for r in recs:
            for i, l in enumerate(r["lineages"]):
                x = ro["lineages"][str(l)]
                need(r["I0"]["who"][i] == x["I0"] and r["R0"]["who"][i] == x["R0"] and same(r["R0"]["problems"][i][0]) == x["problems"], f"lineage {l}: another first editor, recipient or problems than in the roster")
            again.append(replayed(r, tries.get(r["name"], [])))
    need(len(set(lin)) == len(lin), "a lineage twice")
    parts = [read(r) for r in recs]
    W, N = ({a: np.concatenate([p[k][a] for p in parts]) for a in NEED} for k in ("W", "N"))
    W0, N0, ids = (np.concatenate([p[k] for p in parts]) for k in ("W0", "N0", "ids"))
    need(len(np.unique(ids)) == ids.size, "a problem is used by two lineages")
    need(len(set(np.concatenate([p["who"].ravel() for p in parts]))) == ids.shape[0] * 4 and len(set(np.concatenate([p["first"] for p in parts]))) == ids.shape[0], "two lineages share a first editor or a recipient")
    group = np.concatenate([np.full(len(p["lin"]), i) for i, p in enumerate(parts)])
    need(not registered or len(parts) == (GROUPS * HALF // UNITS if half else GROUPS), "other groups than registered")
    test_ = lambda x: test(x, group)
    both = {"as improver": W, "as trainer of networks": {k: 1 - v / N0[:, None] for k, v in N.items()}}
    if registered:
        stop = futile(both)
        need(stop or not half, f"GO ON: after {HALF} lineages a lead of the margin is not excluded in every outcome; the analysis needs all {UNITS}")
        need(half or not stop, f"the registered check ended this experiment after {HALF} lineages; the others take no part")
    result = {k: outcome(w, W0 if not n else N0 * 0, n, test_, registered) for (k, w), n in zip(both.items(), OUTCOMES.values())}
    if half:
        for x in result.values():
            x["conclusion"] = f"ENDED AFTER {HALF} LINEAGES BY THE REGISTERED CHECK FOR FUTILITY, the lead of the evolved over the frozen editor is below the margin in both outcomes. " + x["conclusion"]
    out = {"lineages": len(lin), "problems_per_lineage": ids.shape[1], "pairs where live and frozen editor made the same descendant (count as zero effect)": sum(p["idle"] for p in parts), "updates made in the generations": sum(p["cost"] for p in parts),
           "manifest": {k: recs[0][k] for k in MANIFEST}, "updates": bill(recs, *map(sum, zip(*again))), **result, "worth": {"I0": round(W0.mean(), 4), **{k: W[k].mean(0).round(4).tolist() for k in NEED}},
           "networks": {"I0": round(N0.mean(), 4), **{k: N[k].mean(0).round(4).tolist() for k in NEED}}}
    return out


def damage(d):
    """Broken copies of a record; every one must be refused."""
    A = list(d["arms"])

    def put(f):
        x = copy.deepcopy(d)
        f(x)
        return x

    def frozen_updates(x):                                                                   # R000008/F24: frozen updates of R0 under differing developments
        x["gens"][2]["applied_all"][A.index("live")] = copy.deepcopy(x["gens"][2]["applied_all"][A.index("frozen0")])

    def alias(x):                                                                            # the review's counterexample: the same edited recipients, the old losses
        for g in (1, 2):
            for k in ("developed", "applied", "applied_all"):
                x["gens"][g][k][A.index("live")] = copy.deepcopy(x["gens"][g][k][A.index("frozen0")])
    i = {a: A.index(a) for a in A}
    cases = {"updates of the frozen editor under the recipients of the live one": frozen_updates, "recipients of the frozen editor under the losses of the live one": alias,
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
    r = report(names, not dev, "bank_weak" if "--weak" in sys.argv else BANK)
    if "--damage" in sys.argv:
        r["damage"] = damage(json.load(open(f"{RUNS}/lineages_{names[0]}.json")))
    print(json.dumps(r, indent=1))
    json.dump(r, open(f"{RUNS}/verdict_{names[0]}.json", "w"), indent=1)
