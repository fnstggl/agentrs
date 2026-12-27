"""Which search for fixed rules belongs to which preparation (reviews R000013/F40, R000014/F42). A search answers: which rule develops THIS kind of editor best, on THIS practice, in M
steps? Its rules are opponents in lineages only if every setting is the same; the editors themselves must be others (seeds from 100, never those of a lineage).
Two things can be wanted of a developed editor, and each gets its own best rules: its worth as improver of researchers, and the loss of the networks it trains itself.
``select`` is the whole selection. The search runs it with gains it measures; ``fits`` runs it again with the stored gains, so stages, variations and winners are reproduced, not believed.
What a search says about itself is compared with ``facts`` from elsewhere (R000015/F46): the initial grid as rebuilt now, the preparations on disk, and the receipt that the searching
process wrote into a file of its own."""
import hashlib
import json

import numpy as np

KEYS = ("family", "width", "write", "early", "planned", "end", "along", "curved", "untrained", "each", "length", "guard", "recipient_B", "deep")
STAGES = ((40, 2), (20, 4), (8, 10))                                                         # candidates x editors: 240 pairs, 16 different editors
DISTINCT, ADAMW, FIRST = 16, 16, 40                                                          # the first 16 candidates are AdamW with 8 step sizes, plain and with warm-up and decay
WANTED = ("worth", "networks")


class Mismatch(RuntimeError):
    pass


def recipe(info, lr, M, deep, engine):
    """All settings of a preparation that a rule could be good or bad for. ``deep``: share of editing steps in a generation; the preparation's own share is a setting of its own."""
    lost = [k for k in KEYS if k not in info]
    if lost:
        raise Mismatch(f"the preparation does not say its {lost}")
    return json.loads(json.dumps({**{k: info[k] for k in KEYS if k != "deep"}, "prepared with deep": info["deep"], "broad": info.get("broad", ()), "lr": lr, "M": M, "deep": deep, "engine": engine}))


def name(r):
    return f"opponents_line_{r['family']}_" + hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest()[:10]


def rows(infos, lr):
    """[(preparation, row)] of the development editors of a search; refuses before anything is computed. An editor is its seed: the same seed under two names is one editor."""
    out, seeds = [], []
    for n, i in enumerate(infos):
        use = [k for k, (l, _) in enumerate(i["rows"]) if abs(l - lr) < 1e-9]
        out += [(n, k) for k in use]
        seeds += [i["rows"][k][1] for k in use]
    if len(set(seeds)) != len(seeds):
        raise Mismatch("an editor twice")
    if seeds and min(seeds) < 100:
        raise Mismatch("editors of lineages")
    if len(seeds) < DISTINCT:
        raise Mismatch(f"{len(seeds)} different development editors, {DISTINCT} needed")
    return out[:DISTINCT]


def candidates(r, given):
    """The first 40: ``given`` = 16 of AdamW and older winners, variations of them, random ones. Rules are 12 numbers."""
    Z = [np.array(z, float) for z in given]
    Z += [np.clip(Z[k] + r.normal(0, s, 12), -1.25, 1.25) for k in (9, 10, 12, 16, 17) for s in (0.15, 0.3)]
    return Z + [r.uniform(-1, 1, 12) for _ in range(FIRST - len(Z))]


def select(r, given, meet, say=lambda *a: None):
    """``meet(Z, who, which)`` -> {wanted: [len(who), len(which)]} gains of the candidates ``who`` on the editors ``which``. Returns rules, all pairs met, winners."""
    Z, met = candidates(r, given), []
    gain = {w: [[] for _ in Z] for w in WANTED}

    def stage(who, which):
        g = meet(Z, who, which)
        for i, k in enumerate(who):
            for w in WANTED:
                gain[w][k] += [float(x) for x in g[w][i]]
        met.extend([k, e] for k in who for e in which)

    def rank(w, ks):                                                                         # mean gain, shrunk towards 0 as if two more editors without gain had been met
        return sorted(ks, key=lambda k: -sum(gain[w][k]) / (len(gain[w][k]) + 2))

    def both(ks, n, first=()):
        """The best n, turn by turn from the two rankings."""
        turn = [k for pair in zip(*(rank(w, ks) for w in WANTED)) for k in pair]
        return list(dict.fromkeys([*first, *turn]))[:n]
    stage(range(FIRST), [0, 1])
    top = both(range(FIRST), 10)
    say("first", top, gain)
    Z += [np.clip(Z[k] + r.normal(0, 0.15, 12), -1.25, 1.25) for k in top]
    for w in WANTED:
        gain[w] += [[] for _ in top]
    stage([*top, *range(FIRST, FIRST + 10)], [2, 3, 4, 5])
    adam = [k for w in WANTED for k in rank(w, range(ADAMW))[:2]]
    last = both(range(FIRST + 10), 8, dict.fromkeys(adam))
    say("second", last, gain)
    stage(last, list(range(6, 16)))
    say("third", last, gain)
    win = {w: {"adamw": rank(w, [k for k in last if k < ADAMW])[0], "searched": rank(w, last)[0]} for w in WANTED}
    return Z, met, gain, win


def content(x):
    """Digest of a record as it is on disk, without what records.save adds."""
    x = {k: v for k, v in json.loads(json.dumps(x)).items() if k not in ("process", "process_updates", "replaced", "made_by", "device", "torch")}
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()[:16]


def matches(search, facts):
    """``facts``: given (the initial rules, rebuilt), preparations {name: (rows, digest of the weights)}, receipts of searches of this name."""
    if not np.array_equal(np.array(search["given"], float), np.array(facts["given"], float)):
        raise Mismatch("another initial grid than the frozen one")
    for p, s in search["editors"]:
        rows, digest = facts["preparations"].get(p, ((), None))
        if [search["recipe"]["lr"], s] not in [list(r) for r in rows] or search["preparations"].get(p) != digest:
            raise Mismatch(f"the preparation {p} on disk has no editor {s}, or other weights")
    pairs = [0] * len(search["rules"])
    for k, _ in search["met"]:
        pairs[k] += 1
    one = search["cost"][0] / pairs[0] if pairs[0] else 0
    if not one > 0 or len(search["cost"]) != len(pairs) or any(c != one * n for c, n in zip(search["cost"], pairs)):
        raise Mismatch("pairs of a candidate and an editor that cost different amounts, or nothing")
    done = [r for r in facts["receipts"] if r["finished"]]
    if len(done) != 1 or done[0]["content"] != content(search) or done[0]["updates_made"] != search["target_steps"] or done[0]["pairs"] != len(search["met"]):
        raise Mismatch(f"{len(done)} finished receipts, or one that says something else than the search")
    full = done[0]["updates_made"]
    return sum(full if r["updates_made"] is None else r["updates_made"] for r in facts["receipts"])      # interrupted tries included; one that was killed without saying counts in full


def rules_of(search):
    """{wanted: {adamw, searched}} from a complete search."""
    return {w: {k: search["rules"][i] for k, i in x.items()} for w, x in search["winners"].items()}


def fits(search, want, rng):
    """The rules of a stored search, if it was made for exactly this recipe and running its selection again with the stored gains gives the same candidates, pairs and winners.
    ``rng``: a fresh copy of the generator that the search used."""
    have = search.get("recipe")
    if have != want:
        raise Mismatch("the rule search was made for another recipe: " + ("it does not say for which" if have is None else str({k: (have.get(k), want.get(k)) for k in {*have, *want} if have.get(k) != want.get(k)})))
    seeds = [s for _, s in search["editors"]]
    if len(set(seeds)) != DISTINCT or len(seeds) != DISTINCT or min(seeds) < 100:
        raise Mismatch("not 16 different development editors")
    left = {(k, e): g for (k, e), g in zip(map(tuple, search["met"]), zip(*(search["gains"][w] for w in WANTED)))}
    if len(search["met"]) != 240 or len(left) != 240 or any(len(search["gains"][w]) != 240 for w in WANTED):
        raise Mismatch("not 240 different pairs")

    def meet(Z, who, which):
        try:
            g = np.array([[left[k, e] for e in which] for k in who], float)
        except KeyError as x:
            raise Mismatch(f"the pair {x} was never met, but the selection asks for it") from None
        return {w: g[:, :, i] for i, w in enumerate(WANTED)}
    Z, met, _, win = select(rng, search["given"], meet)
    if met != [list(x) for x in search["met"]]:
        raise Mismatch("other pairs than the selection asks for")
    if not np.array_equal(np.array(Z), np.array(search["rules"], float)):
        raise Mismatch("other rules than the selection makes")
    if win != search["winners"]:
        raise Mismatch(f"other winners than the gains say: {win}")
    if search["target_steps"] != search["updates_before"] + sum(search["cost"]):
        raise Mismatch("the bill does not add up")
    return rules_of(search)


def rules_for(load, want, where, rng, facts=None):
    """(rules, whole search, made for this recipe?). A registered bank gets the rules searched for exactly its recipe or none; a trial may borrow the old ones of the family and says so.
    ``facts``: function of the search that brings what it is compared with; the total bill then is that of the receipts."""
    try:
        s = load(name(want))
    except FileNotFoundError:
        if where != "bank_trial":
            raise Mismatch("no search for fixed rules was made for this recipe: " + json.dumps(want)) from None
        s = load(f"opponents_line_{want['family']}")
        return {w: {k: s[k] for k in ("adamw", "searched")} for w in WANTED}, s, False
    rules = fits(s, want, rng)
    return rules, dict(s, target_steps=matches(s, facts(s))) if facts else s, True
