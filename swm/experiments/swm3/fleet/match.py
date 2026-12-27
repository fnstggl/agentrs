"""Which search for fixed rules belongs to which preparation (review R000013/F40). A search answers: which rule develops THIS kind of editor best, on THIS practice, in M steps? Its rules are
opponents in lineages only if every setting is the same; the editors themselves must be others (seeds from 100, never those of a lineage)."""
import hashlib
import json

KEYS = ("family", "width", "write", "early", "planned", "end", "along", "curved", "untrained", "each", "length", "guard", "recipient_B")
DISTINCT = 16                                                                                # development editors a search needs: 2 + 4 + 10


class Mismatch(RuntimeError):
    pass


def recipe(info, lr, M, deep, engine):
    """All settings of a preparation that a rule could be good or bad for."""
    lost = [k for k in KEYS if k not in info]
    if lost:
        raise Mismatch(f"the preparation does not say its {lost}")
    return json.loads(json.dumps({**{k: info[k] for k in KEYS}, "broad": info.get("broad", ()), "lr": lr, "M": M, "deep": deep, "engine": engine}))


def name(r):
    return f"opponents_line_{r['family']}_" + hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest()[:10]


def rows(infos, lr):
    """[(preparation, row)] of the development editors of a search; refuses before anything is computed."""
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


def rules_for(load, want, where):
    """(rules, whole search, made for this recipe?). A registered bank gets the rules searched for exactly its recipe or none; a trial may borrow those of the family and says so."""
    try:
        s = load(name(want))
    except FileNotFoundError:
        if where != "bank_trial":
            raise Mismatch("no search for fixed rules was made for this recipe: " + json.dumps(want)) from None
        s = load(f"opponents_line_{want['family']}")
        return {k: s[k] for k in ("adamw", "searched")}, s, False
    return fits(s, want), s, True


def fits(search, want):
    """The two rules of a stored search, if it was made for exactly this recipe and is complete."""
    have = search.get("recipe")
    if have != want:
        raise Mismatch("the rule search was made for another recipe: " + ("it does not say for which" if have is None else str({k: (have.get(k), v) for k, v in want.items() if have.get(k) != v})))
    if search["pairs"] != 240 or len({tuple(x) for x in search["editors"]}) != DISTINCT or sum(len(g) for g in search["gains"]) != 240:
        raise Mismatch("the rule search is not complete")
    return {k: search[k] for k in ("adamw", "searched")}
